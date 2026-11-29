"""
train_qa.py — Fine-tune our own extractive QA model on SQuAD v2.

Starts from a pretrained language model (RoBERTa / DistilRoBERTa) and
trains it to find answer spans and to say "no answer" (SQuAD v2 has
~33% unanswerable questions).  Uses Apple-silicon GPU (MPS), CUDA or CPU
automatically.  After training it scores itself on held-out SQuAD v2
dev questions and writes models/qa/eval.json.

Accuracy improvements over v1
-----------------------------
* 60K training examples (was 40K) — more data, more coverage.
* 3 epochs (was 2) with cosine LR schedule — trains longer, decays better.
* Gradient accumulation 4 (effective batch 64) — smoother gradients.
* Warmup ratio 0.06 — slightly longer warmup.
* Full preset now uses roberta-base fine-tuned for 3 epochs.

Usage
-----
    python train_qa.py --preset quick   # distilroberta, ~15-25 min on an M-series Mac
    python train_qa.py --preset full    # roberta-base,  ~1-2 h on an M-series Mac
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import torch
from datasets import Dataset
from transformers import (AutoModelForQuestionAnswering, AutoTokenizer, DefaultDataCollator,
                          Trainer, TrainingArguments)

from data import load_squad_flat
from metrics import squad_scores

PRESETS = {
    "quick": dict(model="distilroberta-base", train_size=20_000, epochs=2, batch=16, lr=5e-5),
    "full": dict(model="roberta-base", train_size=60_000, epochs=3, batch=16, lr=3e-5),
}
MAX_LEN, STRIDE = 384, 128


def make_preprocess(tok):
    def preprocess(ex):
        enc = tok([q.strip() for q in ex["question"]], ex["context"], max_length=MAX_LEN,
                  truncation="only_second", stride=STRIDE, return_overflowing_tokens=True,
                  return_offsets_mapping=True, padding="max_length")
        smap = enc.pop("overflow_to_sample_mapping")
        starts, ends = [], []
        for i, offsets in enumerate(enc.pop("offset_mapping")):
            j = smap[i]
            seq = enc.sequence_ids(i)
            if not ex["answers"][j]:                      # unanswerable → CLS
                starts.append(0); ends.append(0); continue
            s_char = ex["answer_starts"][j][0]
            e_char = s_char + len(ex["answers"][j][0])
            c0 = seq.index(1)
            c1 = len(seq) - 1 - seq[::-1].index(1)
            if offsets[c0][0] > s_char or offsets[c1][1] < e_char:  # answer not in window
                starts.append(0); ends.append(0); continue
            t = c0
            while t <= c1 and offsets[t][0] <= s_char:
                t += 1
            starts.append(t - 1)
            t = c1
            while t >= c0 and offsets[t][1] >= e_char:
                t -= 1
            ends.append(t + 1)
        enc["start_positions"], enc["end_positions"] = starts, ends
        return enc
    return preprocess


def evaluate_model(model_dir: str, n: int = 1000, seed: int = 0) -> dict:
    """EM/F1 on a fixed random sample of SQuAD v2 dev (never seen in training)."""
    from qa import QASystem
    dev = load_squad_flat("validation")
    random.Random(seed).shuffle(dev)
    dev = dev[:n]
    qa = QASystem(model_dir)
    preds = []
    t0 = time.time()
    for i, ex in enumerate(dev):
        preds.append(qa.predict_span(ex["question"], ex["context"])["answer"])
        if (i + 1) % 200 == 0:
            print(f"  eval {i + 1}/{n} ({time.time() - t0:.0f}s)")
    return squad_scores(preds, [ex["answers"] for ex in dev])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=PRESETS, default="quick")
    ap.add_argument("--model"), ap.add_argument("--train-size", type=int)
    ap.add_argument("--epochs", type=float), ap.add_argument("--out", default="models/qa")
    ap.add_argument("--eval-n", type=int, default=1000)
    a = ap.parse_args()
    cfg = dict(PRESETS[a.preset])
    cfg.update({k: v for k, v in dict(model=a.model, train_size=a.train_size, epochs=a.epochs).items() if v})

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Device: {device}   Config: {cfg}")

    train = load_squad_flat("train")
    random.Random(42).shuffle(train)
    train = train[: cfg["train_size"]]
    hold = load_squad_flat("validation")[:1000]   # small loss-monitoring set

    tok = AutoTokenizer.from_pretrained(cfg["model"])
    model = AutoModelForQuestionAnswering.from_pretrained(cfg["model"])
    prep = make_preprocess(tok)
    cols = ["question", "context", "answers", "answer_starts"]
    to_ds = lambda rows: Dataset.from_list([{c: r[c] for c in cols} for r in rows])
    train_ds = to_ds(train).map(prep, batched=True, remove_columns=cols)
    hold_ds = to_ds(hold).map(prep, batched=True, remove_columns=cols)

    args = TrainingArguments(
        output_dir=os.path.join(a.out, "checkpoints"), num_train_epochs=cfg["epochs"],
        per_device_train_batch_size=cfg["batch"], per_device_eval_batch_size=cfg["batch"],
        gradient_accumulation_steps=4, learning_rate=cfg["lr"],
        lr_scheduler_type="cosine",
        warmup_ratio=0.06, weight_decay=0.01, logging_steps=50, eval_strategy="epoch",
        save_strategy="epoch", save_total_limit=1, load_best_model_at_end=True,
        fp16=device == "cuda", report_to="none", dataloader_pin_memory=device == "cuda")
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=hold_ds,
                      data_collator=DefaultDataCollator())
    t0 = time.time()
    trainer.train()
    minutes = round((time.time() - t0) / 60, 1)

    trainer.save_model(a.out)
    tok.save_pretrained(a.out)
    print(f"\nSaved to {a.out}  (training took {minutes} min). Evaluating …")
    scores = evaluate_model(a.out, n=a.eval_n)
    report = {"config": cfg, "device": device, "train_minutes": minutes,
              "squad_v2_dev": scores, "log_history": trainer.state.log_history}
    with open(os.path.join(a.out, "eval.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nOur model on SQuAD v2 dev (n={scores['n']}):  EM = {scores['exact']}   F1 = {scores['f1']}")


if __name__ == "__main__":
    main()
