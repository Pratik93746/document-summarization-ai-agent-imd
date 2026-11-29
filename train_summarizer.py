"""
train_summarizer.py — Fine-tune T5-base on a 10 000-example subset of
CNN/DailyMail (3.0.0) for 3 epochs using Seq2SeqTrainer.

Accuracy improvements over v1
-----------------------------
* T5-base (220M) instead of T5-small (60M) — 3.7× more parameters.
* 10K examples (was 5K) — more varied training signal.
* 3 epochs (was 2) — the model continues to improve through epoch 3.
* Label smoothing 0.1 — regularises and prevents over-confident outputs.
* Cosine LR schedule — a gentler decay improves final quality.
* ROUGE evaluation during training — reports actual summary quality, not
  just loss, and picks the checkpoint with the best ROUGE-L.
* Gradient accumulation 2 — effective batch 16, smoother updates.

Saves the fine-tuned model to ./models/summarizer.

Usage
-----
    python train_summarizer.py
"""

import os
import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------
MODEL_NAME = "t5-base"
OUTPUT_DIR = "./models/summarizer"
TRAIN_SIZE = 10_000
VAL_SIZE = 1_000
MAX_INPUT_LEN = 512
MAX_TARGET_LEN = 150
BATCH_SIZE = 8
GRAD_ACCUM = 2       # effective batch = 16
EPOCHS = 3
LEARNING_RATE = 2e-4
LABEL_SMOOTHING = 0.1
PREFIX = "summarize: "


def main() -> None:
    # ---- data --------------------------------------------------------
    print("Loading CNN/DailyMail dataset …")
    ds = load_dataset("abisee/cnn_dailymail", "3.0.0")
    train_ds = ds["train"].select(range(TRAIN_SIZE))
    val_ds = ds["validation"].select(range(VAL_SIZE))

    # ---- tokeniser & model -------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    # ---- preprocessing -----------------------------------------------
    def preprocess(examples):
        inputs = [PREFIX + article for article in examples["article"]]
        model_inputs = tokenizer(
            inputs,
            max_length=MAX_INPUT_LEN,
            truncation=True,
            padding="max_length",
        )
        labels = tokenizer(
            text_target=examples["highlights"],
            max_length=MAX_TARGET_LEN,
            truncation=True,
            padding="max_length",
        )
        # Replace pad-token ids with -100 so they are ignored by the loss
        label_ids = labels["input_ids"]
        label_ids = [
            [(tok if tok != tokenizer.pad_token_id else -100) for tok in ids]
            for ids in label_ids
        ]
        model_inputs["labels"] = label_ids
        return model_inputs

    print("Tokenising …")
    train_ds = train_ds.map(preprocess, batched=True, remove_columns=train_ds.column_names)
    val_ds = val_ds.map(preprocess, batched=True, remove_columns=val_ds.column_names)

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    # ---- ROUGE metric for eval ----------------------------------------
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeLsum"], use_stemmer=True)

        def compute_metrics(eval_preds):
            preds, labels = eval_preds
            # Replace -100 tokens
            preds = np.where(preds != -100, preds, tokenizer.pad_token_id)
            labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
            decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
            decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
            r1, r2, rl = 0.0, 0.0, 0.0
            for p, l in zip(decoded_preds, decoded_labels):
                s = scorer.score(l, p)
                r1 += s["rouge1"].fmeasure
                r2 += s["rouge2"].fmeasure
                rl += s["rougeLsum"].fmeasure
            n = len(decoded_preds)
            return {"rouge1": round(r1 / n, 4), "rouge2": round(r2 / n, 4), "rougeL": round(rl / n, 4)}

        metric_fn = compute_metrics
        best_metric = "rougeL"
        greater = True
    except ImportError:
        print("⚠ rouge_score not installed; using loss for checkpoint selection")
        metric_fn = None
        best_metric = "loss"
        greater = False

    # ---- training args -----------------------------------------------
    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="cosine",
        warmup_ratio=0.06,
        weight_decay=0.01,
        label_smoothing_factor=LABEL_SMOOTHING,
        logging_dir="./logs/summarizer",
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        predict_with_generate=True,
        generation_max_length=MAX_TARGET_LEN,
        fp16=torch.cuda.is_available(),
        load_best_model_at_end=True,
        metric_for_best_model=best_metric,
        greater_is_better=greater,
        save_total_limit=2,
        report_to="none",
    )

    # ---- train -------------------------------------------------------
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=metric_fn,
    )

    print(f"\n{'='*60}")
    print(f"Training {MODEL_NAME} on {TRAIN_SIZE} examples for {EPOCHS} epochs")
    print(f"  Effective batch size: {BATCH_SIZE * GRAD_ACCUM}")
    print(f"  Label smoothing: {LABEL_SMOOTHING}")
    print(f"  LR schedule: cosine, peak {LEARNING_RATE}")
    print(f"{'='*60}\n")
    trainer.train()

    # ---- save --------------------------------------------------------
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"\n✓ Model saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
