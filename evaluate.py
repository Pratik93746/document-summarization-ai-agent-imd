"""
evaluate.py — Measures accuracy, and shows how much each improvement adds.

  1. QA model        EM / F1 on SQuAD v2 dev for each candidate reader model
  2. Retrieval       Recall@1 / @3 inside each document, for the original MiniLM
                     search, BM25, bge, hybrid and hybrid + reranker
  3. Improvement     The whole agent (chunk → retrieve → answer) on full held-out
                     documents, starting from the ORIGINAL v1 setup and adding one
                     improvement per step (better retrieval, SQuAD v2 reader,
                     score fusion + tuned threshold, stronger readers)
  4. Summarisation   ROUGE-1/2/L on CNN/DailyMail (Lead-3, TextRank, BART)

Writes results.json and models/best.json (the best configuration), which the
app loads automatically.

    python evaluate.py                 # everything (~45–90 min on an M-series Mac)
    python evaluate.py --fast          # smaller samples (~15 min)
    python evaluate.py --no-large      # skip the slow DeBERTa-v3-large step
    python evaluate.py --only improve
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

from data import load_cnn_dailymail, load_squad_articles
from extract import chunk_units
from metrics import squad_scores

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results.json")
BEST = os.path.join(HERE, "models", "best.json")

QA_CANDIDATES = ["distilbert-base-cased-distilled-squad",   # original v1 model (SQuAD 1.1, cannot abstain)
                 "deepset/roberta-base-squad2",
                 "deepset/deberta-v3-base-squad2"]          # v2 default — higher accuracy


def log(msg):
    print(msg, flush=True)


# ------------------------------------------------------------------ 1. QA
def eval_qa_models(models: list[str], n: int) -> dict:
    from train_qa import evaluate_model
    out = {}
    for m in models:
        log(f"\n[QA] {m}  (SQuAD v2 dev, n={n})")
        t0 = time.time()
        try:
            out[m] = evaluate_model(m, n=n)
            out[m]["seconds"] = round(time.time() - t0)
            log(f"  EM={out[m]['exact']}  F1={out[m]['f1']}")
        except Exception as e:
            log(f"  skipped: {e}")
    return out


# ----------------------------------------------------------- 2. Retrieval
def split_articles(n_articles: int):
    """Two disjoint sets of SQuAD v2 dev articles: (test, tune)."""
    arts = load_squad_articles("validation")
    random.Random(0).shuffle(arts)
    return arts[:n_articles], arts[n_articles:2 * n_articles]


RETRIEVERS = {   # name → HybridRetriever settings
    "minilm (v1 original)": dict(use_bm25=False, use_dense=True, use_rerank=False,
                                 dense_model="sentence-transformers/all-MiniLM-L6-v2"),
    "bm25": dict(use_bm25=True, use_dense=False, use_rerank=False),
    "bge-base dense": dict(use_bm25=False, use_dense=True, use_rerank=False),
    "hybrid": dict(use_bm25=True, use_dense=True, use_rerank=False),
    "hybrid+rerank": dict(use_bm25=True, use_dense=True, use_rerank=True),
}
_RET_CACHE: dict = {}


def get_retriever(name: str):
    """One retriever per config; embedding/rerank models are loaded once and shared."""
    from retriever import HybridRetriever
    if name not in _RET_CACHE:
        cfg = RETRIEVERS[name]
        r = HybridRetriever(**cfg)
        for other in _RET_CACHE.values():  # reuse already-loaded models
            if cfg.get("use_dense") and other.dense_model_name == r.dense_model_name and other._encoder:
                r._encoder = other._encoder
            if cfg.get("use_rerank") and other._reranker:
                r._reranker = other._reranker
        if (cfg.get("use_dense") and r.encoder is None) or (cfg.get("use_rerank") and r.reranker is None):
            return None
        _RET_CACHE[name] = r
    return _RET_CACHE[name]


def eval_retrieval(n_articles: int) -> dict:
    arts, _ = split_articles(n_articles)
    out = {}
    for name in RETRIEVERS:
        r = get_retriever(name)
        if r is None:
            log(f"[Retrieval] {name}: model unavailable, skipped")
            continue
        h1 = h3 = total = 0
        for art in arts:
            r.build_index([p["context"] for p in art["paragraphs"]])
            for gold, p in enumerate(art["paragraphs"]):
                for q in p["qas"]:
                    if not q["answers"]:
                        continue
                    got = [x["index"] for x in r.retrieve(q["question"], k=3)]
                    h1 += got[:1] == [gold]
                    h3 += gold in got
                    total += 1
        out[name] = {"recall@1": round(h1 / total, 4), "recall@3": round(h3 / total, 4),
                     "questions": total, "documents": len(arts)}
        log(f"[Retrieval] {name}: R@1={out[name]['recall@1']}  R@3={out[name]['recall@3']}  ({total} q)")
    return out


# ---------------------------------------- 3. End-to-end improvement study
# Each step adds one change on top of the previous one. All steps answer the
# same questions on the same held-out documents. Steps marked "tune" pick the
# "not found" threshold on a separate set of documents (the tune split).
STEPS = [
    ("1. Original v1: DistilBERT (SQuAD 1.1) + MiniLM search",
     dict(qa="distilbert-base-cased-distilled-squad", ret="minilm (v1 original)", fusion=False, threshold=0.2)),
    ("2. + Hybrid search (BM25 + bge-base) + reranker",
     dict(qa="distilbert-base-cased-distilled-squad", ret="hybrid+rerank", fusion=False, threshold=0.2)),
    ("3. + SQuAD v2 model that can say 'not found' (RoBERTa-base)",
     dict(qa="deepset/roberta-base-squad2", ret="hybrid+rerank", fusion=False, threshold=0.2)),
    ("4. + Score fusion + span voting + tuned threshold",
     dict(qa="deepset/roberta-base-squad2", ret="hybrid+rerank", fusion=True, threshold="tune")),
    ("5. + Stronger reader: DeBERTa-v3-base",
     dict(qa="deepset/deberta-v3-base-squad2", ret="hybrid+rerank", fusion=True, threshold="tune")),
    ("6. + Larger reader: DeBERTa-v3-large",
     dict(qa="deepset/deberta-v3-large-squad2", ret="hybrid+rerank", fusion=True, threshold="tune")),
]
THRESHOLDS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
_QA_CACHE: dict = {}


def get_qa(model: str):
    from qa import QASystem
    if model not in _QA_CACHE:
        _QA_CACHE[model] = QASystem(model, threshold=0.0)
    return _QA_CACHE[model]


def collect(qa_model: str, ret_name: str, fusion: bool, articles, max_q: int) -> list[dict]:
    """Run the full agent; keep the best candidate per question (before threshold)."""
    qa, ret = get_qa(qa_model), get_retriever(ret_name)
    qa.fusion = fusion
    records, t0 = [], time.time()
    for art in articles:
        units = [("Page", i + 1, p["context"]) for i, p in enumerate(art["paragraphs"])]
        ret.build_index([c.text for c in chunk_units(units)])
        qs = [q for p in art["paragraphs"] for q in p["qas"]]
        random.Random(0).shuffle(qs)
        for q in qs[:max_q]:
            hits = [{"text": h["text"], "retrieval_score": h["score"]}
                    for h in ret.retrieve(q["question"], k=3)]
            best = qa.best_candidate(q["question"], hits)
            records.append({"answer": best["answer"] if best else "",
                            "score": best["score"] if best else -1.0, "golds": q["answers"]})
    log(f"    {len(records)} questions in {time.time() - t0:.0f}s")
    return records


def score_at(records: list[dict], threshold: float) -> dict:
    preds = [r["answer"] if r["score"] >= threshold else "" for r in records]
    return squad_scores(preds, [r["golds"] for r in records])


def eval_improvement(n_articles: int, max_q: int, include_large: bool) -> list[dict]:
    test, tune = split_articles(n_articles)
    rows = []
    for name, cfg in STEPS:
        if "large" in cfg["qa"] and not include_large:
            continue
        log(f"\n[Improvement] {name}")
        try:
            thr = cfg["threshold"]
            if thr == "tune":
                tune_recs = collect(cfg["qa"], cfg["ret"], cfg["fusion"], tune, max_q)
                thr = max(THRESHOLDS, key=lambda t: score_at(tune_recs, t)["f1"])
                log(f"    tuned threshold = {thr}")
            s = score_at(collect(cfg["qa"], cfg["ret"], cfg["fusion"], test, max_q), thr)
        except Exception as e:
            log(f"    skipped: {e}")
            continue
        s.update({"step": name, "qa_model": cfg["qa"], "retriever": cfg["ret"],
                  "fusion": cfg["fusion"], "threshold": thr, "documents": len(test)})
        rows.append(s)
        log(f"    EM={s['exact']}  F1={s['f1']}  (answerable F1={s.get('has_ans_f1')}, "
            f"unanswerable acc={s.get('no_ans_exact')})")
    return rows


# --------------------------------------------------------- 4. Summarisation
def eval_summarization(models: list[str], n: int) -> dict:
    from rouge_score import rouge_scorer
    from summarize import Summarizer, textrank_summary
    from extract import split_sentences
    data = load_cnn_dailymail("test", n)
    sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeLsum"], use_stemmer=True)

    def score(preds):
        agg = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
        for p, d in zip(preds, data):
            r = sc.score(d["summary"], p.replace(". ", ".\n"))  # rougeLsum splits on newlines
            agg["rouge1"] += r["rouge1"].fmeasure
            agg["rouge2"] += r["rouge2"].fmeasure
            agg["rougeL"] += r["rougeLsum"].fmeasure
        return {k: round(100 * v / len(preds), 2) for k, v in agg.items()}

    out = {"lead-3": score([" ".join(split_sentences(d["article"])[:3]) for d in data]),
           "textrank": score([" ".join(textrank_summary(d["article"], 3)) for d in data])}
    log(f"[Summ] lead-3 {out['lead-3']}\n[Summ] textrank {out['textrank']}")
    for m in models:
        try:
            s = Summarizer(m)
            t0 = time.time()
            out[m] = score([s.summarize_text(d["article"], max_len=128, min_len=30) for d in data])
            out[m]["seconds"] = round(time.time() - t0)
            log(f"[Summ] {m} {out[m]}")
        except Exception as e:
            log(f"[Summ] {m} skipped: {e}")
    return out


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--only", choices=["qa", "retrieval", "improve", "summarization"])
    ap.add_argument("--no-large", action="store_true", help="skip the slow DeBERTa-v3-large step")
    a = ap.parse_args()
    n_qa, n_art, max_q, n_sum = (300, 8, 25, 50) if a.fast else (1000, 15, 40, 150)

    results = json.load(open(RESULTS)) if os.path.exists(RESULTS) else {}
    best = json.load(open(BEST)) if os.path.exists(BEST) else {}
    run = lambda part: a.only in (None, part)

    if run("qa"):
        cands = QA_CANDIDATES + ([] if a.no_large else ["deepset/deberta-v3-large-squad2"])
        if os.path.isdir(os.path.join(HERE, "models", "qa")):
            cands.append("models/qa")
        results["qa"] = eval_qa_models(cands, n_qa)
        if results["qa"] and "qa_model" not in best:
            best["qa_model"] = max(results["qa"], key=lambda m: results["qa"][m]["f1"])
            log(f"\n>>> Best QA model: {best['qa_model']}")

    if run("retrieval"):
        results["retrieval"] = eval_retrieval(n_art)

    if run("improve"):
        rows = eval_improvement(n_art, max_q, include_large=not a.no_large)
        if rows:
            results["improvement"] = rows
            final = max(rows, key=lambda r: r["f1"])
            results["end_to_end"] = final
            best.update({"qa_model": final["qa_model"], "qa_threshold": final["threshold"],
                         "fusion": final["fusion"]})
            base = rows[0]
            log(f"\n>>> Whole-agent F1: {base['f1']} (original) -> {final['f1']} (best), "
                f"+{round(final['f1'] - base['f1'], 2)} points.  Using {final['qa_model']}")

    if run("summarization"):
        cands = ["facebook/bart-large-cnn"]
        if os.path.isdir(os.path.join(HERE, "models", "summarizer")):
            cands.append("models/summarizer")
        results["summarization"] = eval_summarization(cands, n_sum)
        abstractive = {k: v for k, v in results["summarization"].items() if k not in ("lead-3", "textrank")}
        if abstractive:
            best["summarizer"] = max(abstractive, key=lambda m: abstractive[m]["rougeL"])
            log(f">>> Best summariser: {best['summarizer']}")

    os.makedirs(os.path.dirname(BEST), exist_ok=True)
    json.dump(results, open(RESULTS, "w"), indent=2)
    json.dump(best, open(BEST, "w"), indent=2)
    log(f"\nSaved {RESULTS} and {BEST}")


if __name__ == "__main__":
    main()
