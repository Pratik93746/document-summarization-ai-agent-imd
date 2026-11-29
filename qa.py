"""
qa.py — Extractive question answering over retrieved chunks.

The QA model is chosen by evaluate.py: whichever candidate scores the
highest F1 on SQuAD v2 is written to models/best.json and loaded here.
SQuAD v2 models can also say "no answer", so the agent does not make up
answers that are not in the document.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BEST_FILE = os.path.join(HERE, "models", "best.json")
DEFAULT_QA_MODEL = "deepset/roberta-base-squad2"
NOT_FOUND = "I couldn't find the answer to that in this document."


def best_models() -> dict:
    if os.path.exists(BEST_FILE):
        with open(BEST_FILE) as f:
            return json.load(f)
    return {}


def device_index():
    import torch
    if torch.cuda.is_available():
        return 0
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return -1


def answer_sentence(context: str, start: int, end: int) -> str:
    """The full sentence that contains context[start:end]."""
    left = max(context.rfind(". ", 0, start), context.rfind("? ", 0, start), context.rfind("! ", 0, start))
    left = 0 if left < 0 else left + 2
    m = re.search(r"[.!?](\s|$)", context[end:])
    right = len(context) if m is None else end + m.start() + 1
    return context[left:right].strip()


def pick_best(candidates: list[dict], threshold: float) -> dict | None:
    """Highest-scoring non-empty candidate, or None if all are below threshold."""
    cands = [c for c in candidates if c.get("answer", "").strip()]
    if not cands:
        return None
    best = max(cands, key=lambda c: c["score"])
    return best if best["score"] >= threshold else None


class QASystem:
    def __init__(self, model_name: str | None = None, threshold: float | None = None,
                 fusion: bool | None = None):
        import transformers
        best = best_models()
        self.fusion = fusion if fusion is not None else best.get("fusion", True)
        self.model_name = model_name or best.get("qa_model") or DEFAULT_QA_MODEL
        self.threshold = threshold if threshold is not None else best.get("qa_threshold", 0.1)
        if self.model_name.startswith("./") or self.model_name.startswith("models/"):
            self.model_name = os.path.join(HERE, self.model_name)
        self.pipe = transformers.pipeline("question-answering", model=self.model_name,
                                          tokenizer=self.model_name, device=device_index())

    def predict_span(self, question: str, context: str) -> dict:
        """Single-context prediction (used for SQuAD evaluation). '' = no answer."""
        r = self.pipe(question=question, context=context, handle_impossible_answer=True,
                      max_answer_len=40)
        return r[0] if isinstance(r, list) else r

    def best_candidate(self, question: str, chunks: list[dict]) -> dict | None:
        """Best answer span over all passages, before the "not found" threshold.

        With fusion on, each span's QA confidence is multiplied by the
        passage's probability from the retriever/reranker (softmax over the
        retrieved passages), so a confident span in an irrelevant passage
        no longer wins.
        """
        weights = [1.0] * len(chunks)
        if self.fusion and chunks and all("retrieval_score" in c for c in chunks):
            r = np.array([c["retrieval_score"] for c in chunks], dtype=float)
            e = np.exp(r - r.max())
            weights = list(e / e.sum())
        candidates = []
        for ch, w in zip(chunks, weights):
            ctx = ch["text"]
            if not ctx.strip():
                continue
            try:
                out = self.pipe(question=question, context=ctx, top_k=3,
                                handle_impossible_answer=True, max_answer_len=40)
            except Exception:
                continue
            for r in (out if isinstance(out, list) else [out]):
                if r["answer"].strip():
                    candidates.append({**ch, "answer": r["answer"].strip(),
                                       "qa_score": float(r["score"]), "score": float(r["score"]) * w,
                                       "evidence": answer_sentence(ctx, r["start"], r["end"])})
        return pick_best(candidates, threshold=-1.0)

    def answer(self, question: str, chunks: list[dict]) -> dict:
        """chunks: [{"text", "retrieval_score"?, ...}] → best answer with evidence."""
        best = self.best_candidate(question, chunks)
        if best is None or best["score"] < self.threshold:
            return {"answer": NOT_FOUND, "score": 0.0, "evidence": "", "found": False,
                    "sources": chunks}
        return {**best, "found": True, "sources": chunks}
