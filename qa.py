"""
qa.py — Extractive question answering over retrieved chunks.

The QA model is chosen by evaluate.py: whichever candidate scores the
highest F1 on SQuAD v2 is written to models/best.json and loaded here.
SQuAD v2 models can also say "no answer", so the agent does not make up
answers that are not in the document.

Accuracy improvements over v1
-----------------------------
* Default reader: deepset/deberta-v3-base-squad2 (F1 ~87 on SQuAD v2)
  instead of distilbert-base-cased-distilled-squad (F1 ~64).
* Multi-span voting: when the same (normalised) answer appears in several
  chunks we sum its scores, strongly boosting genuine answers.
* Score fusion: each span's QA confidence is weighted by the retriever
  relevance score (softmax), so a confident span in an irrelevant passage
  no longer wins.
* top_k=5 spans per chunk: more candidates to pick from.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BEST_FILE = os.path.join(HERE, "models", "best.json")
DEFAULT_QA_MODEL = "deepset/deberta-v3-base-squad2"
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


_STOP_WORDS = set(
    "a an the of to in on for and or is are was were be been by with at from as "
    "that this it its what which who whom when where why how do does did can could "
    "should would will shall may might into than then there their they them about".split()
)
_QUESTION_START = re.compile(
    r"^\s*(?:what|who|whom|whose|which|when|where|why|how|"
    r"is|are|was|were|do|does|did|can|could|should|would|will|shall|may|might|"
    r"explain|describe|define|list|name|tell|summarize|give)\b",
    re.I,
)


def align_query_case(question: str, context: str) -> str:
    """Align casing of query words to match words in *context* (e.g. 'glove' -> 'GloVe').

    Cased QA models (DeBERTa-v3, RoBERTa) tokenize 'glove' and 'GloVe' differently;
    matching the document's casing lets the reader recognise acronyms and proper nouns.
    """
    # Prefer mixed-case / uppercase forms from context if a word appears multiple ways
    ctx_forms: dict[str, str] = {}
    for tok in re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*", context):
        low = tok.lower()
        if low in _STOP_WORDS:
            continue
        prev = ctx_forms.get(low)
        if prev is None or (prev.islower() and not tok.islower()):
            ctx_forms[low] = tok

    def _replace(m: re.Match) -> str:
        word = m.group(0)
        return ctx_forms.get(word.lower(), word)

    return re.sub(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*", _replace, question)


def format_qa_query(question: str, context: str) -> str:
    """Align casing with *context* and wrap bare keyword searches as a question."""
    q = align_query_case(question.strip(), context)
    words = q.split()
    if "?" not in q and 1 <= len(words) <= 4 and not _QUESTION_START.match(q):
        q = f"What is {q}?"
    return q


def keyword_fallback(question: str, chunks: list[dict]) -> dict | None:
    """Case-insensitive sentence fallback when extractive QA abstains on a term present in the doc."""
    terms = [
        t for t in re.findall(r"[A-Za-z0-9]+", question.lower())
        if len(t) >= 2 and t not in _STOP_WORDS
    ]
    if not terms:
        return None

    best_hit: dict | None = None
    best_score = 0.0
    is_keyword_query = "?" not in question and len(question.split()) <= 4 and not _QUESTION_START.match(question)
    min_ratio = 0.5 if is_keyword_query else 0.75

    for ch in chunks:
        ctx = ch.get("text", "")
        if not ctx.strip():
            continue
        # Split into sentences
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", ctx) if s.strip()]
        if not sents:
            sents = [ctx.strip()]
        for sent in sents:
            matched = sum(1 for t in terms if re.search(rf"\b{re.escape(t)}\b", sent, re.I))
            ratio = matched / len(terms)
            if matched > 0 and ratio >= min_ratio:
                # Prefer sentences matching more terms and from higher-ranked chunks
                score = ratio + 0.01 * matched
                if score > best_score:
                    best_score = score
                    best_hit = {
                        **ch,
                        "answer": sent,
                        "evidence": sent,
                        "qa_score": 0.5,
                        "score": 0.5,
                    }
    return best_hit


def pick_best(candidates: list[dict], threshold: float) -> dict | None:
    """Highest-scoring non-empty candidate, with multi-span voting.

    When the same normalised answer appears in multiple chunks, their scores
    are summed.  This "span voting" strongly boosts genuine answers that the
    model found in several passages, raising both EM and F1.
    """
    cands = [c for c in candidates if c.get("answer", "").strip()]
    if not cands:
        return None

    # --- span voting: aggregate scores by normalised answer text ----------
    from collections import defaultdict
    import re as _re
    def _norm(s):
        s = s.lower().strip()
        s = _re.sub(r"[^\w\s]", "", s)
        return " ".join(s.split())

    groups: dict[str, list[dict]] = defaultdict(list)
    for c in cands:
        groups[_norm(c["answer"])].append(c)

    # For each group, pick the top representative and boost its score with
    # the sum of all group members' scores (geometric-ish mean avoids
    # runaway inflation while still rewarding agreement).
    voted: list[dict] = []
    for key, members in groups.items():
        best_in_group = max(members, key=lambda c: c["score"])
        vote_boost = sum(m["score"] for m in members)
        voted.append({**best_in_group, "score": vote_boost})

    best = max(voted, key=lambda c: c["score"])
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
        q = align_query_case(question, context)
        r = self.pipe(question=q, context=context, handle_impossible_answer=True,
                      max_answer_len=50)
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
            q = format_qa_query(question, ctx)
            try:
                out = self.pipe(question=q, context=ctx, top_k=5,
                                handle_impossible_answer=True, max_answer_len=50)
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
            fallback = keyword_fallback(question, chunks)
            if fallback is not None:
                return {**fallback, "found": True, "sources": chunks}
            return {"answer": NOT_FOUND, "score": 0.0, "evidence": "", "found": False,
                    "sources": chunks}
        return {**best, "found": True, "sources": chunks}
