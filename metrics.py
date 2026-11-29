"""
metrics.py — Official SQuAD v2 scoring (Exact Match and token F1).

Same normalisation as the official SQuAD evaluation script, implemented
locally so evaluation needs no downloads.  An empty gold list means the
question is unanswerable; the only correct prediction is then "".
"""
from __future__ import annotations

import collections
import re
import string


def normalize_answer(s: str) -> str:
    """Lower-case, strip punctuation, articles and extra whitespace."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _tokens(s: str) -> list[str]:
    return normalize_answer(s).split() if s else []


def _f1_single(pred: str, gold: str) -> float:
    p, g = _tokens(pred), _tokens(gold)
    if not p or not g:
        return float(p == g)
    common = collections.Counter(p) & collections.Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(g)
    return 2 * precision * recall / (precision + recall)


def exact_match(pred: str, golds: list[str]) -> int:
    if not golds:  # unanswerable
        return int(normalize_answer(pred) == "")
    return int(max(normalize_answer(pred) == normalize_answer(g) for g in golds))


def f1_score(pred: str, golds: list[str]) -> float:
    if not golds:
        return float(normalize_answer(pred) == "")
    return max(_f1_single(pred, g) for g in golds)


def squad_scores(preds: list[str], golds: list[list[str]]) -> dict:
    """Aggregate EM / F1 (0–100) plus HasAns / NoAns breakdown."""
    assert len(preds) == len(golds)
    out = {"n": len(preds)}
    groups = {"all": range(len(preds)),
              "has_ans": [i for i, g in enumerate(golds) if g],
              "no_ans": [i for i, g in enumerate(golds) if not g]}
    for name, idx in groups.items():
        idx = list(idx)
        if not idx:
            continue
        em = 100.0 * sum(exact_match(preds[i], golds[i]) for i in idx) / len(idx)
        f1 = 100.0 * sum(f1_score(preds[i], golds[i]) for i in idx) / len(idx)
        if name == "all":
            out["exact"], out["f1"] = round(em, 2), round(f1, 2)
        else:
            out[f"{name}_exact"], out[f"{name}_f1"], out[f"{name}_n"] = round(em, 2), round(f1, 2), len(idx)
    return out
