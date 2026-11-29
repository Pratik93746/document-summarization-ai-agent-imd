"""
retriever.py — Hybrid retrieval: BM25 + dense embeddings + cross-encoder rerank.

1. BM25 (keyword match, implemented here, no model needed)
2. Dense semantic search with a sentence-embedding model (bge-small)
3. Reciprocal-rank fusion of 1 and 2
4. Cross-encoder reranking of the fused top candidates

Every stage can be switched off, which is how evaluate.py measures how
much each one adds.  If a model cannot be loaded (e.g. offline), the
retriever falls back to the stages that work.
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

_STOP = set("""a an the of to in on for and or is are was were be been by with at from as
that this it its what which who whom when where why how do does did can could
should would will shall may might into than then there their they them""".split())

DENSE_MODEL = "BAAI/bge-base-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-12-v2"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]


class BM25Index:
    """Okapi BM25 over a list of strings."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avgdl = (sum(self.lens) / len(self.lens)) if self.lens else 0.0
        df = Counter(t for tf in self.tfs for t in tf)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        out = np.zeros(len(self.tfs))
        for i, (tf, dl) in enumerate(zip(self.tfs, self.lens)):
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1)))
            out[i] = s
        return out

    def search(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        s = self.scores(query)
        order = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in order]


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[int]:
    score: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            score[idx] = score.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(score, key=lambda i: -score[i])


class HybridRetriever:
    def __init__(self, use_dense: bool = True, use_rerank: bool = True, use_bm25: bool = True,
                 dense_model: str = DENSE_MODEL, rerank_model: str = RERANK_MODEL):
        self.use_dense, self.use_rerank, self.use_bm25 = use_dense, use_rerank, use_bm25
        self.dense_model_name, self.rerank_model_name = dense_model, rerank_model
        self._encoder = self._reranker = None
        self.texts: list[str] = []
        self.bm25: BM25Index | None = None
        self.emb: np.ndarray | None = None

    # lazily loaded models (shared across documents)
    @property
    def encoder(self):
        if self._encoder is None and self.use_dense:
            try:
                from sentence_transformers import SentenceTransformer
                self._encoder = SentenceTransformer(self.dense_model_name)
            except Exception as e:  # offline / not installed
                print(f"[retriever] dense model unavailable ({e}); using BM25 only")
                self.use_dense = False
        return self._encoder

    @property
    def reranker(self):
        if self._reranker is None and self.use_rerank:
            try:
                from sentence_transformers import CrossEncoder
                self._reranker = CrossEncoder(self.rerank_model_name)
            except Exception as e:
                print(f"[retriever] reranker unavailable ({e}); skipping rerank")
                self.use_rerank = False
        return self._reranker

    def build_index(self, texts: list[str], progress=None) -> None:
        """progress(done, total) is called after each batch of passages is embedded."""
        self.texts = list(texts)
        self.bm25 = BM25Index(self.texts)
        self.emb = None
        if self.use_dense and self.encoder is not None and self.texts:
            parts, step = [], 32
            for i in range(0, len(self.texts), step):
                parts.append(self.encoder.encode(self.texts[i:i + step], normalize_embeddings=True,
                                                 batch_size=step, convert_to_numpy=True))
                if progress:
                    progress(min(i + step, len(self.texts)), len(self.texts))
            self.emb = np.vstack(parts)

    def retrieve(self, query: str, k: int = 3, candidates: int = 30) -> list[dict]:
        """Returns [{"index", "text", "score"}] best first.

        candidates is widened to 30 so the reranker sees more diversity before
        pruning down to k.
        """
        if not self.texts:
            return []
        n = min(candidates, len(self.texts))
        rankings = []
        if self.use_bm25 or self.emb is None:
            rankings.append([i for i, _ in self.bm25.search(query, n)])
        if self.emb is not None:
            prefix = BGE_QUERY_PREFIX if "bge" in self.dense_model_name.lower() else ""
            q = self.encoder.encode([prefix + query], normalize_embeddings=True)[0]
            rankings.append([int(i) for i in np.argsort(-(self.emb @ q))[:n]])
        fused = reciprocal_rank_fusion(rankings)[:n] if len(rankings) > 1 else rankings[0]

        if self.use_rerank and self.reranker is not None:
            pairs = [(query, self.texts[i]) for i in fused]
            scores = self.reranker.predict(pairs, batch_size=32)
            order = np.argsort(-np.asarray(scores))
            ranked = [(fused[j], float(scores[j])) for j in order]
        else:
            ranked = [(i, 1.0 / (r + 1)) for r, i in enumerate(fused)]
        return [{"index": int(i), "text": self.texts[i], "score": s} for i, s in ranked[:k]]
