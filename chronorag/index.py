"""Hybrid retrieval: BM25 (lexical) + dense vectors, fused with Reciprocal Rank Fusion.

The dense side uses `sentence-transformers` when installed (pip install
chronorag[dense]); otherwise a dependency-free hashed TF-IDF embedder with word
n-grams and character trigrams, which still captures fuzzy/partial matches
("reimburse" ~ "reimbursement") that BM25 misses.
"""
from __future__ import annotations

import hashlib
import math
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np

from .documents import Chunk
from .text import tokenize

# Domain synonym expansion applied to queries (cheap, transparent, editable).
SYNONYMS: dict[str, list[str]] = {
    "per diem": ["meal allowance", "daily meal"],
    "pto": ["annual leave", "vacation"],
    "vacation": ["annual leave"],
    "holiday": ["annual leave"],
    "maternity": ["parental leave"],
    "paternity": ["parental leave"],
    "hotel": ["lodging", "accommodation"],
    "lodging": ["hotel"],
    "expense report": ["expense claim", "reimbursement"],
    "reimbursed": ["reimbursement", "expense claim"],
    "fly": ["air travel", "flight"],
    "train": ["rail"],
    "sick day": ["sick leave"],
}


def expand_query(q: str) -> str:
    low = q.lower()
    extra = [syn for k, syns in SYNONYMS.items() if k in low for syn in syns]
    return q if not extra else q + " " + " ".join(extra)


def _doc_text(c: Chunk) -> str:
    # Heading and title are repeated to give structural signals more weight.
    return f"{c.heading}. {c.heading}. {c.doc_title}. {c.text}"


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.4, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(d) for d in docs]
        self.lens = np.array([len(d) for d in docs], dtype=float)
        self.avg = float(self.lens.mean()) if len(docs) else 0.0
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.tfs))
        for i, tf in enumerate(self.tfs):
            norm = self.k1 * (1 - self.b + self.b * self.lens[i] / (self.avg or 1))
            s = 0.0
            for t in query:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + norm)
            out[i] = s
        return out


class HashingEmbedder:
    """Signed feature hashing of word uni/bi-grams + char trigrams, IDF weighted."""

    def __init__(self, dim: int = 4096):
        self.dim = dim
        self.idf: np.ndarray | None = None

    def _features(self, text: str) -> list[str]:
        words = tokenize(text)
        feats = [f"w:{w}" for w in words]
        feats += [f"b:{a}_{b}" for a, b in zip(words, words[1:])]
        for w in words:
            padded = f"#{w}#"
            feats += [f"c:{padded[i:i + 3]}" for i in range(len(padded) - 2)]
        return feats

    def _hash(self, f: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
        return h % self.dim, (1.0 if (h >> 63) & 1 else -1.0)

    def _raw(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim)
        for f, cnt in Counter(self._features(text)).items():
            idx, sign = self._hash(f)
            v[idx] += sign * (1 + math.log(cnt))
        return v

    def fit(self, texts: list[str]) -> "HashingEmbedder":
        df = np.zeros(self.dim)
        for t in texts:
            idxs = {self._hash(f)[0] for f in self._features(t)}
            df[list(idxs)] += 1
        self.idf = np.log((1 + len(texts)) / (1 + df)) + 1
        return self

    def encode(self, texts: Iterable[str]) -> np.ndarray:
        assert self.idf is not None, "call fit() first"
        m = np.stack([self._raw(t) * self.idf for t in texts])
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.where(norms == 0, 1, norms)


class SentenceTransformerEmbedder:
    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # optional dep

        self.model = SentenceTransformer(model)

    def fit(self, texts: list[str]) -> "SentenceTransformerEmbedder":
        return self

    def encode(self, texts: Iterable[str]) -> np.ndarray:
        return np.asarray(self.model.encode(list(texts), normalize_embeddings=True))


def make_embedder(kind: str = "auto"):
    if kind in ("auto", "st"):
        try:
            return SentenceTransformerEmbedder()
        except Exception:
            if kind == "st":
                raise
    return HashingEmbedder()


@dataclass
class Hit:
    chunk: Chunk
    score: float
    bm25_rank: int | None
    dense_rank: int | None


class HybridIndex:
    def __init__(self, chunks: list[Chunk], embedder: str = "auto", rrf_k: int = 60):
        self.chunks = chunks
        self.rrf_k = rrf_k
        texts = [_doc_text(c) for c in chunks]
        self.bm25 = BM25([tokenize(t) for t in texts])
        self.embedder = make_embedder(embedder).fit(texts)
        self.vectors = self.embedder.encode(texts)
        self.embedder_name = type(self.embedder).__name__

    def search(
        self,
        query: str,
        k: int = 8,
        where: Callable[[Chunk], bool] | None = None,
        depth: int = 50,
    ) -> list[Hit]:
        q = expand_query(query)
        mask = np.array([where(c) if where else True for c in self.chunks])
        if not mask.any():
            return []
        lex = self.bm25.scores(tokenize(q))
        dense = self.vectors @ self.embedder.encode([q])[0]
        lex[~mask], dense[~mask] = -np.inf, -np.inf

        def ranks(scores: np.ndarray) -> dict[int, int]:
            order = [i for i in np.argsort(-scores)[:depth] if np.isfinite(scores[i])]
            return {i: r for r, i in enumerate(order) if scores[i] > 0 or scores is dense}

        lr, dr = ranks(lex), ranks(dense)
        fused: dict[int, float] = {}
        for i in set(lr) | set(dr):
            s = 0.0
            if i in lr:
                s += 1.0 / (self.rrf_k + lr[i] + 1)
            if i in dr:
                s += 1.0 / (self.rrf_k + dr[i] + 1)
            fused[i] = s
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        return [Hit(self.chunks[i], fused[i], lr.get(i), dr.get(i)) for i in top]
