"""Sparse lexical retrieval with BM25 (rank_bm25)."""

from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Okapi

from rag_eval.chunking import Chunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")
# A tiny stopword list: BM25's IDF already down-weights common words, this just
# stops question words ("what", "did") from matching everything.
_STOP = frozenset(
    [
        "a",
        "an",
        "the",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "is",
        "was",
        "were",
        "are",
        "be",
        "did",
        "do",
        "does",
        "what",
        "which",
        "who",
    ]
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP]


class BM25Index:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self._bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        scores = self._bm25.get_scores(tokenize(query))
        top = np.argsort(-scores, kind="stable")[:k]
        return [(self.chunks[i].chunk_id, float(scores[i])) for i in top]
