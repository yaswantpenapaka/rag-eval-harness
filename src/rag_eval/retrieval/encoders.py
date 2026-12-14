"""Thin wrappers around embedding / cross-encoder models.

Retrievers depend on the small Protocols below rather than on
sentence-transformers directly, so unit tests can inject tiny deterministic
fakes and never download a model.
"""

from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str

    def encode(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        """Return L2-normalised float32 vectors, one row per text."""
        ...


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


# BGE models are trained with this instruction on the query side only.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class STEmbedder:
    """sentence-transformers bi-encoder (CPU)."""

    def __init__(self, model_name: str, batch_size: int = 64) -> None:
        from sentence_transformers import SentenceTransformer  # lazy: slow import

        self.name = model_name
        self._model = SentenceTransformer(model_name, device="cpu")
        self._batch_size = batch_size

    def encode(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        if is_query and "bge" in self.name.lower():
            texts = [BGE_QUERY_PREFIX + t for t in texts]
        vecs = self._model.encode(
            texts, batch_size=self._batch_size, normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vecs, dtype=np.float32)


class STCrossEncoder:
    """sentence-transformers cross-encoder used for reranking."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(model_name, device="cpu")

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        return [float(s) for s in self._model.predict([(query, t) for t in texts])]


class HashEmbedder:
    """Deterministic bag-of-words hashing embedder for tests (no downloads)."""

    name = "hash-embedder"

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def encode(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                h = int(hashlib.md5(w.strip(".,?!").encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-9)


class OverlapReranker:
    """Word-overlap scorer standing in for a cross-encoder in tests."""

    def score(self, query: str, texts: list[str]) -> list[float]:
        q = set(query.lower().split())
        return [len(q & set(t.lower().split())) / (len(q) or 1) for t in texts]
