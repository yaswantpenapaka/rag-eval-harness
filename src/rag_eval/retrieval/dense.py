"""Dense retrieval with FAISS (exact inner product on normalised vectors = cosine)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import faiss
import numpy as np

from rag_eval.chunking import Chunk
from rag_eval.retrieval.encoders import Embedder


class DenseIndex:
    """Exact (flat) index: 3k-10k chunks fit easily, and exact search removes ANN
    approximation error as a confound when comparing retrieval methods."""

    def __init__(self, chunks: list[Chunk], embedder: Embedder, cache_dir: Path | None = None):
        self.chunks = chunks
        self.embedder = embedder
        vecs = self._load_or_embed(cache_dir)
        self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)

    def _load_or_embed(self, cache_dir: Path | None) -> np.ndarray:
        # Cache key = model + exact chunk ids/texts, so any chunking change re-embeds.
        h = hashlib.sha256(self.embedder.name.encode())
        for c in self.chunks:
            h.update(c.chunk_id.encode())
            h.update(c.text.encode())
        path = cache_dir / f"emb-{h.hexdigest()[:16]}.npy" if cache_dir else None
        if path is not None and path.exists():
            return np.load(path)
        vecs = self.embedder.encode([c.text for c in self.chunks])
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, vecs)
        return vecs

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        return self.search_vector(self.embedder.encode([query], is_query=True)[0], k)

    def search_text_as_document(self, text: str, k: int) -> list[tuple[str, float]]:
        """Embed text with the *document* encoder side (used by HyDE's fake passage)."""
        return self.search_vector(self.embedder.encode([text])[0], k)

    def search_vector(self, vec: np.ndarray, k: int) -> list[tuple[str, float]]:
        scores, idx = self.index.search(vec.reshape(1, -1).astype(np.float32), k)
        return [
            (self.chunks[i].chunk_id, float(s))
            for i, s in zip(idx[0], scores[0], strict=True)
            if i >= 0
        ]
