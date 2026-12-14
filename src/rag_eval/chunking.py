"""Chunking strategies.

Retrieval quality is evaluated at the *passage* level (a chunk counts as a hit
for the passage it came from), so different chunkers are comparable on the
same relevance labels.
"""

from __future__ import annotations

from dataclasses import dataclass

from rag_eval.config import ChunkingConfig


@dataclass(frozen=True)
class Chunk:
    """A retrievable unit. `parent_id` is the source passage id."""

    chunk_id: str
    parent_id: int
    text: str


def fixed_size_chunks(passage_id: int, text: str, size: int, overlap: int) -> list[Chunk]:
    """Split text into windows of `size` words that overlap by `overlap` words.

    Word windows (not characters) keep chunks readable and model-agnostic; the
    overlap stops an answer from being cut in half at a boundary.
    """
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    words = text.split()
    if not words:
        return []
    step = size - overlap
    chunks: list[Chunk] = []
    start = 0
    while True:
        window = words[start : start + size]
        chunks.append(Chunk(f"p{passage_id}-c{len(chunks)}", passage_id, " ".join(window)))
        if start + size >= len(words):
            break
        start += step
    return chunks


def chunk_corpus(passages: dict[int, str], cfg: ChunkingConfig) -> list[Chunk]:
    """Chunk every passage.

    For `parent_child` the *retrieval* units are the same small windows; the
    difference is at generation time, where the whole parent passage is sent to
    the LLM (see `rag_eval.retrieval.pipeline.Retriever.contexts`).
    """
    out: list[Chunk] = []
    for pid, text in passages.items():
        out.extend(fixed_size_chunks(pid, text, cfg.size, cfg.overlap))
    return out
