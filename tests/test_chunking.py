import pytest

from rag_eval.chunking import chunk_corpus, fixed_size_chunks
from rag_eval.config import ChunkingConfig


def test_fixed_size_windows_overlap_and_cover_text() -> None:
    text = " ".join(f"w{i}" for i in range(10))
    chunks = fixed_size_chunks(7, text, size=4, overlap=1)
    assert [c.text for c in chunks] == ["w0 w1 w2 w3", "w3 w4 w5 w6", "w6 w7 w8 w9"]
    assert [c.chunk_id for c in chunks] == ["p7-c0", "p7-c1", "p7-c2"]
    assert all(c.parent_id == 7 for c in chunks)


def test_short_text_is_one_chunk_and_empty_is_none() -> None:
    assert len(fixed_size_chunks(1, "only three words", size=10, overlap=2)) == 1
    assert fixed_size_chunks(1, "   ", size=10, overlap=2) == []


def test_overlap_must_be_smaller_than_size() -> None:
    with pytest.raises(ValueError):
        fixed_size_chunks(0, "a b c", size=3, overlap=3)
    with pytest.raises(ValueError):
        ChunkingConfig(size=8, overlap=8)


def test_chunk_corpus_keeps_parent_ids(corpus: dict[int, str]) -> None:
    chunks = chunk_corpus(corpus, ChunkingConfig(strategy="parent_child", size=5, overlap=1))
    assert {c.parent_id for c in chunks} == set(corpus)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
