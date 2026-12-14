"""Builds (and memoises) the heavy objects a run needs: chunks, indexes, models, LLM.

Memoising by key lets one process evaluate several ladder configs without
re-embedding the corpus or reloading models for each.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path

from rag_eval.chunking import Chunk, chunk_corpus
from rag_eval.config import ChunkingConfig, ExperimentConfig, Settings
from rag_eval.data.loader import load_corpus
from rag_eval.llm import build_llm
from rag_eval.llm.base import LLMClient
from rag_eval.retrieval.bm25 import BM25Index
from rag_eval.retrieval.dense import DenseIndex
from rag_eval.retrieval.encoders import Embedder, Reranker, STCrossEncoder, STEmbedder
from rag_eval.retrieval.pipeline import Retriever


@cache
def corpus(raw_dir: str) -> dict[int, str]:
    return load_corpus(Path(raw_dir))


@cache
def embedder(name: str) -> Embedder:
    return STEmbedder(name)


@cache
def reranker(name: str) -> Reranker:
    return STCrossEncoder(name)


@cache
def _chunks(raw_dir: str, strategy: str, size: int, overlap: int) -> tuple[Chunk, ...]:
    cfg = ChunkingConfig(strategy=strategy, size=size, overlap=overlap)
    return tuple(chunk_corpus(corpus(raw_dir), cfg))


@cache
def _dense(raw_dir: str, chunk_key: tuple[str, int, int], model: str, cache_dir: str) -> DenseIndex:
    return DenseIndex(list(_chunks(raw_dir, *chunk_key)), embedder(model), Path(cache_dir))


@cache
def _bm25(raw_dir: str, chunk_key: tuple[str, int, int]) -> BM25Index:
    return BM25Index(list(_chunks(raw_dir, *chunk_key)))


@dataclass
class Components:
    retriever: Retriever
    llm: LLMClient | None
    embedder: Embedder


def build_llm_from_settings(settings: Settings, cfg: ExperimentConfig) -> LLMClient:
    model = settings.llm_model or cfg.models.llm
    return build_llm(
        model,
        fake=settings.use_fake_llm,
        api_key=settings.gemini_api_key,
        cache_path=str(settings.artifacts_dir / "llm_cache.sqlite"),
        rpm=settings.llm_rpm,
    )


def build_components(
    cfg: ExperimentConfig, settings: Settings, llm: LLMClient | None = None
) -> Components:
    raw = str(settings.data_dir / "raw")
    c = cfg.chunking
    key = (c.strategy, c.size, c.overlap)
    r = cfg.retrieval
    need_llm = cfg.generation.enabled or r.query_transform != "none"
    if need_llm and llm is None:
        llm = build_llm_from_settings(settings, cfg)
    idx_dir = str(settings.artifacts_dir / "index")
    retriever = Retriever(
        r,
        list(_chunks(raw, *key)),
        corpus(raw),
        dense=_dense(raw, key, cfg.models.embedder, idx_dir) if r.mode != "bm25" else None,
        bm25=_bm25(raw, key) if r.mode != "dense" else None,
        reranker=reranker(cfg.models.reranker) if r.rerank else None,
        llm=llm,
        parent_context=c.strategy == "parent_child",
    )
    return Components(retriever, llm, embedder(cfg.models.embedder))
