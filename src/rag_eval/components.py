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
from rag_eval.judge.jev_judge import JevJudge
from rag_eval.judge.llm_judge import Judge, LLMJudge
from rag_eval.llm import build_llm
from rag_eval.llm.base import LLMClient
from rag_eval.llm.usage import LEDGER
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
    judge: Judge | None = None  # None -> the runner falls back to LLMJudge(llm)


def _cache_path(settings: Settings) -> str:
    return str(settings.artifacts_dir / "llm_cache.sqlite")


def build_llm_from_settings(settings: Settings, cfg: ExperimentConfig) -> LLMClient:
    LEDGER.max_cost_usd = settings.max_cost_usd
    provider, model = settings.resolve_llm(cfg)
    return build_llm(
        model,
        fake=settings.use_fake_llm,
        api_key=settings.api_key(provider),
        cache_path=_cache_path(settings),
        rpm=settings.llm_rpm,
        provider=provider,
    )


def build_judge_from_settings(
    settings: Settings, cfg: ExperimentConfig, llm: LLMClient | None = None
) -> Judge:
    """Jev decision judge by default; an LLM rubric judge for openai/gemini."""
    LEDGER.max_cost_usd = settings.max_cost_usd
    provider, model = settings.resolve_judge(cfg)
    client = build_llm(
        model,
        fake=settings.use_fake_llm,
        api_key=settings.api_key(provider),
        cache_path=_cache_path(settings),
        rpm=settings.llm_rpm,
        provider=provider,
    )
    return JevJudge(client) if provider == "jev" else LLMJudge(client)


def build_components(
    cfg: ExperimentConfig, settings: Settings, llm: LLMClient | None = None, judge: bool = True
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
    llm_judge = (
        build_judge_from_settings(settings, cfg) if cfg.generation.enabled and judge else None
    )
    return Components(retriever, llm, embedder(cfg.models.embedder), llm_judge)
