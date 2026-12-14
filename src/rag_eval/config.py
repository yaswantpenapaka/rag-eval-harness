"""Experiment configuration (YAML -> Pydantic) and runtime settings (env vars).

Why two layers: an *experiment config* describes WHAT is being tested and is
committed to git (one YAML per ladder level, one change per step). *Settings*
describe WHERE things live and secrets; they come from the environment and are
never committed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import AliasChoices, BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ChunkingConfig(BaseModel):
    """How passages are split into retrievable units."""

    strategy: Literal["fixed", "parent_child"] = "fixed"
    size: int = Field(64, gt=0, description="Words per chunk (child size for parent_child).")
    overlap: int = Field(16, ge=0)

    @model_validator(mode="after")
    def _overlap_smaller_than_size(self) -> ChunkingConfig:
        if self.overlap >= self.size:
            raise ValueError("overlap must be smaller than size")
        return self


class RetrievalConfig(BaseModel):
    """Which retriever(s) to use and how many results flow between stages."""

    mode: Literal["dense", "bm25", "hybrid"] = "dense"
    candidates: int = Field(50, gt=0, description="Chunks fetched per retriever before fusion.")
    rrf_k: int = Field(60, gt=0, description="RRF damping constant (60 is the paper default).")
    rerank: bool = False
    rerank_top_n: int = Field(20, gt=0, description="Fused candidates re-scored by cross-encoder.")
    query_transform: Literal["none", "hyde", "multi_query"] = "none"
    n_queries: int = Field(3, gt=0, description="Paraphrases for multi_query.")
    context_k: int = Field(5, gt=0, description="Passages handed to the LLM.")


class AbstentionConfig(BaseModel):
    """Retrieval-score gate: refuse before calling the LLM if evidence is weak."""

    enabled: bool = False
    threshold: float | None = Field(
        None, description="Fixed threshold; None means tune it on the validation split."
    )


class GenerationConfig(BaseModel):
    """Prompt style for answering."""

    enabled: bool = True
    mode: Literal["plain", "grounded"] = "plain"
    abstention: AbstentionConfig = AbstentionConfig()


class ModelsConfig(BaseModel):
    embedder: str = "BAAI/bge-small-en-v1.5"
    reranker: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    llm: str = "gemini-3.5-flash-lite"


class ExperimentConfig(BaseModel):
    """One rung of the RAG ladder."""

    name: str
    level: str
    description: str = ""
    seed: int = 0
    chunking: ChunkingConfig = ChunkingConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    generation: GenerationConfig = GenerationConfig()
    models: ModelsConfig = ModelsConfig()

    @property
    def needs_llm_for_retrieval(self) -> bool:
        """HyDE / multi-query call the LLM before retrieval, so offline retrieval is mock."""
        return self.retrieval.query_transform != "none"


def load_config(path: str | Path) -> ExperimentConfig:
    """Parse and validate an experiment YAML."""
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return ExperimentConfig.model_validate(raw)


class Settings(BaseSettings):
    """Runtime settings from env / .env (prefix RAG_EVAL_, except the API key)."""

    # Process env wins over .env (pydantic-settings default precedence).
    model_config = SettingsConfigDict(
        env_prefix="RAG_EVAL_", env_file=".env", extra="ignore", populate_by_name=True
    )

    gemini_api_key: str | None = Field(default=None, validation_alias="GEMINI_API_KEY")
    offline: bool = False
    # Overrides config.models.llm when set (GEMINI_MODEL in .env).
    llm_model: str | None = Field(
        default=None, validation_alias=AliasChoices("GEMINI_MODEL", "RAG_EVAL_LLM_MODEL")
    )
    llm_rpm: int = 8  # client-side rate limit; Gemini free tier is ~10 RPM for flash
    data_dir: Path = Path("data")
    artifacts_dir: Path = Path("artifacts")
    results_dir: Path = Path("results")
    mlflow_uri: str = "sqlite:///mlflow.db"  # file store is deprecated in MLflow 3
    mlflow_enabled: bool = True

    @property
    def use_fake_llm(self) -> bool:
        """Mock mode when explicitly offline or when no key is configured."""
        return self.offline or not self.gemini_api_key


def get_settings() -> Settings:
    return Settings()
