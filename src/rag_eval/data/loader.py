"""Load rag-datasets/rag-mini-wikipedia (CC BY 3.0) and cache it locally as Parquet."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DATASET = "rag-datasets/rag-mini-wikipedia"


def download(raw_dir: Path) -> tuple[Path, Path]:
    """Fetch both configs from the Hugging Face Hub once; later runs read the Parquet cache."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    corpus_path, qa_path = raw_dir / "passages.parquet", raw_dir / "qa.parquet"
    if not corpus_path.exists() or not qa_path.exists():
        from datasets import load_dataset  # lazy: heavy import, only needed once

        load_dataset(DATASET, "text-corpus")["passages"].to_pandas().to_parquet(corpus_path)
        load_dataset(DATASET, "question-answer")["test"].to_pandas().to_parquet(qa_path)
    return corpus_path, qa_path


def load_corpus(raw_dir: Path) -> dict[int, str]:
    """Return {passage_id: text}, dropping empty passages."""
    df = pd.read_parquet(raw_dir / "passages.parquet")
    return {int(i): str(t) for i, t in zip(df["id"], df["passage"], strict=True) if str(t).strip()}


def load_qa(raw_dir: Path) -> pd.DataFrame:
    return pd.read_parquet(raw_dir / "qa.parquet")
