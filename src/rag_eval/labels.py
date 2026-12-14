"""Create the human-labelling sheet from a real run (for judge validation, H6)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

LABEL_COLUMNS = [
    "qid",
    "question",
    "reference",
    "system_answer",
    "context",
    "human_correct",
    "human_faithful",
    "notes",
]


def make_label_sheet(run_df: pd.DataFrame, n: int = 50, seed: int = 0) -> pd.DataFrame:
    """Sample answered questions; judge scores are deliberately NOT shown to avoid anchoring."""
    d = run_df[run_df["answer"].fillna("") != ""]
    d = d.sample(n=min(n, len(d)), random_state=seed).sort_values("qid")
    return pd.DataFrame(
        {
            "qid": d["qid"],
            "question": d["question"],
            "reference": d["reference"].replace("", "(unanswerable: should abstain)"),
            "system_answer": d["answer"],
            "context": [
                "\n".join(f"[{cid}] {text}" for cid, text in json.loads(c)) for c in d["contexts"]
            ],
            "human_correct": "",
            "human_faithful": "",
            "notes": "",
        }
    )[LABEL_COLUMNS]


def read_labels(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in ("human_correct", "human_faithful"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
        bad = df[col].dropna()[~df[col].dropna().isin([0, 1])]
        if not bad.empty:
            raise ValueError(f"{col} must be 0 or 1 (found {sorted(bad.unique())})")
    return df
