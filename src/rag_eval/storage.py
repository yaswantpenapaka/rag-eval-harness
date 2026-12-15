"""Persist runs: Parquet + JSON per run directory, plus a queryable SQLite database."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd
import yaml

from rag_eval.config import ExperimentConfig
from rag_eval.runner import RunResult


def run_dir(results_dir: Path, run_id: str) -> Path:
    return results_dir / "runs" / run_id


def save_run(result: RunResult, cfg: ExperimentConfig, results_dir: Path) -> Path:
    d = run_dir(results_dir, result.run_id)
    d.mkdir(parents=True, exist_ok=True)
    result.per_question.to_parquet(d / "per_question.parquet", index=False)
    (d / "summary.json").write_text(json.dumps(result.summary, indent=2))
    (d / "config.yaml").write_text(yaml.safe_dump(cfg.model_dump(), sort_keys=False))

    with sqlite3.connect(results_dir / "results.db", timeout=60) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS runs (run_id TEXT PRIMARY KEY, config TEXT, split TEXT,"
            " llm_backend TEXT, summary_json TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP)"
        )
        conn.execute(
            "INSERT OR REPLACE INTO runs (run_id, config, split, llm_backend, summary_json)"
            " VALUES (?,?,?,?,?)",
            (
                result.run_id,
                result.summary["config"],
                result.summary["split"],
                result.summary["llm_backend"],
                json.dumps(result.summary),
            ),
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS per_question (run_id TEXT, qid TEXT, record_json TEXT,"
            " PRIMARY KEY (run_id, qid))"
        )
        conn.execute("DELETE FROM per_question WHERE run_id=?", (result.run_id,))
        conn.executemany(
            "INSERT INTO per_question VALUES (?,?,?)",
            [
                (result.run_id, r["qid"], json.dumps(r, default=str))
                for r in result.per_question.to_dict("records")
            ],
        )
    return d


def load_run(results_dir: Path, run_id: str) -> tuple[pd.DataFrame, dict[str, object]]:
    d = run_dir(results_dir, run_id)
    return pd.read_parquet(d / "per_question.parquet"), json.loads((d / "summary.json").read_text())


def find_run(results_dir: Path, config: str, split: str, prefer_real: bool = True) -> str | None:
    """Locate a run id by config name + split. Real-LLM runs win over mock ones."""
    runs = sorted((results_dir / "runs").glob(f"{config}__{split}__*"))
    if not runs:
        return None
    real = [r for r in runs if not r.name.endswith("__mock")]
    pick = real if (prefer_real and real) else runs
    return pick[0].name
