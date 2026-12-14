"""Optional MLflow logging (local file store). Failures never break a run."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from rag_eval.config import ExperimentConfig

log = logging.getLogger(__name__)


def log_to_mlflow(
    uri: str, cfg: ExperimentConfig, summary: dict[str, Any], artifact_dir: Path
) -> None:
    try:
        import mlflow  # lazy: slow import and optional at runtime

        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment("rag-eval-harness")
        with mlflow.start_run(run_name=f"{cfg.name}-{summary['split']}"):
            mlflow.log_params(
                {
                    "config": cfg.name,
                    "level": cfg.level,
                    "split": summary["split"],
                    "llm_backend": summary["llm_backend"],
                    "retrieval_mode": cfg.retrieval.mode,
                    "rerank": cfg.retrieval.rerank,
                    "chunking": cfg.chunking.strategy,
                    "query_transform": cfg.retrieval.query_transform,
                    "generation_mode": cfg.generation.mode,
                }
            )
            mlflow.log_metrics(
                {
                    k.replace("@", "_at_"): float(v)
                    for k, v in summary.items()
                    if isinstance(v, int | float) and not isinstance(v, bool)
                }
            )
            mlflow.log_artifacts(str(artifact_dir))
    except Exception as exc:  # tracking is best-effort by design
        log.warning("MLflow logging skipped: %s", exc)
