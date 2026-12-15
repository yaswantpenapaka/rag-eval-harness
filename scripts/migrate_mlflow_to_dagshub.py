"""Copy MLflow runs from the local SQLite store to the DagsHub MLflow server.

Usage:
    python scripts/migrate_mlflow_to_dagshub.py [--dry-run] [--skip-gemini]

Credentials are read from the environment (never hard-code them):
    MLFLOW_TRACKING_URI       default https://dagshub.com/yaswantpenapaka/rag-eval-harness.mlflow
    MLFLOW_TRACKING_USERNAME  DagsHub username
    MLFLOW_TRACKING_PASSWORD  DagsHub access token

Preserves experiment name, run names, params, metric history, tags, start/end time
and artifacts. Each copied run gets the tag ``source_run_id`` so re-running the
script skips runs that were already copied.

Runs whose ``llm_backend`` is Gemini (generation / judge / HyDE query generation)
are tagged ``status=archived_gemini`` because those results are being retired in
favour of OpenAI generation and Jev judging. ``--skip-gemini`` leaves them out.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

from mlflow.entities import Metric, Param, RunTag, ViewType
from mlflow.tracking import MlflowClient

DEFAULT_DST = "https://dagshub.com/yaswantpenapaka/rag-eval-harness.mlflow"
GEMINI_TAG = ("status", "archived_gemini")


def is_gemini_run(run) -> bool:
    return "gemini" in run.data.params.get("llm_backend", "").lower()


def copy_artifacts(
    src: MlflowClient, dst: MlflowClient, src_run: str, dst_run: str, path: str = ""
) -> int:
    n = 0
    for item in src.list_artifacts(src_run, path or None):
        if item.is_dir:
            n += copy_artifacts(src, dst, src_run, dst_run, item.path)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                local = src.download_artifacts(src_run, item.path, tmp)
                parent = str(Path(item.path).parent)
                dst.log_artifact(dst_run, local, None if parent == "." else parent)
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--source", default="sqlite:///mlflow.db", help="source tracking URI")
    ap.add_argument("--experiment", default="rag-eval-harness")
    ap.add_argument("--skip-gemini", action="store_true", help="do not copy Gemini runs at all")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    dst_uri = os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_DST)
    if not args.dry_run and not (
        os.environ.get("MLFLOW_TRACKING_USERNAME") and os.environ.get("MLFLOW_TRACKING_PASSWORD")
    ):
        raise SystemExit(
            "Set MLFLOW_TRACKING_USERNAME and MLFLOW_TRACKING_PASSWORD (DagsHub token)."
        )

    src = MlflowClient(args.source)
    dst = None if args.dry_run else MlflowClient(dst_uri)

    exp = src.get_experiment_by_name(args.experiment)
    if exp is None:
        raise SystemExit(f"experiment {args.experiment!r} not found in {args.source}")
    runs = src.search_runs(
        [exp.experiment_id], run_view_type=ViewType.ALL, order_by=["start_time ASC"]
    )

    dst_exp_id = None
    existing: set[str] = set()
    if dst is not None:
        dst_exp = dst.get_experiment_by_name(args.experiment)
        dst_exp_id = dst_exp.experiment_id if dst_exp else dst.create_experiment(args.experiment)
        for r in dst.search_runs([dst_exp_id], run_view_type=ViewType.ALL):
            if "source_run_id" in r.data.tags:
                existing.add(r.data.tags["source_run_id"])

    copied = skipped = 0
    for run in runs:
        gemini = is_gemini_run(run)
        backend = run.data.params.get("llm_backend")
        label = f"{run.info.run_id[:8]} {run.info.run_name} backend={backend}"
        if gemini and args.skip_gemini:
            print(f"skip (gemini): {label}")
            skipped += 1
            continue
        if run.info.run_id in existing:
            print(f"skip (already copied): {label}")
            skipped += 1
            continue
        if args.dry_run or dst is None:
            print(f"would copy: {label}{' [archived_gemini]' if gemini else ''}")
            copied += 1
            continue

        tags = dict(run.data.tags)
        tags["source_run_id"] = run.info.run_id
        if gemini:
            tags[GEMINI_TAG[0]] = GEMINI_TAG[1]
        new = dst.create_run(
            dst_exp_id,
            start_time=run.info.start_time,
            tags=tags,
            run_name=run.info.run_name,
        )
        rid = new.info.run_id
        dst.log_batch(
            rid,
            metrics=[],
            params=[Param(k, v) for k, v in run.data.params.items()],
            tags=[RunTag(k, v) for k, v in tags.items()],
        )
        for key in run.data.metrics:
            history = src.get_metric_history(run.info.run_id, key)
            dst.log_batch(
                rid,
                metrics=[Metric(m.key, m.value, m.timestamp, m.step) for m in history],
                params=[],
                tags=[],
            )
        n_art = copy_artifacts(src, dst, run.info.run_id, rid)
        dst.set_terminated(rid, status=run.info.status, end_time=run.info.end_time)
        print(
            f"copied: {label} -> {rid[:8]} ({n_art} artifacts)"
            + (" [archived_gemini]" if gemini else "")
        )
        copied += 1

    print(f"done: {copied} copied, {skipped} skipped, {len(runs)} source runs")


if __name__ == "__main__":
    main()
