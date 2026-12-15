"""Command line interface: rag-eval prepare | index | run | compare | report | ..."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import typer

from rag_eval.config import ExperimentConfig, Settings, get_settings, load_config

app = typer.Typer(
    help="RAG Eval Harness: evaluate an advanced RAG system with statistics.", no_args_is_help=True
)
log = logging.getLogger("rag_eval")


def _settings(offline: bool) -> Settings:
    s = get_settings()
    if offline:
        s.offline = True
    return s


@app.callback()
def _main(verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # Model / HTTP libraries are chatty at INFO; keep our own progress readable.
    for noisy in (
        "httpx",
        "httpx2",
        "huggingface_hub",
        "sentence_transformers",
        "google_genai",
        "urllib3",
        "faiss",
    ):
        logging.getLogger(noisy).setLevel(logging.WARNING)


@app.command()
def prepare(seed: int = 13, n_test: int = 150, n_val: int = 50) -> None:
    """Download the dataset and write the deterministic golden splits."""
    from rag_eval.data.golden import build_golden, llm_subset, save_split
    from rag_eval.data.loader import download, load_corpus, load_qa

    s = get_settings()
    raw = s.data_dir / "raw"
    download(raw)
    splits = build_golden(
        load_corpus(raw),
        load_qa(raw),
        s.data_dir / "unanswerable.yaml",
        n_test=n_test,
        n_val=n_val,
        seed=seed,
    )
    splits["llm_subset"] = llm_subset(splits["test"])
    for name, items in splits.items():
        save_split(items, s.data_dir / "golden" / f"{name}.jsonl")
        typer.echo(
            f"{name}: {len(items)} questions "
            f"({sum(not i.answerable for i in items)} unanswerable, "
            f"{sum(i.hard for i in items)} hard)"
        )


@app.command()
def index(config: list[Path] = typer.Option(..., "--config", "-c")) -> None:
    """Build/cache chunk embeddings, BM25 and the reranker for one or more configs."""
    from rag_eval.components import build_components

    for path in config:
        cfg = load_config(path)
        # Indexing never needs an LLM: switch off generation and query rewriting.
        cfg = cfg.model_copy(
            update={
                "generation": cfg.generation.model_copy(update={"enabled": False}),
                "retrieval": cfg.retrieval.model_copy(update={"query_transform": "none"}),
            }
        )
        build_components(cfg, get_settings())
        typer.echo(f"index ready for {cfg.name}")


def execute_run(
    cfg: ExperimentConfig,
    settings: Settings,
    split: str = "test",
    retrieval_only: bool = False,
    judge: bool = True,
) -> dict[str, Any]:
    """Shared by the CLI and the API: run, save, track, return the summary."""
    from rag_eval.components import build_components
    from rag_eval.data.golden import load_split
    from rag_eval.runner import run_experiment, tune_threshold
    from rag_eval.storage import save_run
    from rag_eval.tracking import log_to_mlflow

    gen_on = cfg.generation.enabled and not retrieval_only
    if not gen_on:
        cfg = cfg.model_copy(
            update={"generation": cfg.generation.model_copy(update={"enabled": False})}
        )
    comps = build_components(cfg, settings)
    golden = settings.data_dir / "golden"
    threshold = None
    if gen_on and cfg.generation.abstention.enabled:
        threshold = cfg.generation.abstention.threshold
        if threshold is None:
            # Tune on validation only; the test split never influences the threshold.
            val = load_split(golden / "validation.jsonl")
            scores = [comps.retriever.retrieve(it.question).top_score or 0.0 for it in val]
            threshold = tune_threshold(scores, [it.answerable for it in val])
            log.info("tuned abstention threshold on validation: %.3f", threshold)
    result = run_experiment(
        cfg,
        load_split(golden / f"{split}.jsonl"),
        comps,
        split=split,
        retrieval_only=retrieval_only,
        judge=judge,
        gate_threshold=threshold,
        mock_llm=settings.use_fake_llm,
    )
    out_dir = save_run(result, cfg, settings.results_dir)
    if settings.mlflow_enabled:
        log_to_mlflow(settings.mlflow_uri, cfg, result.summary, out_dir)
    return result.summary | {"run_id": result.run_id}


@app.command()
def run(
    config: list[Path] = typer.Option(..., "--config", "-c", help="One or more config YAMLs."),
    split: str = typer.Option("test", help="validation | test | llm_subset"),
    retrieval_only: bool = typer.Option(False, help="Skip generation and judging."),
    judge: bool = typer.Option(True, help="Run the LLM judge on generated answers."),
    offline: bool = typer.Option(False, help="Use the deterministic FakeLLM (no API key)."),
) -> None:
    """Evaluate one or more ladder configs."""
    from rag_eval.llm.base import QuotaExhaustedError
    from rag_eval.llm.usage import LEDGER, BudgetExceededError

    settings = _settings(offline)
    if settings.use_fake_llm:
        typer.echo("LLM: FakeLLM (mock) - generation/judge numbers are NOT results.")
    for path in config:
        cfg = load_config(path)
        try:
            summary = execute_run(cfg, settings, split, retrieval_only, judge)
        except (QuotaExhaustedError, BudgetExceededError) as exc:
            typer.echo(
                f"LLM quota/budget stop during {cfg.name}; cached calls are kept, "
                f"re-run later to resume. ({exc})",
                err=True,
            )
            raise typer.Exit(2) from exc
        for key, line in summary.get("llm_usage", {}).items():
            typer.echo(
                f"  usage {key}: {line['calls']} calls, {line['input_tokens']} in / "
                f"{line['output_tokens']} out tokens, est. ${line['cost_usd']:.4f}"
            )
        keys = [
            "recall@5",
            "mrr",
            "judge_correct",
            "hallucination_rate",
            "refusal_rate_unanswerable",
        ]
        typer.echo(
            f"{summary['run_id']}: "
            + ", ".join(f"{k}={summary[k]:.3f}" for k in keys if k in summary)
        )
    if LEDGER.lines:
        typer.echo(f"estimated spend this process: ${LEDGER.total_cost:.4f}")


@app.command()
def compare(split: str = "test", llm_split: str = "", n_resamples: int = 10000) -> None:
    """Test hypotheses H1-H5 with paired bootstrap CIs, permutation tests and Holm."""
    from rag_eval.reports.hypotheses import evaluate_hypotheses

    s = get_settings()
    rows = evaluate_hypotheses(s.results_dir, split, llm_split or None, n_resamples=n_resamples)
    (s.results_dir / f"hypotheses_{split}.json").write_text(json.dumps(rows, indent=2) + "\n")
    for r in rows:
        if r["status"] == "tested":
            typer.echo(
                f"{r['hid']}: effect={r['effect']:+.3f} "
                f"CI=[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] p={r['p_value']:.4f}"
                f" p_holm={r.get('p_holm', float('nan')):.4f} n={r['n']}"
            )
        else:
            typer.echo(f"{r['hid']}: {r['status']}")


@app.command("make-labels")
def make_labels(
    run_id: str,
    n: int = 50,
    out: Path = Path("data/labels/human_labels_template.csv"),
    seed: int = 0,
) -> None:
    """Write the human-labelling CSV from a (real) generation run."""
    from rag_eval.labels import make_label_sheet
    from rag_eval.storage import load_run

    if run_id.endswith("__mock"):
        typer.echo("Refusing to build a label sheet from a mock run.", err=True)
        raise typer.Exit(1)
    df, _ = load_run(get_settings().results_dir, run_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    make_label_sheet(df, n=n, seed=seed).to_csv(out, index=False)
    typer.echo(f"wrote {out}")


@app.command("validate-judge")
def validate_judge(
    run_id: str,
    labels: Path = Path("data/labels/human_labels_template.csv"),
    pairwise_with: str | None = typer.Option(None, help="Second run id for position bias."),
    n: int = 30,
    offline: bool = False,
) -> None:
    """Judge validation: human kappa (H6), length bias, rerun consistency, position bias."""
    from rag_eval.components import build_judge_from_settings
    from rag_eval.judge.validation import (
        human_agreement,
        length_bias,
        position_bias,
        proxy_calibration,
        rerun_consistency,
    )
    from rag_eval.labels import read_labels
    from rag_eval.llm.base import QuotaExhaustedError
    from rag_eval.storage import load_run, run_dir

    settings = _settings(offline)
    df, summary = load_run(settings.results_dir, run_id)
    cfg = load_config(run_dir(settings.results_dir, run_id) / "config.yaml")
    judge = build_judge_from_settings(settings, cfg)
    out: dict[str, Any] = {
        "run_id": run_id,
        "mock": summary["mock"],
        "judge_backend": judge.model_id,
        "length_bias": length_bias(df),
        "calibration_proxy": proxy_calibration(df),
    }
    out["H6_human_kappa"] = (
        human_agreement(read_labels(labels), df)
        if labels.exists()
        else {"status": f"labels file {labels} not found"}
    )
    # LLM-calling checks last, each isolated: a quota stop keeps everything computed so far
    # (and cached calls make the re-run cheap).
    checks: dict[str, Callable[[], dict[str, float]]] = {
        "rerun_consistency": lambda: rerun_consistency(judge, df, n=n)
    }
    if pairwise_with:
        df_b, _ = load_run(settings.results_dir, pairwise_with)
        checks["position_bias"] = lambda: position_bias(judge, df, df_b, n=n)
    for name, check in checks.items():
        try:
            out[name] = check()
        except QuotaExhaustedError:
            out[name] = {"status": "daily LLM quota exhausted; re-run later (cached calls kept)"}
    path = settings.results_dir / "judge_validation.json"
    path.write_text(json.dumps(out, indent=2, default=str))
    typer.echo(json.dumps(out, indent=2, default=str))


@app.command()
def report(split: str = "test", llm_split: str = "", out: Path = Path("results/REPORT.md")) -> None:
    """Write the Markdown report (tables, hypotheses, failure + misleading-metric analysis)."""
    from rag_eval.reports.hypotheses import evaluate_hypotheses
    from rag_eval.reports.markdown import render_report

    s = get_settings()
    jv_path = s.results_dir / "judge_validation.json"
    jv = json.loads(jv_path.read_text()) if jv_path.exists() else None
    rows = evaluate_hypotheses(s.results_dir, split, llm_split or None)
    splits = [split] + ([llm_split] if llm_split and llm_split != split else [])
    out.write_text(render_report(s.results_dir, splits, rows, jv))
    typer.echo(f"wrote {out}")


if __name__ == "__main__":
    app()
