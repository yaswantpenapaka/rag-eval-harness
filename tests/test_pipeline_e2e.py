"""End-to-end smoke test with FakeLLM + fake encoders: every ladder feature, no network."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_eval.chunking import chunk_corpus
from rag_eval.components import Components
from rag_eval.config import ExperimentConfig, load_config
from rag_eval.data.golden import GoldenItem
from rag_eval.llm import FakeLLM
from rag_eval.reports.analysis import failure_analysis
from rag_eval.reports.hypotheses import evaluate_hypotheses
from rag_eval.retrieval.bm25 import BM25Index
from rag_eval.retrieval.dense import DenseIndex
from rag_eval.retrieval.encoders import HashEmbedder, OverlapReranker
from rag_eval.retrieval.pipeline import Retriever
from rag_eval.runner import run_experiment, tune_threshold
from rag_eval.storage import find_run, load_run, save_run

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted((ROOT / "configs").glob("*.yaml"))


def _components(cfg: ExperimentConfig, corpus: dict[int, str]) -> Components:
    chunks = chunk_corpus(corpus, cfg.chunking)
    emb = HashEmbedder()
    retriever = Retriever(
        cfg.retrieval,
        chunks,
        corpus,
        dense=DenseIndex(chunks, emb),
        bm25=BM25Index(chunks),
        reranker=OverlapReranker(),
        llm=FakeLLM(),
        parent_context=cfg.chunking.strategy == "parent_child",
    )
    return Components(retriever, FakeLLM(), emb)


def test_tune_threshold_separates_classes() -> None:
    t = tune_threshold([0.9, 0.8, 0.7, 0.2, 0.1], [True, True, True, False, False])
    assert 0.2 < t <= 0.7


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_every_ladder_config_runs_end_to_end(
    path: Path, corpus: dict[int, str], golden: list[GoldenItem], tmp_path: Path
) -> None:
    cfg = load_config(path)
    res = run_experiment(
        cfg, golden, _components(cfg, corpus), split="test", gate_threshold=0.3, mock_llm=True
    )
    df, s = res.per_question, res.summary
    assert len(df) == len(golden) and res.run_id.endswith("__mock")
    assert 0.0 <= s["recall@5"] <= 1.0 and 0.0 <= s["mrr"] <= 1.0
    assert {"answer", "judge_correct", "rouge_l", "hallucinated"} <= set(df.columns)
    assert not failure_analysis(df).empty
    save_run(res, cfg, tmp_path)
    loaded, summary = load_run(tmp_path, res.run_id)
    assert len(loaded) == len(df) and summary["mock"] is True


def test_hypotheses_skip_llm_ones_on_mock_runs(
    corpus: dict[int, str], golden: list[GoldenItem], tmp_path: Path
) -> None:
    for name in ("l0_dense", "l2_hybrid", "l4_parent_child", "l6a_grounded"):
        cfg = load_config(ROOT / "configs" / f"{name}.yaml")
        retrieval_only = name in ("l0_dense", "l2_hybrid")
        res = run_experiment(
            cfg,
            golden,
            _components(cfg, corpus),
            split="test",
            retrieval_only=retrieval_only,
            mock_llm=True,
        )
        save_run(res, cfg, tmp_path)
    assert find_run(tmp_path, "l0_dense", "test") == "l0_dense__test__none"
    rows = {r["hid"]: r for r in evaluate_hypotheses(tmp_path, llm_split=None, n_resamples=500)}
    assert rows["H1"]["status"] == "tested" and "p_holm" in rows["H1"]
    assert rows["H1"]["ci_low"] <= rows["H1"]["effect"] <= rows["H1"]["ci_high"]
    assert rows["H3"]["status"] == "needs real LLM run"
    assert rows["H2"]["status"] == "missing run(s)"
