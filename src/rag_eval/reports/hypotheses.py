"""Pre-registered hypotheses H1-H5 and the paired statistics that test them.

Every hypothesis compares two configs on the SAME questions, so we analyse
per-question differences d_i = b_i - a_i:
  * effect size = mean(d), reported first,
  * paired bootstrap 95% CI on mean(d) (the headline),
  * paired sign-flip permutation p-value (two-sided, so we never "pick" a direction
    after seeing data),
  * Holm correction across all hypotheses that could be tested.
H6 (judge-human agreement) is a kappa, handled in rag_eval.judge.validation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from rag_eval.stats import holm_correction, paired_bootstrap_ci, paired_permutation_test
from rag_eval.storage import find_run, load_run


@dataclass(frozen=True)
class Hypothesis:
    hid: str
    claim: str
    config_a: str  # baseline
    config_b: str  # treatment
    metric: str
    subset: str  # "answerable" | "unanswerable" | "hard" | "all"
    better: str  # "higher" | "lower": which direction supports the claim
    needs_llm: bool


HYPOTHESES: tuple[Hypothesis, ...] = (
    Hypothesis(
        "H1",
        "Hybrid BM25+dense (RRF) beats dense on Recall@5",
        "l0_dense",
        "l2_hybrid",
        "recall@5",
        "answerable",
        "higher",
        False,
    ),
    Hypothesis(
        "H2",
        "Cross-encoder reranking improves MRR",
        "l2_hybrid",
        "l3_rerank",
        "mrr",
        "answerable",
        "higher",
        False,
    ),
    Hypothesis(
        "H3",
        "Strict grounded-citation prompt reduces hallucination rate",
        "l4_parent_child",
        "l6a_grounded",
        "hallucinated",
        "all",
        "lower",
        True,
    ),
    Hypothesis(
        "H4",
        "Abstention gate raises refusal on unanswerable questions",
        "l6a_grounded",
        "l6b_abstain",
        "abstained",
        "unanswerable",
        "higher",
        True,
    ),
    Hypothesis(
        "H4b",
        "...without a big drop in judged correctness on answerable (guardrail)",
        "l6a_grounded",
        "l6b_abstain",
        "judge_correct",
        "answerable",
        "higher",
        True,
    ),
    Hypothesis(
        "H5a",
        "HyDE improves Recall@5 on hard/vague questions",
        "l4_parent_child",
        "l5_hyde",
        "recall@5",
        "hard",
        "higher",
        True,
    ),
    Hypothesis(
        "H5b",
        "Multi-query rewriting improves Recall@5 on hard/vague questions",
        "l4_parent_child",
        "l5_multiquery",
        "recall@5",
        "hard",
        "higher",
        True,
    ),
)
# H4b is a guardrail (non-inferiority read from its CI), so it is excluded from Holm.
GUARDRAILS = {"H4b"}


def _subset(df: pd.DataFrame, subset: str) -> pd.DataFrame:
    if subset == "answerable":
        return df[df["answerable"].astype(bool)]
    if subset == "unanswerable":
        return df[~df["answerable"].astype(bool)]
    if subset == "hard":
        return df[df["hard"].astype(bool) & df["answerable"].astype(bool)]
    return df


def paired_values(
    df_a: pd.DataFrame, df_b: pd.DataFrame, h: Hypothesis
) -> tuple[pd.Series, pd.Series]:
    """Align the two runs on question id and drop questions missing the metric in either."""
    a = _subset(df_a, h.subset).set_index("qid")[h.metric].astype(float)
    b = _subset(df_b, h.subset).set_index("qid")[h.metric].astype(float)
    joined = pd.concat([a.rename("a"), b.rename("b")], axis=1, join="inner").dropna()
    return joined["a"], joined["b"]


def evaluate_hypotheses(
    results_dir: Path,
    split: str = "test",
    llm_split: str | None = None,
    n_resamples: int = 10000,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Run every hypothesis whose two runs exist. LLM-dependent hypotheses are
    skipped when only mock runs are available, so mock numbers never become results.

    LLM-dependent hypotheses are read from llm_split when given (the archived Gemini runs
    used the 80-question llm_subset); by default every hypothesis uses `split`.
    """
    rows: list[dict[str, Any]] = []
    for h in HYPOTHESES:
        h_split = llm_split if (h.needs_llm and llm_split) else split
        row: dict[str, Any] = {**asdict(h), "status": "pending", "split": h_split}
        ids = [find_run(results_dir, c, h_split) for c in (h.config_a, h.config_b)]
        if None in ids:
            row["status"] = "missing run(s)"
            rows.append(row)
            continue
        run_a, run_b = str(ids[0]), str(ids[1])
        if h.needs_llm and (run_a.endswith("__mock") or run_b.endswith("__mock")):
            row["status"] = "needs real LLM run"
            rows.append(row)
            continue
        df_a, _ = load_run(results_dir, run_a)
        df_b, _ = load_run(results_dir, run_b)
        if h.metric not in df_a or h.metric not in df_b:
            row["status"] = f"metric {h.metric} not in runs"
            rows.append(row)
            continue
        a, b = paired_values(df_a, df_b, h)
        if len(a) < 2:
            row["status"] = "too few paired questions"
            rows.append(row)
            continue
        boot = paired_bootstrap_ci(a.to_numpy(), b.to_numpy(), n_resamples=n_resamples, seed=seed)
        perm = paired_permutation_test(
            a.to_numpy(), b.to_numpy(), n_permutations=n_resamples, seed=seed
        )
        row.update(
            status="tested",
            run_a=run_a,
            run_b=run_b,
            n=boot.n,
            mean_a=float(a.mean()),
            mean_b=float(b.mean()),
            effect=boot.mean_diff,
            ci_low=boot.ci_low,
            ci_high=boot.ci_high,
            p_value=perm.p_value,
        )
        rows.append(row)

    tested = {
        r["hid"]: r["p_value"]
        for r in rows
        if r["status"] == "tested" and r["hid"] not in GUARDRAILS
    }
    if tested:
        holm = holm_correction(tested)
        for r in rows:
            if r["hid"] in holm:
                r["p_holm"] = holm[r["hid"]].adjusted_p
                sign_ok = (r["effect"] > 0) == (r["better"] == "higher")
                # "Supported" needs a significant result in the claimed direction.
                r["supported"] = bool(holm[r["hid"]].reject and sign_ok and r["effect"] != 0)
    return rows
