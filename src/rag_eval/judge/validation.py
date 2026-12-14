"""Is the judge trustworthy? Agreement with humans, length bias, position bias, stability."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from rag_eval.judge.llm_judge import LLMJudge
from rag_eval.stats import cohens_kappa, kappa_bootstrap_ci


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rho = Pearson correlation of average ranks (handles ties)."""
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def length_bias(df: pd.DataFrame) -> dict[str, float]:
    """Correlation between judge score and answer length.

    Reported overall and *within* lexically-correct answers: if longer correct
    answers still get higher scores, the judge rewards verbosity, not correctness.
    """
    d = df[df["judge_correctness"].notna() & df["answerable"].astype(bool)]
    out = {
        "n": float(len(d)),
        "rho_all": spearman(d["answer_len"].to_numpy(), d["judge_correctness"].to_numpy()),
    }
    if "contains_ref" in d:
        c = d[d["contains_ref"] == 1.0]
        out["n_correct"] = float(len(c))
        out["rho_within_correct"] = spearman(
            c["answer_len"].to_numpy(), c["judge_correctness"].to_numpy()
        )
    return out


def rerun_consistency(
    judge: LLMJudge, df: pd.DataFrame, n: int = 30, seed: int = 0
) -> dict[str, float]:
    """Re-judge a sample with a cache-busting salt and compare with the original scores."""
    d = df[df["judge_correctness"].notna()].sample(
        n=min(n, int(df["judge_correctness"].notna().sum())), random_state=seed
    )
    first, second = [], []
    for row in d.to_dict("records"):
        v = judge.score(
            str(row["question"]),
            str(row["reference"]),
            str(row["answer"]),
            json.loads(str(row["contexts"])),
            salt="rerun-1",  # new cache key -> a genuinely fresh judge call
        )
        if v is not None:
            first.append(int(float(row["judge_correctness"])))
            second.append(v.correctness)
    a, b = np.array(first), np.array(second)
    return {
        "n": float(len(a)),
        "exact_agreement": float((a == b).mean()) if len(a) else np.nan,
        "kappa": cohens_kappa(a, b) if len(a) > 1 else np.nan,
    }


def position_bias(
    judge: LLMJudge, df_a: pd.DataFrame, df_b: pd.DataFrame, n: int = 30, seed: int = 0
) -> dict[str, float]:
    """Pairwise judge in both orders. A position-unbiased judge picks the same *answer*
    regardless of order; we report that consistency and how often slot "A" wins."""
    m = df_a.merge(df_b, on="qid", suffixes=("_a", "_b"))
    m = m[
        m["answerable_a"].astype(bool)
        & (m["answer_a"] != m["answer_b"])
        & (m["answer_a"] != "")
        & (m["answer_b"] != "")
    ]
    m = m.sample(n=min(n, len(m)), random_state=seed)
    consistent, first_slot_wins, total = 0, 0, 0
    for r in m.to_dict("records"):
        q, ref, ans_a, ans_b = (
            str(r[k]) for k in ("question_a", "reference_a", "answer_a", "answer_b")
        )
        w1 = judge.pairwise(q, ref, ans_a, ans_b)
        w2 = judge.pairwise(q, ref, ans_b, ans_a)
        if w1 is None or w2 is None:
            continue
        total += 1
        consistent += (w1 == "A") == (w2 == "B")  # same underlying answer preferred
        first_slot_wins += (w1 == "A") + (w2 == "A")
    return {
        "n_pairs": float(total),
        "order_consistency": consistent / total if total else np.nan,
        "first_position_win_rate": first_slot_wins / (2 * total) if total else np.nan,
    }


def human_agreement(labels: pd.DataFrame, run_df: pd.DataFrame, seed: int = 0) -> dict[str, Any]:
    """H6: Cohen's kappa between judge (correctness >= 4) and human 0/1 labels, with CI."""
    lab = labels.dropna(subset=["human_correct"])
    if lab.empty:
        return {"status": "no human labels filled in yet"}
    m = lab.merge(run_df[["qid", "judge_correct"]], on="qid").dropna(subset=["judge_correct"])
    if len(m) < 10:
        return {"status": f"only {len(m)} labelled rows overlap the judged run"}
    h = m["human_correct"].astype(int).to_numpy()
    j = m["judge_correct"].astype(int).to_numpy()
    res = kappa_bootstrap_ci(h, j, n_resamples=10000, ci=0.95, seed=seed)
    return {
        "status": "tested",
        "n": res.n,
        "kappa": res.kappa,
        "ci_low": res.ci_low,
        "ci_high": res.ci_high,
        "raw_agreement": float((h == j).mean()),
        "supported": bool(res.ci_low >= 0.6),
        "point_estimate_meets_0.6": res.kappa >= 0.6,
    }
