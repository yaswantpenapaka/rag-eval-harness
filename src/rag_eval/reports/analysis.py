"""Diagnostic reports: misleading-metric cases and failure analysis."""

from __future__ import annotations

import pandas as pd


def misleading_metrics(df: pd.DataFrame, limit: int = 15) -> pd.DataFrame:
    """Cases where a cheap lexical metric and the LLM judge disagree sharply.

    * lexical_false_positive: ROUGE-L >= 0.5 but judge correctness <= 2
    * lexical_false_negative: token F1 < 0.2 but judge correctness >= 4
      (e.g. a correct paraphrase or a correct answer wrapped in a long sentence)
    """
    need = {"rouge_l", "token_f1", "judge_correctness"}
    if not need.issubset(df.columns):
        return pd.DataFrame()
    d = df[df["answerable"].astype(bool) & df["judge_correctness"].notna()].copy()
    fp = d[(d["rouge_l"] >= 0.5) & (d["judge_correctness"] <= 2)].assign(
        case="lexical_false_positive"
    )
    fn = d[(d["token_f1"] < 0.2) & (d["judge_correctness"] >= 4)].assign(
        case="lexical_false_negative"
    )
    cols = [
        "case",
        "qid",
        "question",
        "reference",
        "answer",
        "rouge_l",
        "token_f1",
        "judge_correctness",
    ]
    return pd.concat([fp, fn])[cols].head(limit * 2)


def classify_failure(row: pd.Series) -> str:
    """Bucket one question into an outcome category (first matching rule wins).

    Order matters: an answer that is wrong *and* unsupported by the context is a
    hallucination, regardless of whether retrieval worked.
    """
    abstained = bool(row.get("abstained", False))
    if not row["answerable"]:
        return "correct_abstention" if abstained else "answered_unanswerable"
    if abstained:
        return "wrong_abstention" if row.get("context_hit") else "abstained_retrieval_miss"
    correct = row.get("judge_correct")
    if pd.isna(correct):
        correct = row.get("contains_ref", 0.0)
    if correct and correct >= 1:
        return "correct"
    if row.get("hallucinated", 0.0) == 1.0:
        return "hallucination"
    if not row.get("context_hit"):
        return "retrieval_miss"
    return "generation_error"


def failure_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Counts and shares of each outcome category for one run."""
    if "answer" not in df:
        return pd.DataFrame()
    cats = df.apply(classify_failure, axis=1)
    out = cats.value_counts().rename_axis("category").reset_index(name="count")
    out["share"] = out["count"] / len(df)
    return out
