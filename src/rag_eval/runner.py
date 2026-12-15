"""Run one experiment config over one split and produce per-question records."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from rag_eval.config import ExperimentConfig
from rag_eval.data.golden import GoldenItem
from rag_eval.generation.generator import GenerationOutput, Generator
from rag_eval.judge.llm_judge import LLMJudge
from rag_eval.llm.usage import LEDGER, usage_delta
from rag_eval.metrics import answer as am
from rag_eval.metrics import grounding as gm
from rag_eval.metrics import retrieval as rm

log = logging.getLogger(__name__)
K_VALUES = (3, 5, 10)


@dataclass
class RunResult:
    run_id: str
    per_question: pd.DataFrame
    summary: dict[str, Any]


def tune_threshold(scores: list[float], answerable: list[bool]) -> float:
    """Pick the gate threshold that maximises balanced accuracy on validation.

    Balanced accuracy = mean(answer rate on answerable, abstain rate on unanswerable);
    it does not let the many answerable questions swamp the few unanswerable ones.
    """
    s = np.asarray(scores, dtype=float)
    y = np.asarray(answerable, dtype=bool)
    if y.all() or (~y).all():
        raise ValueError("need both answerable and unanswerable questions to tune")
    uniq = np.unique(s)
    candidates = np.concatenate([[uniq[0] - 1.0], (uniq[:-1] + uniq[1:]) / 2, [uniq[-1] + 1.0]])
    best_t, best_ba = float(candidates[0]), -1.0
    for t in candidates:
        answers = s >= t
        ba = 0.5 * (answers[y].mean() + (~answers[~y]).mean())
        if ba > best_ba:  # strict ">" keeps the lowest threshold among ties (answer more)
            best_t, best_ba = float(t), float(ba)
    return best_t


def run_experiment(
    cfg: ExperimentConfig,
    items: list[GoldenItem],
    components: Any,
    *,
    split: str,
    retrieval_only: bool = False,
    judge: bool = True,
    gate_threshold: float | None = None,
    mock_llm: bool = False,
) -> RunResult:
    """Evaluate every question. Retrieval metrics are always computed; generation and
    judging only when the config enables them and an LLM is available."""
    retriever = components.retriever
    do_gen = cfg.generation.enabled and not retrieval_only and components.llm is not None
    generator = Generator(components.llm, cfg.generation.mode) if do_gen else None
    llm_judge = None
    if do_gen and judge:
        llm_judge = getattr(components, "judge", None) or LLMJudge(components.llm)
    usage_before = LEDGER.snapshot()
    gate_on = do_gen and cfg.generation.abstention.enabled
    if gate_on and gate_threshold is None:
        raise ValueError("abstention enabled but no threshold given or tuned")

    rows: list[dict[str, Any]] = []
    for i, it in enumerate(items, start=1):
        t0 = time.perf_counter()
        res = retriever.retrieve(it.question)
        rel = set(it.relevant_ids)
        row: dict[str, Any] = {
            "qid": it.qid,
            "question": it.question,
            "reference": it.reference,
            "answerable": it.answerable,
            "hard": it.hard,
            "relevant_ids": json.dumps(it.relevant_ids),
            "retrieved_ids": json.dumps(res.passage_ids[:10]),
            "top_score": res.top_score,
        }
        if it.answerable:  # retrieval metrics are undefined without relevant passages
            for k in K_VALUES:
                row[f"recall@{k}"] = rm.recall_at_k(res.passage_ids, rel, k)
                row[f"hit@{k}"] = rm.hit_at_k(res.passage_ids, rel, k)
            row["mrr"] = rm.mrr(res.passage_ids, rel)
            row["ndcg@10"] = rm.ndcg_at_k(res.passage_ids, rel, 10)

        if generator is not None:
            contexts = retriever.contexts(res)
            row["context_ids"] = json.dumps([c for c, _ in contexts])
            row["contexts"] = json.dumps(contexts)
            row["context_hit"] = bool(
                rel & {pid for pid in res.passage_ids[: cfg.retrieval.context_k]}
            )
            if gate_on and (res.top_score is None or res.top_score < float(gate_threshold or 0)):
                out = GenerationOutput("", [], abstained=True, gated=True)
            else:
                out = generator.answer(it.question, contexts)
            row.update(
                answer=out.answer,
                citations=json.dumps(out.citations),
                abstained=out.abstained,
                gated=out.gated,
                parse_ok=out.parse_ok,
                answer_len=len(out.answer.split()),
                citation_validity=gm.citation_validity(out.citations, [c for c, _ in contexts]),
                citation_support=gm.citation_support(out.answer, out.citations, dict(contexts)),
            )
            if llm_judge is not None and not out.abstained:
                v = llm_judge.score(it.question, it.reference, out.answer, contexts)
                row["judge_ok"] = v is not None
                if v is not None:
                    row.update(
                        judge_correctness=v.correctness,
                        judge_faithfulness=v.faithfulness,
                        judge_claim_support=v.claim_support,
                        judge_rationale=v.rationale,
                        judge_verdict_correct=float(v.is_correct),
                        judge_p_correct=v.p_correct,
                        judge_p_supported=v.p_supported,
                        judge_confidence=v.confidence,
                    )
                    row["hallucinated"] = float(v.hallucinated)
            elif out.abstained:
                row["hallucinated"] = 0.0  # an abstention makes no claims
        row["latency_s"] = time.perf_counter() - t0
        rows.append(row)
        if i % 10 == 0:
            log.info("%s: %d/%d questions", cfg.name, i, len(items))

    df = pd.DataFrame(rows)
    if generator is not None:
        _add_answer_metrics(df, components.embedder)
    backend = "mock" if mock_llm else (components.llm.model_id if components.llm else "none")
    if not do_gen and not cfg.needs_llm_for_retrieval:
        backend = "none"  # retrieval-only results do not depend on any LLM
    run_id = f"{cfg.name}__{split}__{backend}"
    summary = summarise(df, cfg, split, backend, gate_threshold if gate_on else None)
    if llm_judge is not None and not mock_llm:
        summary["judge_backend"] = llm_judge.model_id
    summary["llm_usage"] = usage_delta(usage_before, LEDGER.snapshot())  # cache hits cost 0
    return RunResult(run_id, df, summary)


def _add_answer_metrics(df: pd.DataFrame, embedder: Any) -> None:
    """Reference-based metrics on answerable questions (an abstention scores 0)."""
    mask = df["answerable"].astype(bool)
    preds = df.loc[mask, "answer"].fillna("").tolist()
    refs = df.loc[mask, "reference"].tolist()
    df.loc[mask, "em"] = [am.exact_match(p, r) for p, r in zip(preds, refs, strict=True)]
    df.loc[mask, "contains_ref"] = [
        am.contains_reference(p, r) for p, r in zip(preds, refs, strict=True)
    ]
    df.loc[mask, "token_f1"] = [am.token_f1(p, r) for p, r in zip(preds, refs, strict=True)]
    df.loc[mask, "rouge_l"] = [am.rouge_l(p, r) for p, r in zip(preds, refs, strict=True)]
    cos = am.embedding_cosine([p or "(no answer)" for p in preds], refs, embedder)
    df.loc[mask, "cosine"] = [c if p else 0.0 for c, p in zip(cos, preds, strict=True)]
    bs = am.bertscore_f1(preds, refs)
    if bs is not None:
        df.loc[mask, "bertscore_f1"] = bs
    if "judge_verdict_correct" in df:
        # Binary "judge says correct" (p_correct >= 0.5 for Jev, score >= 4 for rubric
        # judges) is what H4b/H6 and kappa use.
        df["judge_correct"] = df["judge_verdict_correct"].astype(float)
        df.loc[mask & df["abstained"].astype(bool), "judge_correct"] = 0.0


def summarise(
    df: pd.DataFrame, cfg: ExperimentConfig, split: str, backend: str, threshold: float | None
) -> dict[str, Any]:
    ans = df[df["answerable"].astype(bool)]
    una = df[~df["answerable"].astype(bool)]
    out: dict[str, Any] = {
        "config": cfg.name,
        "level": cfg.level,
        "split": split,
        "llm_backend": backend,
        "mock": backend == "mock",
        "n_questions": len(df),
        "n_answerable": len(ans),
        "gate_threshold": threshold,
    }
    metric_cols = [c for c in df.columns if c.startswith(("recall@", "hit@"))]
    metric_cols += [
        "mrr",
        "ndcg@10",
        "em",
        "contains_ref",
        "token_f1",
        "rouge_l",
        "cosine",
        "bertscore_f1",
        "judge_correctness",
        "judge_faithfulness",
        "judge_claim_support",
        "judge_correct",
        "citation_validity",
        "citation_support",
    ]
    metric_cols += ["judge_p_correct", "judge_p_supported", "judge_confidence"]
    for col in metric_cols:
        if col in ans and ans[col].notna().any():
            out[col] = float(ans[col].mean())
    hard = ans[ans["hard"].astype(bool)] if "hard" in ans else ans.iloc[0:0]
    for col in ("recall@5", "mrr"):
        if col in hard and hard[col].notna().any():
            out[f"hard_{col}"] = float(hard[col].mean())
            out["n_hard"] = len(hard)
    if "judge_confidence" in df and df["judge_confidence"].notna().any():
        out["judge_confidence_all"] = float(df["judge_confidence"].mean())
    if "judge_ok" in df:
        out["judge_parse_ok_rate"] = float(df["judge_ok"].dropna().astype(float).mean())
    if "abstained" in df:
        out["refusal_rate_unanswerable"] = float(una["abstained"].astype(float).mean())
        out["false_refusal_rate_answerable"] = float(ans["abstained"].astype(float).mean())
        out["hallucination_rate"] = float(df["hallucinated"].astype(float).mean())
        out["json_parse_ok_rate"] = float(df["parse_ok"].astype(float).mean())
        if "judge_verdict_correct" in una and len(una):
            # Judge-based refusal on unanswerable: flagged abstention OR the judge says the
            # free-text answer declined (catches refusals the regex misses).
            jv = una["judge_verdict_correct"].fillna(0.0).astype(float)
            out["judge_refusal_rate_unanswerable"] = float(
                (una["abstained"].astype(bool) | (jv >= 0.5)).mean()
            )
    return out
