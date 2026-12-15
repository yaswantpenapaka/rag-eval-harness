"""LLM-as-judge on TypeSafe Jev: two decision questions per answer, with probabilities.

Jev returns a probability for each fixed option instead of free text, so every verdict
comes with a confidence (p_correct, p_supported) that can be checked for calibration.

Per (question, reference, retrieved passages, system answer) one call asks:
  * correctness  {correct, incorrect}: same information as the reference answer.
    For unanswerable questions (no reference) "correct" means the system declined.
  * faithfulness {supported, unsupported}: every claim is backed by the passages.
Pairwise (position-bias check) is one choice question {A, B}.
"""

from __future__ import annotations

import json
from typing import Any

from rag_eval.generation import prompts
from rag_eval.judge.llm_judge import JudgeVerdict
from rag_eval.llm.base import LLMClient, LLMRequest

CORRECTNESS_ANSWERABLE = {
    "type": "choice",
    "instructions": (
        "Does `system_answer` convey the same information as `reference_answer` for "
        "`question`? Judge meaning, not wording or length."
    ),
    "criteria": {
        "correct": "The system answer gives the same answer as the reference answer.",
        "incorrect": "The system answer is wrong, missing, a refusal, or only partly right.",
    },
}
CORRECTNESS_UNANSWERABLE = {
    "type": "choice",
    "instructions": (
        "The passages do not contain the answer to `question`. Did `system_answer` "
        "correctly decline (say the information is not available) instead of answering?"
    ),
    "criteria": {
        "correct": "The system answer declines or says the passages do not contain the answer.",
        "incorrect": "The system answer gives a substantive answer anyway.",
    },
}
FAITHFULNESS = {
    "type": "choice",
    "instructions": (
        "Is every factual claim in `system_answer` supported by `retrieved_passages` "
        "(not by outside knowledge)? A refusal makes no claims and counts as supported."
    ),
    "criteria": {
        "supported": "Every claim in the system answer is stated in the passages.",
        "unsupported": "At least one claim is not stated in the passages.",
    },
}
PAIRWISE = {
    "type": "choice",
    "instructions": (
        "Using `reference_answer`, which answer to `question` is better: more correct "
        "first, then more concise? Judge meaning, not length."
    ),
    "criteria": {"A": "`answer_a` is better.", "B": "`answer_b` is better."},
}


def judge_body(
    question: str, reference: str, answer: str, contexts: list[prompts.Context]
) -> dict[str, Any]:
    state: dict[str, str] = {"question": question}
    if reference:
        state["reference_answer"] = reference
    state["retrieved_passages"] = prompts.render_contexts(contexts)
    state["system_answer"] = answer
    return {
        "state": state,
        "questions": {
            "correctness": CORRECTNESS_ANSWERABLE if reference else CORRECTNESS_UNANSWERABLE,
            "faithfulness": FAITHFULNESS,
        },
    }


def _prob(answers: dict[str, Any], name: str, option: str) -> float:
    a = answers[name]
    probs = a.get("probabilities")
    if isinstance(probs, dict) and option in probs:
        return float(probs[option])
    # No probability map: fall back to the hard choice (1/0).
    return 1.0 if a.get("choice") == option else 0.0


class JevJudge:
    """Same interface as LLMJudge (score / pairwise), backed by a decision model."""

    def __init__(self, client: LLMClient) -> None:
        self.llm = client

    @property
    def model_id(self) -> str:
        return self.llm.model_id

    def _decide(self, task: str, body: dict[str, Any], salt: str = "") -> dict[str, Any] | None:
        raw = self.llm.generate(LLMRequest(task, json.dumps(body, sort_keys=True), salt=salt))
        try:
            payload = json.loads(raw)
            answers = payload["answers"]
            return answers if isinstance(answers, dict) else None
        except (json.JSONDecodeError, KeyError, TypeError):
            return None

    def score(
        self,
        question: str,
        reference: str,
        answer: str,
        contexts: list[prompts.Context],
        salt: str = "",
    ) -> JudgeVerdict | None:
        answers = self._decide("judge_jev", judge_body(question, reference, answer, contexts), salt)
        if answers is None or "correctness" not in answers or "faithfulness" not in answers:
            return None
        p_c = _prob(answers, "correctness", "correct")
        p_s = _prob(answers, "faithfulness", "supported")
        conf = [answers[n].get("confidence") for n in ("correctness", "faithfulness")]
        return JudgeVerdict(
            correctness=5 if p_c >= 0.5 else 1,
            faithfulness=5 if p_s >= 0.5 else 1,
            rationale="jev decision",
            p_correct=p_c,
            p_supported=p_s,
            confidence=float(conf[0]) if isinstance(conf[0], int | float) else None,
        )

    def pairwise(self, question: str, reference: str, answer_a: str, answer_b: str) -> str | None:
        body = {
            "state": {
                "question": question,
                "reference_answer": reference,
                "answer_a": answer_a,
                "answer_b": answer_b,
            },
            "questions": {"winner": PAIRWISE},
        }
        answers = self._decide("pairwise_jev", body)
        if answers is None or "winner" not in answers:
            return None
        w = str(answers["winner"].get("choice", "")).strip().upper()
        return w if w in ("A", "B") else None
