"""Rubric + claim-support LLM judge, and a pairwise judge for position-bias checks."""

from __future__ import annotations

import json
import re
from typing import Protocol

from pydantic import BaseModel, Field, ValidationError

from rag_eval.generation import prompts
from rag_eval.llm.base import LLMClient, LLMRequest

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$")


class Claim(BaseModel):
    claim: str
    supported: bool


class JudgeVerdict(BaseModel):
    claims: list[Claim] = Field(default_factory=list)
    correctness: int = Field(ge=1, le=5)
    faithfulness: int = Field(ge=1, le=5)
    rationale: str = ""
    # Decision-model judges (Jev) also return option probabilities.
    p_correct: float | None = None
    p_supported: float | None = None
    confidence: float | None = None

    @property
    def is_correct(self) -> bool:
        if self.p_correct is not None:
            return self.p_correct >= 0.5
        return self.correctness >= 4

    @property
    def claim_support(self) -> float | None:
        """Fraction of atomic claims supported by the context."""
        if not self.claims:
            return None
        return sum(c.supported for c in self.claims) / len(self.claims)

    @property
    def hallucinated(self) -> bool:
        """At least one claim the context does not support (or the decision judge's
        faithfulness verdict is "unsupported" when there is no claim list)."""
        if self.claims:
            return any(not c.supported for c in self.claims)
        if self.p_supported is not None:
            return self.p_supported < 0.5
        return False


class PairwiseVerdict(BaseModel):
    winner: str
    rationale: str = ""


def _load(text: str) -> object:
    return json.loads(_FENCE_RE.sub("", text.strip()))


class Judge(Protocol):
    """What the runner and the validation checks need from any judge."""

    @property
    def model_id(self) -> str: ...

    def score(
        self,
        question: str,
        reference: str,
        answer: str,
        contexts: list[prompts.Context],
        salt: str = "",
    ) -> JudgeVerdict | None: ...

    def pairwise(
        self, question: str, reference: str, answer_a: str, answer_b: str
    ) -> str | None: ...


class LLMJudge:
    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    @property
    def model_id(self) -> str:
        return self.llm.model_id

    def score(
        self,
        question: str,
        reference: str,
        answer: str,
        contexts: list[prompts.Context],
        salt: str = "",
    ) -> JudgeVerdict | None:
        """Judge one answer; None when the judge output cannot be parsed (counted, not hidden)."""
        prompt = prompts.JUDGE_TEMPLATE.format(
            contexts=prompts.render_contexts(contexts),
            question=question,
            reference=reference or "(none: the question is not answerable from the corpus)",
            answer=answer,
        )
        raw = self.llm.generate(
            LLMRequest("judge", prompt, prompts.JUDGE_SYSTEM, json_output=True, salt=salt)
        )
        try:
            return JudgeVerdict.model_validate(_load(raw))
        except (json.JSONDecodeError, ValidationError, TypeError):
            return None

    def pairwise(self, question: str, reference: str, answer_a: str, answer_b: str) -> str | None:
        """Return "A" or "B" (or None if unparseable)."""
        prompt = prompts.PAIRWISE_TEMPLATE.format(
            question=question, reference=reference, answer_a=answer_a, answer_b=answer_b
        )
        raw = self.llm.generate(LLMRequest("pairwise", prompt, prompts.JUDGE_SYSTEM, True))
        try:
            w = PairwiseVerdict.model_validate(_load(raw)).winner.strip().upper()
        except (json.JSONDecodeError, ValidationError, TypeError):
            return None
        return w if w in ("A", "B") else None
