"""Pydantic schema for grounded answers and a forgiving-but-honest parser."""

from __future__ import annotations

import json
import re

from pydantic import BaseModel, Field, ValidationError, model_validator

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


class GroundedAnswer(BaseModel):
    """L6 output contract: {answer, citations[chunk ids], abstain}."""

    answer: str = ""
    citations: list[str] = Field(default_factory=list)
    abstain: bool = False

    @model_validator(mode="after")
    def _consistent(self) -> GroundedAnswer:
        # An abstention carries no answer; an answer without citations is not grounded,
        # but we keep it (and let the citation metric penalise it) rather than hide it.
        if self.abstain:
            self.answer, self.citations = "", []
        # Some models echo the bracket markup ("[p12]" for id p12); strip only that.
        self.citations = [
            c.strip().removeprefix("[").removesuffix("]").strip() for c in self.citations
        ]
        return self


# Strict JSON schema for providers with structured output (mirrors GroundedAnswer).
GROUNDED_JSON_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "string"}},
        "abstain": {"type": "boolean"},
    },
    "required": ["answer", "citations", "abstain"],
    "additionalProperties": False,
}


def parse_grounded(text: str) -> tuple[GroundedAnswer, bool]:
    """Return (parsed answer, parse_ok). Unparseable output is treated as an abstention
    and flagged, so format failures are counted instead of crashing the run."""
    cleaned = _FENCE_RE.sub("", text.strip())
    try:
        return GroundedAnswer.model_validate(json.loads(cleaned)), True
    except (json.JSONDecodeError, ValidationError, TypeError):
        return GroundedAnswer(abstain=True), False
