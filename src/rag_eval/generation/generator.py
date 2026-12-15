"""Turn (question, contexts) into an answer with the configured prompt style."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from rag_eval.generation import prompts
from rag_eval.generation.schema import GROUNDED_JSON_SCHEMA, parse_grounded
from rag_eval.llm.base import LLMClient, LLMRequest

_REFUSAL_RE = re.compile(
    r"\b(i don'?t know|not (?:mentioned|provided|stated|specified|contain|included)|"
    r"no (?:information|mention)|cannot (?:be )?(?:answer|determine)|"
    r"does not (?:say|mention|contain|provide))",
    re.IGNORECASE,
)


@dataclass
class GenerationOutput:
    answer: str
    citations: list[str] = field(default_factory=list)
    abstained: bool = False
    parse_ok: bool = True
    gated: bool = False  # True when the retrieval-score gate refused before calling the LLM


def looks_like_refusal(answer: str) -> bool:
    """Plain prompts have no abstain flag, so detect free-text refusals."""
    return not answer.strip() or bool(_REFUSAL_RE.search(answer))


class Generator:
    def __init__(self, llm: LLMClient, mode: str = "plain") -> None:
        self.llm = llm
        self.mode = mode

    def answer(self, question: str, contexts: list[prompts.Context]) -> GenerationOutput:
        ctx = prompts.render_contexts(contexts)
        if self.mode == "grounded":
            raw = self.llm.generate(
                LLMRequest(
                    task="answer_json",
                    prompt=prompts.GROUNDED_TEMPLATE.format(contexts=ctx, question=question),
                    system=prompts.GROUNDED_SYSTEM,
                    json_output=True,
                    json_schema=json.dumps(GROUNDED_JSON_SCHEMA, sort_keys=True),
                )
            )
            parsed, ok = parse_grounded(raw)
            return GenerationOutput(parsed.answer, parsed.citations, parsed.abstain, ok)
        raw = self.llm.generate(
            LLMRequest(
                task="answer",
                prompt=prompts.PLAIN_TEMPLATE.format(contexts=ctx, question=question),
                system=prompts.PLAIN_SYSTEM,
            )
        )
        answer = raw.strip()
        return GenerationOutput(answer, [], looks_like_refusal(answer))
