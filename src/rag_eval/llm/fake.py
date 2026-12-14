"""Deterministic FakeLLM for tests and --offline runs.

It is *not* a model: it returns plausible, schema-valid outputs derived from the
prompt so the whole pipeline (parsing, metrics, reports) can run end to end
without a key. Numbers produced with it are plumbing checks, never results.
"""

from __future__ import annotations

import hashlib
import json
import re

from rag_eval.llm.base import LLMRequest

_CTX_RE = re.compile(r"^\[(?P<id>[^\]]+)\]\s*(?P<text>.+)$", re.MULTILINE)
_Q_RE = re.compile(r"^Question:\s*(?P<q>.+)$", re.MULTILINE)


def _first_sentence(text: str) -> str:
    return re.split(r"(?<=[.!?])\s+", text.strip())[0][:300]


class FakeLLM:
    @property
    def model_id(self) -> str:
        return "fake-llm"

    def generate(self, request: LLMRequest) -> str:
        p = request.prompt
        contexts = _CTX_RE.findall(p)
        q_match = _Q_RE.search(p)
        question = q_match.group("q") if q_match else ""
        digest = int(hashlib.sha256((p + request.salt).encode()).hexdigest(), 16)

        if request.task == "answer":
            return _first_sentence(contexts[0][1]) if contexts else "I don't know."
        if request.task == "answer_json":
            if not contexts:
                return json.dumps({"answer": "", "citations": [], "abstain": True})
            return json.dumps(
                {
                    "answer": _first_sentence(contexts[0][1]),
                    "citations": [contexts[0][0]],
                    "abstain": False,
                }
            )
        if request.task == "judge":
            score = 1 + digest % 5
            return json.dumps(
                {
                    "claims": [{"claim": "fake claim", "supported": score >= 3}],
                    "correctness": score,
                    "faithfulness": score,
                    "rationale": "fake judge",
                }
            )
        if request.task == "pairwise":
            return json.dumps({"winner": "A" if digest % 2 else "B", "rationale": "fake"})
        if request.task == "hyde":
            return f"{question} This passage answers the question."
        if request.task == "multi_query":
            return "\n".join(f"{question} (variant {i})" for i in range(1, 4))
        return "fake response"
