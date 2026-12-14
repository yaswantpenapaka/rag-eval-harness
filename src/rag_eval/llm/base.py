"""The LLM interface every component codes against."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class LLMRequest:
    """Everything that determines an LLM output (and therefore the cache key).

    task: a short tag ("answer", "judge", ...) used for logging and by FakeLLM.
    salt: lets callers deliberately bypass the cache, e.g. judge rerun-consistency.
    """

    task: str
    prompt: str
    system: str | None = None
    json_output: bool = False
    temperature: float = 0.0
    salt: str = ""


class LLMClient(Protocol):
    """Anything that turns an LLMRequest into text."""

    @property
    def model_id(self) -> str: ...

    def generate(self, request: LLMRequest) -> str: ...
