"""The LLM interface every component codes against."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class LLMRequest:
    """Everything that determines an LLM output (and therefore the cache key).

    task: a short tag ("answer", "judge", ...) used for logging and by FakeLLM.
    salt: lets callers deliberately bypass the cache, e.g. judge rerun-consistency.
    json_schema: optional JSON-schema text; providers with structured output (OpenAI)
        enforce it, others fall back to plain JSON mode.
    """

    task: str
    prompt: str
    system: str | None = None
    json_output: bool = False
    temperature: float = 0.0
    salt: str = ""
    json_schema: str = ""


@dataclass(frozen=True)
class Usage:
    """Token counts reported by the provider for one call (None when not reported)."""

    input_tokens: int | None = None
    output_tokens: int | None = None


class QuotaExhaustedError(RuntimeError):
    """Raised when a provider quota is gone, so a run can stop cleanly and resume later."""


class LLMClient(Protocol):
    """Anything that turns an LLMRequest into text."""

    @property
    def model_id(self) -> str: ...

    def generate(self, request: LLMRequest) -> str: ...


@runtime_checkable
class UsageReportingLLM(Protocol):
    """Real clients also return token usage, so the cache can store it and runs can cost it."""

    @property
    def model_id(self) -> str: ...

    @property
    def provider(self) -> str: ...

    def generate_with_usage(self, request: LLMRequest) -> tuple[str, Usage]: ...
