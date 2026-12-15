"""OpenAI chat-completions client: temperature 0, JSON-schema structured output, usage."""

from __future__ import annotations

import json
import logging
from typing import Any

import openai

from rag_eval.llm.base import LLMRequest, QuotaExhaustedError, Usage
from rag_eval.llm.usage import LEDGER, UsageLedger

log = logging.getLogger(__name__)
DEFAULT_OPENAI_MODEL = "gpt-5.4-mini"


class OpenAIClient:
    provider = "openai"

    def __init__(
        self,
        model: str,
        api_key: str,
        *,
        ledger: UsageLedger | None = None,
        http_client: Any = None,  # an httpx.Client (tests inject a MockTransport)
        max_retries: int = 5,
        timeout: float = 60.0,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required")
        self._model = model
        self._ledger = ledger or LEDGER
        # The SDK retries 408/409/429/5xx and connection errors with backoff.
        self._client = openai.OpenAI(
            api_key=api_key, max_retries=max_retries, timeout=timeout, http_client=http_client
        )
        self.last_served_model: str | None = None

    @property
    def model_id(self) -> str:
        return self._model

    def _response_format(self, request: LLMRequest) -> dict[str, Any] | None:
        if request.json_schema:
            return {
                "type": "json_schema",
                "json_schema": {
                    "name": "structured_output",
                    "strict": True,
                    "schema": json.loads(request.json_schema),
                },
            }
        if request.json_output:
            return {"type": "json_object"}
        return None

    def generate_with_usage(self, request: LLMRequest) -> tuple[str, Usage]:
        messages: list[dict[str, str]] = []
        if request.system:
            messages.append({"role": "system", "content": request.system})
        prompt = request.prompt
        if request.json_output and "json" not in prompt.lower():
            prompt += "\nReturn JSON."  # json_object mode requires the word JSON in the prompt
        messages.append({"role": "user", "content": prompt})
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": request.temperature,
        }
        fmt = self._response_format(request)
        if fmt is not None:
            kwargs["response_format"] = fmt
        try:
            resp = self._client.chat.completions.create(**kwargs)
        except openai.RateLimitError as exc:
            if "insufficient_quota" in str(exc):
                raise QuotaExhaustedError(str(exc)[:300]) from exc
            raise
        self.last_served_model = resp.model
        usage = Usage(
            resp.usage.prompt_tokens if resp.usage else None,
            resp.usage.completion_tokens if resp.usage else None,
        )
        self._ledger.record(self.provider, self._model, usage)
        return resp.choices[0].message.content or "", usage

    def generate(self, request: LLMRequest) -> str:
        return self.generate_with_usage(request)[0]
