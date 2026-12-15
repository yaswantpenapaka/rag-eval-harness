"""Gemini client (google-genai SDK) with client-side rate limiting and retry/backoff."""

from __future__ import annotations

import logging
import threading
import time

import httpx
from google import genai
from google.genai import errors, types
from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from rag_eval.llm.base import LLMRequest, QuotaExhaustedError, Usage
from rag_eval.llm.usage import LEDGER

RETRYABLE_CODES = {429, 500, 502, 503, 504}
REQUEST_TIMEOUT_MS = 60_000  # a hung connection must fail fast and be retried, not block a run
log = logging.getLogger(__name__)


__all__ = ["GeminiClient", "QuotaExhaustedError"]


def _is_retryable(exc: BaseException) -> bool:
    # Timeouts / dropped connections. The SDK may use httpx or its httpx2 fork, so match
    # on the exception's module rather than one concrete class.
    if isinstance(exc, httpx.TransportError) or type(exc).__module__.startswith("httpx"):
        return True
    return isinstance(exc, errors.APIError) and exc.code in RETRYABLE_CODES and not _is_daily(exc)


def _log_retry(state: RetryCallState) -> None:
    exc = state.outcome.exception() if state.outcome else None
    log.warning("Gemini call failed (attempt %d): %s", state.attempt_number, str(exc)[:200])


def _is_daily(exc: BaseException) -> bool:
    # Per-day quota errors will not recover within a retry window; per-minute ones will.
    return isinstance(exc, errors.APIError) and exc.code == 429 and "PerDay" in str(exc)


class GeminiClient:
    provider = "gemini"

    def __init__(self, model: str, api_key: str, rpm: int = 8) -> None:
        self._model = model
        self._client = genai.Client(
            api_key=api_key, http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS)
        )
        self._min_interval = 60.0 / max(rpm, 1)
        self._last_call = 0.0
        self._lock = threading.Lock()

    @property
    def model_id(self) -> str:
        return self._model

    def _throttle(self) -> None:
        """Space calls evenly so we stay under the requests-per-minute limit."""
        with self._lock:
            wait = self._last_call + self._min_interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()

    @retry(
        retry=retry_if_exception(_is_retryable),
        wait=wait_exponential_jitter(initial=5, max=90),
        stop=stop_after_attempt(6),
        before_sleep=_log_retry,
        reraise=True,
    )
    def generate_with_usage(self, request: LLMRequest) -> tuple[str, Usage]:
        self._throttle()
        config = types.GenerateContentConfig(
            temperature=request.temperature,
            system_instruction=request.system,
            response_mime_type="application/json" if request.json_output else None,
            # 2.5-series models think by default; switch it off for short extractive QA
            # (saves quota and latency). Newer models reject thinking_budget, so skip it.
            thinking_config=(
                types.ThinkingConfig(thinking_budget=0)
                if self._model.startswith("gemini-2.5")
                else None
            ),
        )
        try:
            resp = self._client.models.generate_content(
                model=self._model, contents=request.prompt, config=config
            )
        except errors.APIError as exc:
            if _is_daily(exc):
                raise QuotaExhaustedError(str(exc)[:300]) from exc
            raise
        meta = resp.usage_metadata
        usage = Usage(
            meta.prompt_token_count if meta else None,
            meta.candidates_token_count if meta else None,
        )
        LEDGER.record(self.provider, self._model, usage)
        return resp.text or "", usage

    def generate(self, request: LLMRequest) -> str:
        return self.generate_with_usage(request)[0]
