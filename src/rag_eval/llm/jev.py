"""TypeSafe Jev (System One decision model) client.

Jev is not a text generator: it takes a *state* (the evidence) and named questions
with fixed options, and returns a probability for every option. Confirmed format
(smoke-tested Dec 2026, same shape as the BTP client):

POST https://api.typesafe.ai/v1/systemone   (Authorization: Bearer <TYPESAFE_API_KEY>)
  {"model": "jev-1.13.0", "state": {...},
   "questions": {"<name>": {"type": "choice", "instructions": "...",
                            "criteria": {"<option>": "<description>", ...}}}}
-> {"model": "jev-1.13.0",
    "answers": {"<name>": {"type": "choice", "choice": "<option>", "confidence": 0.98,
                           "probabilities": {"<option>": 0.99, ...}}},
    "usage": {"input_tokens": 479, "output_tokens": 64}}

To reuse the shared response cache this class implements the LLMClient protocol:
request.prompt carries the JSON body (without "model") and the raw JSON response is
returned as text.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from rag_eval.llm.base import LLMRequest, Usage
from rag_eval.llm.usage import LEDGER, UsageLedger

log = logging.getLogger(__name__)
JEV_URL = "https://api.typesafe.ai/v1/systemone"
JEV_MODEL = "jev-1.13.0"
RETRYABLE = {408, 409, 429, 500, 502, 503, 504}


class JevAPIError(RuntimeError):
    def __init__(self, status: int, body: str) -> None:
        super().__init__(f"Jev HTTP {status}: {body[:300]}")
        self.status = status


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.TransportError):
        return True
    return isinstance(exc, JevAPIError) and exc.status in RETRYABLE


class JevClient:
    provider = "typesafe"

    def __init__(
        self,
        api_key: str,
        model: str = JEV_MODEL,
        *,
        url: str = JEV_URL,
        ledger: UsageLedger | None = None,
        http_client: httpx.Client | None = None,
        timeout: float = 60.0,
    ) -> None:
        if not api_key:
            raise ValueError("TYPESAFE_API_KEY is required")
        self._model = model
        self._url = url
        self._ledger = ledger or LEDGER
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._http = http_client or httpx.Client(timeout=timeout)

    @property
    def model_id(self) -> str:
        return self._model

    @retry(
        retry=retry_if_exception(_retryable),
        wait=wait_exponential_jitter(initial=2, max=60),
        stop=stop_after_attempt(6),
        reraise=True,
    )
    def _post(self, body: dict[str, Any]) -> httpx.Response:
        resp = self._http.post(self._url, headers=self._headers, json=body)
        if resp.status_code != 200:
            raise JevAPIError(resp.status_code, resp.text)
        return resp

    def generate_with_usage(self, request: LLMRequest) -> tuple[str, Usage]:
        body = json.loads(request.prompt)
        body["model"] = self._model
        resp = self._post(body)
        payload = resp.json()
        raw_usage = payload.get("usage") if isinstance(payload, dict) else None
        usage = Usage(
            raw_usage.get("input_tokens") if isinstance(raw_usage, dict) else None,
            raw_usage.get("output_tokens") if isinstance(raw_usage, dict) else None,
        )
        served = payload.get("model") if isinstance(payload, dict) else None
        if served and served != self._model:
            log.warning("Jev served model %s, expected %s", served, self._model)
        self._ledger.record(self.provider, self._model, usage)
        return resp.text, usage

    def generate(self, request: LLMRequest) -> str:
        return self.generate_with_usage(request)[0]
