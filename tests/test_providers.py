"""OpenAI and Jev clients, the Jev judge, the usage ledger and calibration: mocked HTTP only."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
import pytest

from rag_eval.generation.generator import Generator
from rag_eval.judge.jev_judge import JevJudge, judge_body
from rag_eval.llm import CachedLLM, FakeLLM, LLMRequest
from rag_eval.llm.base import Usage
from rag_eval.llm.jev import JEV_URL, JevAPIError, JevClient
from rag_eval.llm.openai_client import OpenAIClient
from rag_eval.llm.usage import BudgetExceededError, UsageLedger, estimate_cost
from rag_eval.stats import brier_score, expected_calibration_error

DUMMY = "sk-test-not-a-real-key"


def _chat_response(content: str) -> dict[str, object]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-5.4-mini-2026-03-17",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
    }


def test_openai_client_structured_output_and_usage() -> None:
    seen: list[dict[str, object]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content))
        assert req.url.path.endswith("/chat/completions")
        body = {"answer": "Montevideo", "citations": ["p0"], "abstain": False}
        return httpx.Response(200, json=_chat_response(json.dumps(body)))

    ledger = UsageLedger(max_cost_usd=1.0)
    client = OpenAIClient(
        "gpt-5.4-mini",
        DUMMY,
        ledger=ledger,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        max_retries=0,
    )
    out = Generator(client, "grounded").answer("Capital of Uruguay?", [("p0", "Montevideo.")])
    assert out.parse_ok and out.answer == "Montevideo" and out.citations == ["p0"]
    sent = seen[0]
    assert sent["temperature"] == 0.0 and sent["model"] == "gpt-5.4-mini"
    fmt = sent["response_format"]
    assert isinstance(fmt, dict) and fmt["type"] == "json_schema"
    assert fmt["json_schema"]["strict"] is True
    line = ledger.snapshot()["openai:gpt-5.4-mini"]
    assert line["calls"] == 1 and line["input_tokens"] == 100 and line["output_tokens"] == 10
    assert client.last_served_model == "gpt-5.4-mini-2026-03-17"


def test_openai_plain_prompt_has_no_response_format() -> None:
    seen: list[dict[str, object]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content))
        return httpx.Response(200, json=_chat_response("Montevideo"))

    client = OpenAIClient(
        "gpt-5.4-mini",
        DUMMY,
        ledger=UsageLedger(),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        max_retries=0,
    )
    assert client.generate(LLMRequest("answer", "Q?", system="sys")) == "Montevideo"
    assert "response_format" not in seen[0]
    assert seen[0]["messages"][0] == {"role": "system", "content": "sys"}


JEV_OK = {
    "model": "jev-1.13.0",
    "answers": {
        "correctness": {
            "type": "choice",
            "choice": "correct",
            "confidence": 0.98,
            "probabilities": {"correct": 0.99, "incorrect": 0.01},
        },
        "faithfulness": {
            "type": "choice",
            "choice": "unsupported",
            "confidence": 0.7,
            "probabilities": {"supported": 0.3, "unsupported": 0.7},
        },
    },
    "usage": {"input_tokens": 479, "output_tokens": 64},
}


def _jev(handler: httpx.MockTransport, ledger: UsageLedger | None = None) -> JevClient:
    return JevClient(
        DUMMY, ledger=ledger or UsageLedger(), http_client=httpx.Client(transport=handler)
    )


def test_jev_client_request_shape_and_judge_mapping() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json=JEV_OK)

    ledger = UsageLedger()
    judge = JevJudge(_jev(httpx.MockTransport(handler), ledger))
    v = judge.score("Who?", "Lincoln", "It was Lincoln.", [("p1", "Lincoln was president.")])
    assert v is not None
    assert v.p_correct == pytest.approx(0.99) and v.is_correct
    assert v.p_supported == pytest.approx(0.3) and v.hallucinated
    assert v.correctness == 5 and v.faithfulness == 1 and v.confidence == pytest.approx(0.98)
    req = seen[0]
    assert str(req.url) == JEV_URL
    assert req.headers["authorization"] == f"Bearer {DUMMY}"
    body = json.loads(req.content)
    assert body["model"] == "jev-1.13.0"
    assert set(body["questions"]) == {"correctness", "faithfulness"}
    assert body["questions"]["correctness"]["criteria"].keys() == {"correct", "incorrect"}
    assert body["state"]["reference_answer"] == "Lincoln"
    assert ledger.snapshot()["typesafe:jev-1.13.0"]["input_tokens"] == 479


def test_jev_unanswerable_asks_about_abstention() -> None:
    body = judge_body("Who founded Zerodha?", "", "Not in the passages.", [("p1", "x")])
    assert "reference_answer" not in body["state"]
    assert "decline" in body["questions"]["correctness"]["instructions"]


def test_jev_pairwise_and_bad_payload() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        if "winner" in body["questions"]:
            return httpx.Response(
                200,
                json={
                    "answers": {"winner": {"choice": "B", "probabilities": {"A": 0.2, "B": 0.8}}}
                },
            )
        return httpx.Response(200, json={"oops": True})

    judge = JevJudge(_jev(httpx.MockTransport(handler)))
    assert judge.pairwise("q", "ref", "a1", "a2") == "B"
    assert judge.score("q", "ref", "a", []) is None  # unparseable -> counted, not hidden


def test_jev_auth_error_is_not_retried() -> None:
    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(401, json={"error": "bad key"})

    with pytest.raises(JevAPIError) as exc:
        _jev(httpx.MockTransport(handler)).generate(LLMRequest("judge_jev", json.dumps({"q": 1})))
    assert exc.value.status == 401 and calls == 1


def test_cache_key_includes_provider_and_stores_usage(tmp_path: Path) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=JEV_OK)

    inner = _jev(httpx.MockTransport(handler))
    cached = CachedLLM(inner, tmp_path / "c.sqlite")
    req = LLMRequest("judge_jev", json.dumps({"state": {}, "questions": {}}))
    assert cached.generate(req) == cached.generate(req)
    assert cached.hits == 1 and cached.misses == 1
    assert CachedLLM.key("m", req, "typesafe") != CachedLLM.key("m", req, "openai")
    row = cached._conn.execute("SELECT provider, input_tokens FROM llm_cache").fetchone()
    assert row == ("typesafe", 479)


def test_budget_guard_and_cost() -> None:
    assert estimate_cost("gpt-5.4-mini", Usage(1_000_000, 0)) == pytest.approx(0.75)
    assert estimate_cost("jev-1.13.0", Usage(1_000_000, 1_000_000)) == pytest.approx(0.042)
    ledger = UsageLedger(max_cost_usd=0.5)
    with pytest.raises(BudgetExceededError):
        ledger.record("openai", "gpt-5.4-mini", Usage(1_000_000, 0))


def test_fake_llm_answers_jev_shaped_requests() -> None:
    v = JevJudge(FakeLLM()).score("Q?", "ref", "ans", [("p1", "text")])
    assert v is not None and v.p_correct is not None and 0 <= v.p_correct <= 1


def test_calibration_metrics() -> None:
    p = np.array([0.9, 0.9, 0.1, 0.1])
    y = np.array([1, 1, 0, 0])
    assert brier_score(p, y) == pytest.approx(0.01)
    assert expected_calibration_error(p, y) == pytest.approx(0.1)
    assert expected_calibration_error(np.array([1.0, 0.0]), np.array([1, 0])) == 0.0
