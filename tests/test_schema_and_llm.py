import json
from pathlib import Path

from rag_eval.generation.generator import Generator, looks_like_refusal
from rag_eval.generation.schema import GroundedAnswer, parse_grounded
from rag_eval.judge.llm_judge import LLMJudge
from rag_eval.llm import CachedLLM, FakeLLM, LLMRequest

FENCE = chr(96) * 3


def test_parse_grounded_valid_and_fenced() -> None:
    ans, ok = parse_grounded('{"answer": "Montevideo", "citations": ["p0-c0"], "abstain": false}')
    assert ok and ans.answer == "Montevideo" and ans.citations == ["p0-c0"]
    fenced = FENCE + 'json\n{"answer": "x", "citations": [], "abstain": false}\n' + FENCE
    assert parse_grounded(fenced)[1]


def test_parse_grounded_invalid_is_flagged_abstention() -> None:
    ans, ok = parse_grounded("Sorry, here is prose instead of JSON")
    assert not ok and ans.abstain
    ans, ok = parse_grounded('{"answer": 1, "citations": "p1"}')  # wrong types
    assert not ok


def test_bracketed_citation_ids_are_normalised() -> None:
    ans, ok = parse_grounded('{"answer": "x", "citations": ["[p12]", "p3"], "abstain": false}')
    assert ok and ans.citations == ["p12", "p3"]


def test_abstain_clears_answer() -> None:
    a = GroundedAnswer(answer="guess", citations=["p1"], abstain=True)
    assert a.answer == "" and a.citations == []


def test_refusal_detection() -> None:
    assert looks_like_refusal("The context does not mention this.")
    assert looks_like_refusal("I don't know")
    assert looks_like_refusal("Based on the provided context, there is no mention of Zerodha.")
    assert not looks_like_refusal("Montevideo")


def test_fake_llm_grounded_answer_cites_first_context() -> None:
    out = Generator(FakeLLM(), "grounded").answer("Q?", [("p3", "Lincoln was president. More.")])
    assert out.parse_ok and out.citations == ["p3"] and out.answer == "Lincoln was president."


def test_judge_parses_fake_verdict() -> None:
    v = LLMJudge(FakeLLM()).score("Q?", "ref", "ans", [("p1", "text")])
    assert v is not None and 1 <= v.correctness <= 5 and v.claim_support is not None


class CountingLLM(FakeLLM):
    def __init__(self) -> None:
        self.calls = 0

    def generate(self, request: LLMRequest) -> str:
        self.calls += 1
        return super().generate(request)


def test_cache_returns_identical_text_without_calling_again(tmp_path: Path) -> None:
    inner = CountingLLM()
    llm = CachedLLM(inner, tmp_path / "c.sqlite")
    req = LLMRequest("judge", "Question: q\n[p1] t", json_output=True)
    first, second = llm.generate(req), llm.generate(req)
    assert first == second and inner.calls == 1 and llm.hits == 1
    llm.generate(LLMRequest("judge", "Question: q\n[p1] t", json_output=True, salt="r1"))
    assert inner.calls == 2  # salt busts the cache on purpose
    assert json.loads(first)["correctness"] in range(1, 6)
