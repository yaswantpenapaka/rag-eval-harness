from pathlib import Path

import pytest

from rag_eval.config import Settings, load_config
from rag_eval.data.golden import (
    build_golden,
    is_hard,
    load_unanswerable,
    norm_text,
    relevant_passages,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("path", sorted((ROOT / "configs").glob("*.yaml")), ids=lambda p: p.stem)
def test_every_config_validates(path: Path) -> None:
    cfg = load_config(path)
    assert cfg.name == path.stem


def test_offline_env_forces_fake(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_EVAL_OFFLINE", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    assert Settings(_env_file=None).use_fake_llm  # type: ignore[call-arg]
    monkeypatch.setenv("RAG_EVAL_OFFLINE", "0")
    assert not Settings(_env_file=None).use_fake_llm  # type: ignore[call-arg]
    monkeypatch.delenv("OPENAI_API_KEY")
    assert Settings(_env_file=None).use_fake_llm  # type: ignore[call-arg]  # no key -> mock


def test_provider_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "OPENAI_MODEL",
        "GEMINI_MODEL",
        "RAG_EVAL_LLM_MODEL",
        "RAG_EVAL_LLM_PROVIDER",
        "RAG_EVAL_JUDGE_PROVIDER",
    ):
        monkeypatch.delenv(var, raising=False)
    cfg = load_config(ROOT / "configs" / "l6a_grounded.yaml")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.resolve_llm(cfg) == ("openai", "gpt-5.4-mini")
    assert s.resolve_judge(cfg) == ("jev", "jev-1.13.0")
    monkeypatch.setenv("RAG_EVAL_LLM_PROVIDER", "gemini")
    monkeypatch.setenv("RAG_EVAL_JUDGE_PROVIDER", "openai")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.resolve_llm(cfg) == ("gemini", "gemini-3.5-flash-lite")
    assert s.resolve_judge(cfg) == ("openai", "gpt-5.4-mini")


def test_answer_containment_relevance(corpus: dict[int, str]) -> None:
    norm = {pid: norm_text(t) for pid, t in corpus.items()}
    assert relevant_passages("Montevideo", norm) == [0, 1]
    assert relevant_passages("Booth", norm) == [4]
    assert relevant_passages("Mont", norm) == []  # whole-phrase match only


def test_hard_flag_uses_question_only() -> None:
    assert is_hard("When did he die?", ["Lincoln died in 1865."])
    assert not is_hard("When did Lincoln die?", ["Lincoln died in 1865."])


def test_unanswerable_entities_absent(tmp_path: Path, corpus: dict[int, str]) -> None:
    p = tmp_path / "u.yaml"
    p.write_text('questions:\n  - {id: u1, entity: Zerodha, question: "Who founded Zerodha?"}\n')
    assert load_unanswerable(p, corpus)[0].answerable is False
    p.write_text('questions:\n  - {id: u1, entity: Montevideo, question: "Q"}\n')
    with pytest.raises(ValueError):
        load_unanswerable(p, corpus)


def test_build_golden_is_deterministic(tmp_path: Path) -> None:
    import pandas as pd

    corpus = {i: f"Fact number {i}: the answer is token{i} indeed." for i in range(40)}
    qa = pd.DataFrame(
        {
            "id": range(40),
            "question": [f"What is fact {i}?" for i in range(40)],
            "answer": [f"token{i}" for i in range(40)],
        }
    )
    u = tmp_path / "u.yaml"
    u.write_text(
        "questions:\n"
        + "".join(f'  - {{id: u{i}, entity: Zerodha{i}, question: "Q{i}"}}\n' for i in range(6))
    )
    a = build_golden(corpus, qa, u, n_test=20, n_val=10, seed=1)
    b = build_golden(corpus, qa, u, n_test=20, n_val=10, seed=1)
    assert [x.qid for x in a["test"]] == [x.qid for x in b["test"]]
    assert len(a["validation"]) == 12 and len(a["test"]) == 24
    assert not {x.qid for x in a["test"]} & {x.qid for x in a["validation"]}
