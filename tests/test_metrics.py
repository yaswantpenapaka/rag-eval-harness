import math

import pytest

from rag_eval.metrics import answer as am
from rag_eval.metrics import grounding as gm
from rag_eval.metrics import retrieval as rm
from rag_eval.retrieval.encoders import HashEmbedder


def test_retrieval_metrics_known_values() -> None:
    ranked, rel = [9, 4, 2, 7], {2, 7}
    assert rm.recall_at_k(ranked, rel, 3) == 0.5
    assert rm.recall_at_k(ranked, rel, 4) == 1.0
    assert rm.hit_at_k(ranked, rel, 2) == 0.0
    assert rm.hit_at_k(ranked, rel, 3) == 1.0
    assert rm.mrr(ranked, rel) == pytest.approx(1 / 3)
    assert rm.mrr([1, 2], {5}) == 0.0
    expected = (1 / math.log2(4) + 1 / math.log2(5)) / (1 + 1 / math.log2(3))
    assert rm.ndcg_at_k(ranked, rel, 10) == pytest.approx(expected)
    assert rm.recall_at_k(ranked, set(), 5) == 0.0


def test_normalisation_em_and_f1() -> None:
    assert am.normalize_answer("The  Eiffel-Tower!") == "eiffeltower"
    assert am.exact_match("the Montevideo.", "Montevideo") == 1.0
    assert am.token_f1("John Wilkes Booth", "Booth") == pytest.approx(0.5)
    assert am.token_f1("", "") == 1.0
    assert am.token_f1("paris", "london") == 0.0
    assert am.contains_reference("It was John Wilkes Booth.", "John Wilkes Booth") == 1.0


def test_rouge_l_known_value() -> None:
    # LCS("w x y z", "w y z v") = "w y z" -> P = R = 3/4
    assert am.rouge_l("w x y z", "w y z v") == pytest.approx(0.75)
    assert am.rouge_l("", "x") == 0.0


def test_embedding_cosine_identity() -> None:
    sims = am.embedding_cosine(
        ["red apple", "blue car"], ["red apple", "green tree"], HashEmbedder()
    )
    assert sims[0] == pytest.approx(1.0, abs=1e-5)
    assert sims[1] < 0.5


def test_citation_checks() -> None:
    ctx = {"p1": "Montevideo is the capital of Uruguay.", "p2": "Kangaroos hop."}
    assert gm.citation_validity(["p1", "p9"], ["p1", "p2"]) == 0.5
    assert gm.citation_validity([], ["p1"]) is None
    assert gm.citation_support("Montevideo", ["p1"], ctx) == 1.0
    assert gm.citation_support("Montevideo", ["p2"], ctx) == 0.0


def test_bertscore_never_sends_empty_strings(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    import torch

    seen: list[list[str]] = []

    def fake_score(cands: list[str], refs: list[str], **_: object) -> tuple[object, ...]:
        seen.append(cands + refs)
        t = torch.full((len(cands),), 0.9)
        return t, t, t

    monkeypatch.setitem(sys.modules, "bert_score", types.SimpleNamespace(score=fake_score))
    from rag_eval.metrics.answer import bertscore_f1

    out = bertscore_f1(["Paris", "", "  "], ["Paris", "Rome", "Oslo"])
    assert out == pytest.approx([0.9, 0.0, 0.0])
    assert all(s.strip() for s in seen[0])
