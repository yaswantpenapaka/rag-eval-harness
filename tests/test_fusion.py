import pytest

from rag_eval.retrieval.fusion import reciprocal_rank_fusion


def test_rrf_known_values() -> None:
    fused = dict(reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["c"] == pytest.approx(1 / 63)
    assert fused["d"] == pytest.approx(1 / 63)


def test_rrf_order_and_deterministic_ties() -> None:
    ranked = [d for d, _ in reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]])]
    # a and b tie exactly; a appeared first so it wins. c before d for the same reason.
    assert ranked == ["a", "b", "c", "d"]


def test_rrf_rewards_agreement() -> None:
    ranked = [d for d, _ in reciprocal_rank_fusion([["x", "y"], ["z", "y"], ["w", "y"]])]
    assert ranked[0] == "y"
