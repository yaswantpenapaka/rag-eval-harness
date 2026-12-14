"""Ranking metrics over passage ids. All return a per-question value in [0, 1]."""

from __future__ import annotations

import math
from collections.abc import Sequence


def recall_at_k(ranked: Sequence[int], relevant: set[int], k: int) -> float:
    """Fraction of relevant passages that appear in the top k."""
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def hit_at_k(ranked: Sequence[int], relevant: set[int], k: int) -> float:
    """1 if any relevant passage is in the top k (a.k.a. success@k)."""
    return float(bool(set(ranked[:k]) & relevant))


def mrr(ranked: Sequence[int], relevant: set[int]) -> float:
    """Reciprocal rank of the first relevant passage (0 if none retrieved)."""
    for rank, pid in enumerate(ranked, start=1):
        if pid in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: Sequence[int], relevant: set[int], k: int) -> float:
    """Binary-relevance nDCG@k."""
    dcg = sum(1.0 / math.log2(i + 2) for i, pid in enumerate(ranked[:k]) if pid in relevant)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal else 0.0
