"""Holm step-down correction for multiple comparisons.

When several systems or metrics are compared, each at level alpha, the chance
of at least one false positive grows with the number of tests. Holm's method
controls the family-wise error rate while being uniformly more powerful than
Bonferroni, and it makes no assumption about dependence between tests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class HolmResult:
    """Raw and Holm-adjusted p-value for one hypothesis, plus the reject decision."""

    raw_p: float
    adjusted_p: float
    reject: bool


def holm_correction(p_values: dict[str, float], alpha: float = 0.05) -> dict[str, HolmResult]:
    """Apply the Holm step-down correction to a family of p-values.

    Sort the m p-values ascending as p_(1) <= ... <= p_(m). The adjusted value
    for rank k is the running maximum

        adj_(k) = min(1, max_{j <= k} (m - j + 1) * p_(j))

    The running max enforces monotonicity: a hypothesis can never get a smaller
    adjusted p-value than a hypothesis with a smaller raw p-value. Rejecting
    when ``adjusted_p <= alpha`` is equivalent to the classic sequential rule.

    Args:
        p_values: mapping from hypothesis name to raw p-value in [0, 1].
        alpha: family-wise significance level in (0, 1).

    Returns:
        dict with the same keys (in the input order) mapping to HolmResult.

    Raises:
        ValueError: if alpha is not in (0, 1) or any p-value is not in [0, 1].
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be strictly between 0 and 1, got {alpha}")
    for name, p in p_values.items():
        if not math.isfinite(p) or not 0.0 <= p <= 1.0:
            raise ValueError(f"p-value for {name!r} must be in [0, 1], got {p}")

    m = len(p_values)
    # Stable sort keeps ties in input order, so the output is deterministic.
    order = sorted(p_values, key=lambda k: p_values[k])

    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, name in enumerate(order):  # rank is 0-based, so multiplier is m - rank
        candidate = min(1.0, (m - rank) * p_values[name])
        running_max = max(running_max, candidate)
        adjusted[name] = running_max

    return {
        name: HolmResult(
            raw_p=float(p),
            adjusted_p=float(adjusted[name]),
            reject=bool(adjusted[name] <= alpha),
        )
        for name, p in p_values.items()
    }
