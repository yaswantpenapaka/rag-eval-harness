"""Paired permutation test via sign flips of per-question differences.

Under the null hypothesis that the two systems are exchangeable on each
question, the sign of every paired difference d_i = b_i - a_i is equally likely
to be + or -. Randomly flipping signs therefore gives the null distribution of
the mean difference without assuming normality, and it works unchanged for
binary 0/1 scores, where differences are in {-1, 0, +1}.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from rag_eval.stats.bootstrap import validate_paired

Alternative = Literal["two-sided", "greater", "less"]

# Floating-point means of sign-flipped values can miss exact equality by a few
# ulps; without a tolerance, permutations that are truly as extreme as the
# observed statistic would be dropped and the p-value would be too small.
_TOL = 1e-12


@dataclass(frozen=True)
class PermutationResult:
    """Observed mean paired difference (b - a) and the permutation p-value."""

    observed_diff: float
    p_value: float


def paired_permutation_test(
    a: np.ndarray,
    b: np.ndarray,
    n_permutations: int = 10000,
    seed: int = 0,
    alternative: Alternative = "two-sided",
) -> PermutationResult:
    """Sign-flip permutation test for the mean paired difference ``b - a``.

    Args:
        a: per-question scores of the baseline system, shape (n,). Binary 0/1 is fine.
        b: per-question scores of the candidate system, shape (n,).
        n_permutations: number of random sign-flip assignments.
        seed: seed for ``np.random.default_rng``.
        alternative: ``"two-sided"`` tests mean(b - a) != 0, ``"greater"`` tests
            mean(b - a) > 0 (b better), ``"less"`` tests mean(b - a) < 0.

    Returns:
        PermutationResult. ``p_value = (count_extreme + 1) / (n_permutations + 1)``;
        the +1 counts the observed assignment itself, which keeps the test valid
        (p is never exactly 0 and is never anti-conservative).

    Raises:
        ValueError: on invalid inputs, ``n_permutations < 1`` or unknown alternative.
    """
    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError(
            f"alternative must be 'two-sided', 'greater' or 'less', got {alternative!r}"
        )
    if n_permutations < 1:
        raise ValueError(f"n_permutations must be >= 1, got {n_permutations}")
    a_arr, b_arr = validate_paired(a, b)

    diffs = b_arr - a_arr
    n = int(diffs.size)
    observed = float(diffs.mean())

    rng = np.random.default_rng(seed)
    # Each row is one random assignment of +/-1 to the n paired differences.
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_permutations, n))
    perm_means = (signs * diffs).mean(axis=1)

    scale = 1.0 + abs(observed)
    if alternative == "two-sided":
        extreme = np.abs(perm_means) >= abs(observed) - _TOL * scale
    elif alternative == "greater":
        extreme = perm_means >= observed - _TOL * scale
    else:
        extreme = perm_means <= observed + _TOL * scale

    p_value = (int(np.count_nonzero(extreme)) + 1) / (n_permutations + 1)
    return PermutationResult(observed_diff=observed, p_value=float(p_value))
