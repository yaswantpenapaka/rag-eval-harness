"""Paired bootstrap confidence intervals for per-question score differences.

Why paired: both systems are evaluated on the *same* questions, so question
difficulty is shared. Resampling questions (keeping each question's two scores
together) removes that shared variance and gives a much tighter, more honest
interval than treating the two systems' scores as independent samples.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class BootstrapResult:
    """Point estimate and percentile confidence interval.

    ``mean_diff`` is the observed statistic (mean of b - a for the paired
    bootstrap), computed on the original data rather than the bootstrap mean,
    so the estimate is not shifted by bootstrap bias.
    """

    mean_diff: float
    ci_low: float
    ci_high: float
    n: int


def as_1d_float(x: ArrayLike, name: str) -> NDArray[np.float64]:
    """Convert ``x`` to a 1-D float64 array, rejecting other shapes and empties."""
    arr = np.asarray(x)
    if arr.ndim != 1:
        # A (n, 1) column would silently broadcast against a (n,) vector and
        # produce an n x n matrix of differences, so insist on flat arrays.
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    try:
        return arr.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain numeric values") from exc


def validate_paired(a: ArrayLike, b: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validate two paired numeric arrays and return them as float64 vectors."""
    a_arr = as_1d_float(a, "a")
    b_arr = as_1d_float(b, "b")
    if a_arr.size != b_arr.size:
        # Pairing is by position: index i of a and b must be the same question.
        raise ValueError(f"a and b must have equal length, got {a_arr.size} and {b_arr.size}")
    if not (np.all(np.isfinite(a_arr)) and np.all(np.isfinite(b_arr))):
        raise ValueError("a and b must not contain NaN or infinite values")
    return a_arr, b_arr


def validate_resampling(n_resamples: int, ci: float) -> None:
    """Check the resample count and confidence level are usable."""
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    if not 0.0 < ci < 1.0:
        raise ValueError(f"ci must be strictly between 0 and 1, got {ci}")


def percentile_bounds(samples: NDArray[np.float64], ci: float) -> tuple[float, float]:
    """Equal-tailed percentile interval of bootstrap replicates."""
    alpha = 1.0 - ci
    low, high = np.quantile(samples, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(low), float(high)


def paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    n_resamples: int = 10000,
    ci: float = 0.95,
    seed: int = 0,
) -> BootstrapResult:
    """Percentile bootstrap CI for the mean paired difference ``b - a``.

    Draws ``n_resamples`` samples of ``n`` question indices with replacement,
    recomputes ``mean(b - a)`` on each, and takes the equal-tailed percentile
    interval (e.g. 2.5% and 97.5% for ``ci=0.95``).

    Args:
        a: per-question scores of the baseline system, shape (n,).
        b: per-question scores of the candidate system, shape (n,).
        n_resamples: number of bootstrap resamples.
        ci: confidence level in (0, 1).
        seed: seed for ``np.random.default_rng`` so results are reproducible.

    Returns:
        BootstrapResult with the observed mean difference, interval and n.

    Raises:
        ValueError: if inputs are not equal-length, non-empty, finite 1-D arrays.
    """
    a_arr, b_arr = validate_paired(a, b)
    validate_resampling(n_resamples, ci)

    # Positive means b is better than a on average.
    diffs = b_arr - a_arr
    n = int(diffs.size)
    rng = np.random.default_rng(seed)

    # Resample *indices* once and apply them to the paired differences, which is
    # the same as resampling (a_i, b_i) pairs but keeps the pairing explicit.
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = diffs[idx].mean(axis=1)

    low, high = percentile_bounds(boot_means, ci)
    return BootstrapResult(
        mean_diff=float(diffs.mean()),
        ci_low=low,
        ci_high=high,
        n=n,
    )
