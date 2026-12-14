"""Cohen's kappa: agreement between two raters beyond chance.

Raw percent agreement overstates reliability when labels are unbalanced (two
raters who both say "pass" 95% of the time agree often by luck). Kappa
subtracts the agreement expected if each rater labelled independently with
their own label frequencies.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rag_eval.stats.bootstrap import percentile_bounds, validate_resampling

# Tolerance for treating expected agreement as exactly 1 (floating-point safe).
_EPS = 1e-12


@dataclass(frozen=True)
class KappaBootstrapResult:
    """Bootstrap-result-like container for Cohen's kappa.

    ``kappa`` is the kappa computed on the original ratings (not the bootstrap
    mean), mirroring how ``BootstrapResult.mean_diff`` is the observed statistic.
    """

    kappa: float
    ci_low: float
    ci_high: float
    n: int


def validate_ratings(r1: ArrayLike, r2: ArrayLike) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Validate two paired label sequences and encode labels as integer codes.

    Labels may be arbitrary (strings, ints, bools); they are mapped to codes
    over the pooled label set so the confusion matrix is well defined.
    """
    a = np.asarray(r1)
    b = np.asarray(r2)
    for name, arr in (("r1", a), ("r2", b)):
        if arr.ndim != 1:
            raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
        if arr.size == 0:
            raise ValueError(f"{name} must be non-empty")
    if a.size != b.size:
        raise ValueError(f"r1 and r2 must have equal length, got {a.size} and {b.size}")
    try:
        # Pool both raters' labels so a label used by only one rater still gets a column.
        _, codes = np.unique(np.concatenate([a, b]), return_inverse=True)
    except TypeError as exc:
        raise ValueError("ratings must be mutually comparable labels") from exc
    codes = np.asarray(codes).reshape(-1)
    return codes[: a.size].astype(np.intp), codes[a.size :].astype(np.intp)


def _kappa_from_codes(c1: NDArray[np.intp], c2: NDArray[np.intp], k: int) -> float:
    n = c1.size
    counts = np.bincount(c1 * k + c2, minlength=k * k).reshape(k, k).astype(np.float64)
    observed = float(np.trace(counts)) / n
    # Expected agreement: sum_l P(rater1 = l) * P(rater2 = l), the independence model.
    expected = float(np.dot(counts.sum(axis=1), counts.sum(axis=0))) / (n * n)
    if 1.0 - expected <= _EPS:
        # Degenerate case: both raters used a single, identical label for every
        # item, so chance agreement is 1 and kappa = (p_o - p_e) / (1 - p_e) is
        # 0/0. Choice: return 1.0 when the raters agree on every item (they are
        # perfectly consistent, just on a constant label) and 0.0 otherwise
        # (no agreement beyond the chance level, which is already total).
        return 1.0 if observed >= 1.0 - _EPS else 0.0
    return (observed - expected) / (1.0 - expected)


def cohens_kappa(r1: np.ndarray, r2: np.ndarray) -> float:
    """Cohen's kappa between two raters' labels on the same items.

    kappa = (p_o - p_e) / (1 - p_e), where p_o is the observed agreement and
    p_e is the agreement expected by chance from the raters' marginals.
    1 means perfect agreement, 0 means chance-level agreement, negative means
    worse than chance.

    Degenerate case: if both raters assign one and the same label to every
    item, p_e = 1 and kappa is undefined (0/0). This implementation returns
    1.0 if the two raters agree on every item (they always will in that case
    when p_e = 1 exactly), else 0.0. Note this differs from scikit-learn, which
    returns NaN here.

    Args:
        r1: labels from rater 1, shape (n,); any hashable comparable labels.
        r2: labels from rater 2, shape (n,).

    Raises:
        ValueError: if inputs are not equal-length, non-empty 1-D sequences.
    """
    c1, c2 = validate_ratings(r1, r2)
    k = int(max(int(np.max(c1)), int(np.max(c2)))) + 1
    return float(_kappa_from_codes(c1, c2, k))


def kappa_bootstrap_ci(
    r1: np.ndarray,
    r2: np.ndarray,
    n_resamples: int = 10000,
    ci: float = 0.95,
    seed: int = 0,
) -> KappaBootstrapResult:
    """Percentile bootstrap CI for Cohen's kappa.

    Items are resampled with replacement, keeping each item's pair of ratings
    together (the ratings are paired by item), and kappa is recomputed on each
    resample.

    Args:
        r1: labels from rater 1, shape (n,).
        r2: labels from rater 2, shape (n,).
        n_resamples: number of bootstrap resamples.
        ci: confidence level in (0, 1).
        seed: seed for ``np.random.default_rng``.

    Returns:
        KappaBootstrapResult with fields kappa, ci_low, ci_high, n.
    """
    c1, c2 = validate_ratings(r1, r2)
    validate_resampling(n_resamples, ci)
    k = int(max(int(np.max(c1)), int(np.max(c2)))) + 1
    n = int(c1.size)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot = np.array([_kappa_from_codes(c1[i], c2[i], k) for i in idx], dtype=np.float64)

    low, high = percentile_bounds(boot, ci)
    return KappaBootstrapResult(
        kappa=float(_kappa_from_codes(c1, c2, k)),
        ci_low=low,
        ci_high=high,
        n=n,
    )
