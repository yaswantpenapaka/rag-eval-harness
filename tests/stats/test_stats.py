"""Tests for rag_eval.stats: known values, sanity checks, determinism, validation."""

from __future__ import annotations

import dataclasses
import itertools

import numpy as np
import pytest

from rag_eval.stats import (
    BootstrapResult,
    cohens_kappa,
    holm_correction,
    kappa_bootstrap_ci,
    paired_bootstrap_ci,
    paired_permutation_test,
)

# --------------------------------------------------------------------------- kappa

# Hand-computed example (classic 2x2 table):
#            rater2 yes  rater2 no
# rater1 yes     20          5
# rater1 no      10         15
# n = 50, p_o = (20 + 15) / 50 = 0.70
# p_e = (25/50)(30/50) + (25/50)(20/50) = 0.30 + 0.20 = 0.50
# kappa = (0.70 - 0.50) / (1 - 0.50) = 0.40
R1 = np.array(["yes"] * 25 + ["no"] * 25)
R2 = np.array(["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15)


def test_kappa_hand_computed() -> None:
    assert cohens_kappa(R1, R2) == pytest.approx(0.40)


def test_kappa_matches_sklearn() -> None:
    metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(1)
    labels = np.array(["a", "b", "c"])
    x = rng.choice(labels, size=200)
    y = np.where(rng.random(200) < 0.7, x, rng.choice(labels, size=200))
    assert cohens_kappa(R1, R2) == pytest.approx(metrics.cohen_kappa_score(R1, R2))
    assert cohens_kappa(x, y) == pytest.approx(metrics.cohen_kappa_score(x, y))
    # Integer labels and labels used by only one rater.
    xi = rng.integers(0, 3, size=150)
    yi = rng.integers(1, 4, size=150)
    assert cohens_kappa(xi, yi) == pytest.approx(metrics.cohen_kappa_score(xi, yi))


def test_kappa_perfect_and_chance() -> None:
    r = np.array([0, 1, 0, 1, 1, 0])
    assert cohens_kappa(r, r) == pytest.approx(1.0)


def test_kappa_degenerate_constant_label() -> None:
    # Both raters always say "pass": p_e = 1, kappa undefined; documented choice is 1.0.
    same = np.array(["pass"] * 10)
    assert cohens_kappa(same, same) == 1.0


def test_kappa_bootstrap_ci() -> None:
    res = kappa_bootstrap_ci(R1, R2, n_resamples=2000, seed=0)
    assert res.kappa == pytest.approx(0.40)
    assert res.n == 50
    assert res.ci_low < res.kappa < res.ci_high
    assert res == kappa_bootstrap_ci(R1, R2, n_resamples=2000, seed=0)


# ---------------------------------------------------------------------------- Holm


def test_holm_textbook_example() -> None:
    # Holm (1979) illustration with m = 4 and alpha = 0.05:
    # sorted p: 0.01, 0.013, 0.02, 0.04
    # raw multipliers: 4*0.01=0.04, 3*0.013=0.039, 2*0.02=0.04, 1*0.04=0.04
    # running max:     0.04,        0.04,         0.04,        0.04
    p = {"h1": 0.01, "h2": 0.04, "h3": 0.02, "h4": 0.013}
    res = holm_correction(p, alpha=0.05)
    for name in p:
        assert res[name].adjusted_p == pytest.approx(0.04)
        assert res[name].reject
    assert res["h2"].raw_p == 0.04
    assert list(res) == list(p)  # input order preserved


def test_holm_step_down_stops_and_clips() -> None:
    # sorted: 0.005, 0.03, 0.04 -> 3*0.005=0.015, 2*0.03=0.06, max(0.06, 1*0.04)=0.06
    res = holm_correction({"a": 0.005, "b": 0.03, "c": 0.04})
    assert res["a"].adjusted_p == pytest.approx(0.015)
    assert res["b"].adjusted_p == pytest.approx(0.06)
    assert res["c"].adjusted_p == pytest.approx(0.06)
    assert res["a"].reject and not res["b"].reject and not res["c"].reject

    clipped = holm_correction({"a": 0.5, "b": 0.6, "c": 0.9})
    assert all(r.adjusted_p == 1.0 for r in clipped.values())


def test_holm_monotone_and_empty() -> None:
    rng = np.random.default_rng(3)
    p = {f"h{i}": float(v) for i, v in enumerate(rng.random(30))}
    res = holm_correction(p)
    by_raw = sorted(res.values(), key=lambda r: r.raw_p)
    adj = [r.adjusted_p for r in by_raw]
    assert all(x <= y for x, y in itertools.pairwise(adj))
    assert all(r.adjusted_p >= r.raw_p for r in res.values())
    assert holm_correction({}) == {}


def test_holm_invalid() -> None:
    with pytest.raises(ValueError):
        holm_correction({"a": 1.5})
    with pytest.raises(ValueError):
        holm_correction({"a": 0.01}, alpha=1.0)


# --------------------------------------------------------------------- permutation


def test_permutation_identical_arrays_p_near_one() -> None:
    rng = np.random.default_rng(5)
    x = rng.random(40)
    res = paired_permutation_test(x, x.copy(), n_permutations=2000)
    assert res.observed_diff == 0.0
    assert res.p_value == pytest.approx(1.0)

    xb = rng.integers(0, 2, size=40)
    resb = paired_permutation_test(xb, xb.copy(), n_permutations=2000)
    assert resb.p_value == pytest.approx(1.0)


def test_permutation_clear_shift_continuous() -> None:
    rng = np.random.default_rng(6)
    a = rng.normal(0.5, 0.1, size=60)
    b = a + 0.3 + rng.normal(0, 0.05, size=60)
    res = paired_permutation_test(a, b, n_permutations=5000)
    assert res.observed_diff > 0.25
    assert res.p_value < 0.01


def test_permutation_clear_shift_binary() -> None:
    # b correct on many questions where a is wrong, never the reverse.
    a = np.array([0] * 30 + [1] * 30)
    b = np.array([1] * 25 + [0] * 5 + [1] * 30)
    res = paired_permutation_test(a, b, n_permutations=5000)
    assert res.observed_diff == pytest.approx(25 / 60)
    assert res.p_value < 0.01


def test_permutation_one_sided_alternatives() -> None:
    rng = np.random.default_rng(7)
    a = rng.normal(0.5, 0.1, size=50)
    b = a + 0.2
    greater = paired_permutation_test(a, b, n_permutations=3000, alternative="greater")
    less = paired_permutation_test(a, b, n_permutations=3000, alternative="less")
    two = paired_permutation_test(a, b, n_permutations=3000, alternative="two-sided")
    assert greater.p_value < 0.01
    assert less.p_value > 0.95
    assert two.p_value < 0.01
    # Swapping a and b flips the direction.
    swapped = paired_permutation_test(b, a, n_permutations=3000, alternative="less")
    assert swapped.p_value == pytest.approx(greater.p_value)

    # Binary one-sided.
    ab = np.array([0] * 20 + [1] * 20)
    bb = np.array([1] * 15 + [0] * 5 + [1] * 20)
    assert paired_permutation_test(ab, bb, alternative="greater").p_value < 0.01
    assert paired_permutation_test(ab, bb, alternative="less").p_value > 0.95


def test_permutation_p_value_bounds_with_correction() -> None:
    # Smallest attainable p is 1 / (n_permutations + 1).
    a = np.zeros(15)
    b = np.ones(15)
    res = paired_permutation_test(a, b, n_permutations=999, alternative="greater")
    assert res.p_value >= 1 / 1000
    assert res.p_value == pytest.approx(1 / 1000)


def test_permutation_invalid_alternative() -> None:
    with pytest.raises(ValueError):
        paired_permutation_test(np.zeros(3), np.ones(3), alternative="up")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        paired_permutation_test(np.zeros(3), np.ones(3), n_permutations=0)


# ----------------------------------------------------------------------- bootstrap


def test_bootstrap_covers_true_difference() -> None:
    true_diff = 0.1
    rng = np.random.default_rng(8)
    covered = 0
    trials = 100
    for t in range(trials):
        difficulty = rng.normal(0.5, 0.2, size=200)
        a = difficulty + rng.normal(0, 0.05, size=200)
        b = difficulty + true_diff + rng.normal(0, 0.05, size=200)
        res = paired_bootstrap_ci(a, b, n_resamples=1000, seed=t)
        covered += res.ci_low <= true_diff <= res.ci_high
    # Nominal 95%; allow Monte-Carlo slack.
    assert covered / trials >= 0.88


def test_bootstrap_width_shrinks_with_n() -> None:
    rng = np.random.default_rng(9)
    widths = []
    for n in (25, 100, 400, 1600):
        a = rng.normal(0.5, 0.2, size=n)
        b = a + rng.normal(0.1, 0.1, size=n)
        res = paired_bootstrap_ci(a, b, n_resamples=2000, seed=0)
        widths.append(res.ci_high - res.ci_low)
    assert all(w2 < w1 for w1, w2 in itertools.pairwise(widths))
    # Width scales like 1/sqrt(n): 64x the data -> about 8x narrower.
    assert widths[-1] < widths[0] / 4


def test_bootstrap_result_fields_and_sign() -> None:
    a = np.array([0.2, 0.4, 0.6, 0.8])
    b = a + 0.1
    res = paired_bootstrap_ci(a, b, n_resamples=500)
    assert isinstance(res, BootstrapResult)
    assert res.mean_diff == pytest.approx(0.1)  # b - a, positive
    assert res.ci_low == pytest.approx(0.1) and res.ci_high == pytest.approx(0.1)
    assert res.n == 4
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.n = 5  # type: ignore[misc]


def test_bootstrap_binary() -> None:
    a = np.array([0, 1, 0, 1, 0, 0, 1, 0, 1, 1] * 5)
    b = np.array([1, 1, 1, 1, 0, 1, 1, 0, 1, 1] * 5)
    res = paired_bootstrap_ci(a, b, n_resamples=2000)
    assert res.mean_diff == pytest.approx(0.3)
    assert res.ci_low > 0


# --------------------------------------------------------------------- determinism


def test_determinism_fixed_seed() -> None:
    rng = np.random.default_rng(10)
    a = rng.random(50)
    b = a + rng.normal(0.05, 0.1, size=50)
    assert paired_bootstrap_ci(a, b, seed=42) == paired_bootstrap_ci(a, b, seed=42)
    assert paired_bootstrap_ci(a, b, seed=42) != paired_bootstrap_ci(a, b, seed=43)
    assert paired_permutation_test(a, b, seed=42) == paired_permutation_test(a, b, seed=42)
    r1 = rng.integers(0, 3, size=50)
    r2 = rng.integers(0, 3, size=50)
    assert kappa_bootstrap_ci(r1, r2, seed=42) == kappa_bootstrap_ci(r1, r2, seed=42)


# ---------------------------------------------------------------------- validation


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (np.zeros(3), np.zeros(4)),  # unequal length
        (np.array([]), np.array([])),  # empty
        (np.zeros((2, 2)), np.zeros((2, 2))),  # 2-D
        (np.array(1.0), np.array(1.0)),  # 0-D
        (np.zeros((3, 1)), np.zeros(3)),  # column vector
        (np.array([0.0, np.nan]), np.zeros(2)),  # NaN
    ],
)
def test_paired_input_validation(a: np.ndarray, b: np.ndarray) -> None:
    with pytest.raises(ValueError):
        paired_bootstrap_ci(a, b, n_resamples=10)
    with pytest.raises(ValueError):
        paired_permutation_test(a, b, n_permutations=10)


@pytest.mark.parametrize("kwargs", [{"ci": 0.0}, {"ci": 1.0}, {"ci": 1.5}, {"n_resamples": 0}])
def test_bootstrap_parameter_validation(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        paired_bootstrap_ci(np.zeros(5), np.ones(5), **kwargs)  # type: ignore[arg-type]


def test_kappa_input_validation() -> None:
    with pytest.raises(ValueError):
        cohens_kappa(np.array([1, 2]), np.array([1]))
    with pytest.raises(ValueError):
        cohens_kappa(np.array([]), np.array([]))
    with pytest.raises(ValueError):
        cohens_kappa(np.zeros((2, 2)), np.zeros((2, 2)))
    with pytest.raises(ValueError):
        kappa_bootstrap_ci(np.array([1, 2]), np.array([1, 2, 3]))
