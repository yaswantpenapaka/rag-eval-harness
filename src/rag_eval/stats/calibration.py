"""Calibration of probabilistic verdicts: expected calibration error and Brier score."""

from __future__ import annotations

import numpy as np


def brier_score(p: np.ndarray, y: np.ndarray) -> float:
    """Mean squared error between predicted probability and the 0/1 outcome."""
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    if len(p) == 0:
        return float("nan")
    return float(np.mean((p - y) ** 2))


def expected_calibration_error(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """ECE with equal-width bins on [0, 1]: sum_b (n_b / n) * |acc_b - conf_b|.

    The last bin is closed on the right so p = 1.0 is counted.
    """
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    if len(p) == 0:
        return float("nan")
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)
