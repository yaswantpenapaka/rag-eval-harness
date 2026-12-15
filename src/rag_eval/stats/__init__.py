"""Statistical tools for comparing RAG systems: bootstrap CIs, permutation
tests, Holm correction for multiple comparisons, and inter-rater agreement."""

from rag_eval.stats.agreement import (
    KappaBootstrapResult,
    cohens_kappa,
    kappa_bootstrap_ci,
)
from rag_eval.stats.bootstrap import BootstrapResult, paired_bootstrap_ci
from rag_eval.stats.calibration import brier_score, expected_calibration_error
from rag_eval.stats.correction import HolmResult, holm_correction
from rag_eval.stats.permutation import (
    Alternative,
    PermutationResult,
    paired_permutation_test,
)

__all__ = [
    "Alternative",
    "BootstrapResult",
    "HolmResult",
    "KappaBootstrapResult",
    "PermutationResult",
    "brier_score",
    "cohens_kappa",
    "expected_calibration_error",
    "holm_correction",
    "kappa_bootstrap_ci",
    "paired_bootstrap_ci",
    "paired_permutation_test",
]
