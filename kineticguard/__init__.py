"""
KineticGuard — Reproducible Toolkit for Sparse Covalent Kinetic Inference.

Assesses numerical stability, structural vs. practical identifiability,
guarded model selection, replicate hierarchy, and uncertainty-aware sparse
inversion for irreversible covalent inhibitors.
"""
from .identifiability import compute_identifiability
from .model_selection import (
    COOKIE_PAPER_K,
    FULL_LIKELIHOOD_P,
    estimate_technical_icc,
    evaluate_model_selection,
)
from .pipeline import analyze_curve, analyze_single_point
from .reporting import classify_and_report
from .semantics import (
    DDRTCReport,
    IdentifiabilityDiagnostics,
    KineticGuardReport,
    ModelSelectionGuardResult,
    ParameterEstimate,
    ParameterKind,
    RankingConfidence,
    SolverResult,
    SparseInversionResult,
    StatusLabel,
)
from .solver import (
    analytical_two_point_ols,
    fit_legacy_unscaled_cookie,
    fit_nested_models,
    hyperbolic_rate,
    occupancy_to_kobs,
)
from .sparse_inversion import fit_ddrtc_diagonal, invert_single_point

__version__ = "0.1.1"

__all__ = [
    "__version__",
    "COOKIE_PAPER_K",
    "DDRTCReport",
    "FULL_LIKELIHOOD_P",
    "IdentifiabilityDiagnostics",
    "KineticGuardReport",
    "ModelSelectionGuardResult",
    "ParameterEstimate",
    "ParameterKind",
    "RankingConfidence",
    "SolverResult",
    "SparseInversionResult",
    "StatusLabel",
    "analytical_two_point_ols",
    "analyze_curve",
    "analyze_single_point",
    "classify_and_report",
    "compute_identifiability",
    "estimate_technical_icc",
    "evaluate_model_selection",
    "fit_ddrtc_diagonal",
    "fit_legacy_unscaled_cookie",
    "fit_nested_models",
    "hyperbolic_rate",
    "invert_single_point",
    "occupancy_to_kobs",
]
