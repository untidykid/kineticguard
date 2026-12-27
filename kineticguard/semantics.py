"""
KineticGuard — Parameter Semantics, Status Labels, and Result Data Structures.

Strictly separates covalent kinetic observables so that kinetic K_I,
thermodynamic K_D, reversible K_i, composite k_inact/K_I, and apparent or
model-derived parameters are never silently conflated.

Revision v0.1.1.dev0:
  - Enforces strict RFC-8259 JSON compliance in `.to_dict(strict_json=True)`
    (sanitizing NaN/Infinity floats to None) and adds `.to_json()` helpers.
  - Introduces typed `DDRTCReport` dataclass (with dict-compatible access).
  - Adds `min_concentration` to `IdentifiabilityDiagnostics` for exact
    saturated lower-bound computation (k_const / c_min).
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np


def _sanitize_json_value(obj: Any, strict_json: bool = True) -> Any:
    """Recursively convert dataclasses/Enums/NumPy values and optionally sanitize non-finite floats."""
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if strict_json and not math.isfinite(val):
            return None
        return val
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_json_value(obj.tolist(), strict_json=strict_json)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_value(v, strict_json=strict_json) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v, strict_json=strict_json) for v in obj]
    return obj


class ParameterKind(str, Enum):
    """Explicit mechanistic and experimental semantic tag for every kinetic quantity."""

    KINACT = "kinact"
    KINETIC_KI = "kinetic_KI"
    THERMODYNAMIC_KD = "thermodynamic_KD"
    REVERSIBLE_KI = "reversible_Ki"
    COMPOSITE_EFFICIENCY = "composite_kinact_over_KI"
    APPARENT_MODEL_DERIVED = "apparent_or_model_derived"


class StatusLabel(str, Enum):
    """Six canonical KineticGuard identifiability and reporting classifications."""

    COMPOSITE_ONLY = "COMPOSITE_ONLY"
    INDIVIDUAL_PARAMETERS_SUPPORTED = "INDIVIDUAL_PARAMETERS_SUPPORTED"
    INDIVIDUAL_PARAMETERS_WEAKLY_IDENTIFIED = "INDIVIDUAL_PARAMETERS_WEAKLY_IDENTIFIED"
    BOUND_ONLY = "BOUND_ONLY"
    NOT_IDENTIFIABLE = "NOT_IDENTIFIABLE"
    NUMERICALLY_UNSTABLE = "NUMERICALLY_UNSTABLE"


class RankingConfidence(str, Enum):
    """Qualitative confidence tier for cross-compound or cross-site ranking."""

    HIGH = "HIGH"
    MODERATE = "MODERATE"
    LOW = "LOW"
    UNRELIABLE = "UNRELIABLE"


@dataclass(frozen=True)
class ParameterEstimate:
    """A semantically tagged quantitative parameter estimate with uncertainty or bounds."""

    name: str
    kind: ParameterKind
    unit: str
    value: Optional[float] = None
    ci_low: Optional[float] = None
    ci_high: Optional[float] = None
    ci_level: float = 0.90
    ci_method: str = "none"
    bound_type: Optional[str] = None  # "lower", "upper", or None
    bound_value: Optional[float] = None
    is_identifiable: bool = False
    note: str = ""

    def to_dict(self, strict_json: bool = True) -> Dict[str, Any]:
        d = asdict(self)
        d["kind"] = self.kind.value
        return _sanitize_json_value(d, strict_json=strict_json)


@dataclass
class SolverResult:
    """Output of the scaled/multistart numerical solver across nested covalent models."""

    # Best global hyperbolic fit (k_obs(c) = k_inact * c / (K_I + c))
    kinact: float
    KI: float
    efficiency: float
    rss_hyp: float
    rss_const: float
    rss_lin: float
    rss_zero: float
    kinact_const: float
    eff_lin: float

    # Convergence, optimality, and scaling diagnostics
    converged: bool
    solver_method: str
    n_starts: int
    n_converged_starts: int
    nfev_best: int
    grad_norm_dimensionless: float
    grad_norm_unscaled: float
    active_bounds: List[str]
    nested_optimality_satisfied: bool
    multistart_KI_fold_spread: float
    multistart_kinact_fold_spread: float
    multistart_rss_rel_spread: float
    is_boundary_regime: bool
    boundary_type: Optional[str]  # "const_limit", "lin_limit", "zero_limit", or None

    # Optional analytical two-point exact reference
    analytical_two_point: Optional[Dict[str, Any]] = None
    # Scale factors used during fitting
    c_scale: float = 1.0
    y_scale: float = 1.0
    warnings: List[str] = field(default_factory=list)

    def to_dict(self, strict_json: bool = True) -> Dict[str, Any]:
        return _sanitize_json_value(asdict(self), strict_json=strict_json)


@dataclass
class IdentifiabilityDiagnostics:
    """Distinguishes structural vs practical identifiability and quantifies local/global curvature."""

    n_total_obs: int
    n_unique_concentrations: int
    n_independent_obs: int
    n_mean_params: int
    n_likelihood_params: int
    residual_df_total: int
    residual_df_independent: int

    structural_identifiable: bool
    structural_reason: str

    jacobian_rank: int
    jacobian_singular_values: List[float]
    condition_number: float
    param_correlation_log: Optional[float]

    # Practical uncertainty metrics
    crlb_rse_kinact: Optional[float]
    crlb_rse_KI: Optional[float]
    crlb_rse_eff: Optional[float]
    bootstrap_KI_ci90: Optional[Tuple[float, float]]
    bootstrap_kinact_ci90: Optional[Tuple[float, float]]
    bootstrap_eff_ci90: Optional[Tuple[float, float]]
    bootstrap_KI_fold_width: Optional[float]
    bootstrap_interior_fraction: Optional[float]

    # Profile likelihood bounds
    profile_KI_ci90: Optional[Tuple[Optional[float], Optional[float]]]
    profile_KI_bounded_low: bool
    profile_KI_bounded_high: bool
    profile_kinact_ci90: Optional[Tuple[Optional[float], Optional[float]]]
    profile_kinact_bounded_low: bool
    profile_kinact_bounded_high: bool

    # Saturation / design coverage metrics
    max_concentration: float
    estimated_saturation_at_cmax: Optional[float]  # c_max / (K_I + c_max)
    estimated_cmax_over_KI: Optional[float]
    max_observed_occupancy: Optional[float]
    starting_value_KI_fold_spread: float

    practical_identifiable: bool
    practical_reason: str
    warnings: List[str] = field(default_factory=list)
    min_concentration: float = 0.0

    def to_dict(self, strict_json: bool = True) -> Dict[str, Any]:
        return _sanitize_json_value(asdict(self), strict_json=strict_json)


@dataclass
class ModelSelectionGuardResult:
    """Guarded model selection auditing df=0, RSS=0, AIC/BIC/AICc domains, F-test, and replicate hierarchy."""

    n_total_obs: int
    n_independent_obs: int
    n_effective_obs: float
    replicate_icc: Optional[float]
    is_saturated_hyp: bool
    has_zero_df_hyp: bool
    has_degenerate_rss: bool

    # Explicit parameter-count convention record (COOKIE-Pro K=2 vs full likelihood p=3)
    k_convention_paper: Dict[str, int]
    p_convention_full_likelihood: Dict[str, int]

    # Guarded IC applicability
    aic_applicable: bool
    bic_applicable: bool
    aicc_applicable_paper_k: bool
    aicc_applicable_full_p: bool
    bic_less_strict_than_aic: bool

    # Values populated ONLY when applicable (None when invalid!)
    aic_values: Optional[Dict[str, float]]
    bic_values: Optional[Dict[str, float]]
    aicc_values_paper_k: Optional[Dict[str, float]]
    aicc_values_full_p: Optional[Dict[str, float]]
    selected_model_guarded: str

    # Classical nested F-test (Hyp vs best of Const/Lin)
    f_test_applicable: bool
    f_stat: Optional[float]
    f_df1: Optional[int]
    f_df2: Optional[int]
    f_pvalue: Optional[float]
    best_reduced_model: str

    warnings: List[str] = field(default_factory=list)

    def to_dict(self, strict_json: bool = True) -> Dict[str, Any]:
        return _sanitize_json_value(asdict(self), strict_json=strict_json)


@dataclass
class SparseInversionResult:
    """Output of single-point occupancy-to-kinetic inversion with explicit incompatibility tracking."""

    concentration: float
    incubation_time: float
    occupancy_observed: float
    is_censored_low: bool
    is_censored_high: bool
    k_obs_estimate: Optional[float]
    composite_efficiency: ParameterEstimate
    KI_inferred: ParameterEstimate
    kinact_prior_summary: Dict[str, Any]
    prob_nonpositive_KI: float
    prob_incompatible_occupancy: float
    KI_lower_bound_conservative: Optional[float]
    KI_upper_bound_conservative: Optional[float]
    status: StatusLabel
    status_rationale: List[str]
    ranking_confidence: RankingConfidence
    recommended_reporting_language: str
    warnings: List[str] = field(default_factory=list)

    def to_dict(self, strict_json: bool = True) -> Dict[str, Any]:
        d = asdict(self)
        d["composite_efficiency"] = self.composite_efficiency.to_dict(strict_json=strict_json)
        d["KI_inferred"] = self.KI_inferred.to_dict(strict_json=strict_json)
        d["status"] = self.status.value
        d["ranking_confidence"] = self.ranking_confidence.value
        return _sanitize_json_value(d, strict_json=strict_json)

    def to_json(self, indent: Optional[int] = None) -> str:
        return json.dumps(self.to_dict(strict_json=True), indent=indent, allow_nan=False)


@dataclass
class DDRTCReport:
    """Typed decision-ready report returned by 1D diagonal dDRTC fitting.

    Implements lightweight dict-compatible lookup (`__getitem__`, `get`, `__contains__`)
    over `to_dict()` to remain backwards-compatible with v0.1.0 dictionary consumers.
    """

    status: StatusLabel
    composite_efficiency: ParameterEstimate
    r2_occupancy_fit: Optional[float]
    rmse_occupancy: float
    n_points: int
    max_occupancy: float
    oc50_exposure: Optional[float]
    individual_parameters_supported: bool
    recommended_reporting_language: str
    warnings: List[str] = field(default_factory=list)

    def to_dict(self, strict_json: bool = True) -> Dict[str, Any]:
        d = {
            "status": self.status.value,
            "composite_efficiency": self.composite_efficiency.to_dict(strict_json=strict_json),
            "r2_occupancy_fit": self.r2_occupancy_fit,
            "rmse_occupancy": self.rmse_occupancy,
            "n_points": self.n_points,
            "max_occupancy": self.max_occupancy,
            "oc50_exposure": self.oc50_exposure,
            "individual_parameters_supported": self.individual_parameters_supported,
            "recommended_reporting_language": self.recommended_reporting_language,
            "warnings": list(self.warnings),
        }
        return _sanitize_json_value(d, strict_json=strict_json)

    def to_json(self, indent: Optional[int] = None) -> str:
        return json.dumps(self.to_dict(strict_json=True), indent=indent, allow_nan=False)

    def __getitem__(self, key: str) -> Any:
        return self.to_dict(strict_json=True)[key]

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self.to_dict(strict_json=True)

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict(strict_json=True).get(key, default)

    def keys(self) -> Any:
        return self.to_dict(strict_json=True).keys()

    def __iter__(self) -> Iterator[str]:
        return iter(self.to_dict(strict_json=True))


@dataclass
class KineticGuardReport:
    """Complete decision-ready report returned by KineticGuard curve analysis."""

    status: StatusLabel
    status_rationale: List[str]
    ranking_confidence: RankingConfidence
    ranking_confidence_rationale: str
    recommended_reporting_language: str

    estimates: Dict[str, ParameterEstimate]
    solver: SolverResult
    identifiability: IdentifiabilityDiagnostics
    model_selection: ModelSelectionGuardResult

    solver_warnings: List[str] = field(default_factory=list)
    model_selection_warnings: List[str] = field(default_factory=list)
    identifiability_warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self, strict_json: bool = True) -> Dict[str, Any]:
        payload = {
            "status": self.status.value,
            "status_rationale": list(self.status_rationale),
            "ranking_confidence": self.ranking_confidence.value,
            "ranking_confidence_rationale": self.ranking_confidence_rationale,
            "recommended_reporting_language": self.recommended_reporting_language,
            "estimates": {k: v.to_dict(strict_json=strict_json) for k, v in self.estimates.items()},
            "solver": self.solver.to_dict(strict_json=strict_json),
            "identifiability": self.identifiability.to_dict(strict_json=strict_json),
            "model_selection": self.model_selection.to_dict(strict_json=strict_json),
            "solver_warnings": list(self.solver_warnings),
            "model_selection_warnings": list(self.model_selection_warnings),
            "identifiability_warnings": list(self.identifiability_warnings),
            "metadata": dict(self.metadata),
        }
        return _sanitize_json_value(payload, strict_json=strict_json)

    def to_json(self, indent: Optional[int] = None) -> str:
        return json.dumps(self.to_dict(strict_json=True), indent=indent, allow_nan=False)
