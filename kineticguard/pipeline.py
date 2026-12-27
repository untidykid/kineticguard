"""
High-level KineticGuard analysis pipelines combining Modules A through E.

Revision v0.1.1.dev0 fixes:
  - B-06 / C-BUG-03: Validates biorep_ids length & non-None BEFORE censoring;
    when nested technical replicates are present, estimates raw ICC/n_eff first
    and then executes Modules A, B, C, and E on one unified BioRep-collapsed
    likelihood so point estimates always match reported profile CIs & F-tests.
  - C-BUG-09: Emits explicit warnings when occupancies contain right-censored
    (>= 1) excluded points or unphysical values (< -0.5 or > 1.5).
  - C-BUG-10 / D-02: Comprehensive upfront input validation for concentrations,
    occupancies, incubation_time, conc_unit/time_unit, noise_sd/cv, alpha_f_test,
    ci_level, and n_bootstrap.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .identifiability import compute_identifiability
from .model_selection import estimate_technical_icc, evaluate_model_selection
from .reporting import classify_and_report
from .semantics import DDRTCReport, KineticGuardReport, SparseInversionResult
from .solver import fit_nested_models, occupancy_to_kobs, validate_and_collapse_bioreps
from .sparse_inversion import fit_ddrtc_diagonal, invert_single_point


def analyze_curve(
    concentrations: Sequence[float],
    k_obs: Optional[Sequence[float]] = None,
    occupancies: Optional[Sequence[float]] = None,
    incubation_time: Optional[float | Sequence[float]] = None,
    biorep_ids: Optional[Sequence[Any]] = None,
    conc_unit: str = "M",
    time_unit: str = "s",
    noise_sd: Optional[float] = None,
    noise_cv: Optional[float] = None,
    alpha_f_test: float = 0.05,
    ci_level: float = 0.90,
    n_bootstrap: int = 200,
    seed: int = 20261225,
    metadata: Optional[Dict[str, Any]] = None,
) -> KineticGuardReport:
    """
    Run the complete KineticGuard pipeline (Modules A -> B -> C -> E) on a
    multi-point or sparse two-point covalent kinetic dataset.

    Provide either `k_obs` directly, OR (`occupancies` and `incubation_time`).
    Note: `conc_unit` and `time_unit` are metadata labels with no automatic
    unit conversion; inputs must be supplied in mutually consistent units.
    """
    if not isinstance(conc_unit, str) or not conc_unit.strip():
        raise ValueError("conc_unit must be a non-empty string.")
    if not isinstance(time_unit, str) or not time_unit.strip():
        raise ValueError("time_unit must be a non-empty string.")
    conc_unit = conc_unit.strip()
    time_unit = time_unit.strip()

    if not (isinstance(alpha_f_test, (int, float)) and math.isfinite(alpha_f_test) and 0.0 < alpha_f_test < 1.0):
        raise ValueError("alpha_f_test must be a finite number strictly between 0 and 1.")
    if not (isinstance(ci_level, (int, float)) and math.isfinite(ci_level) and 0.0 < ci_level < 1.0):
        raise ValueError("ci_level must be a finite number strictly between 0 and 1.")
    if not isinstance(n_bootstrap, (int, np.integer)) or int(n_bootstrap) < 0:
        raise ValueError("n_bootstrap must be a non-negative integer.")
    if noise_sd is not None and (not math.isfinite(noise_sd) or noise_sd <= 0.0):
        raise ValueError("noise_sd must be strictly positive and finite when provided.")
    if noise_cv is not None and (not math.isfinite(noise_cv) or noise_cv <= 0.0):
        raise ValueError("noise_cv must be strictly positive and finite when provided.")

    c_arr = np.asarray(concentrations, dtype=float)
    if c_arr.ndim != 1 or c_arr.size == 0:
        raise ValueError("concentrations must be a non-empty 1D sequence.")
    if np.any(~np.isfinite(c_arr)) or np.any(c_arr <= 0.0):
        raise ValueError("All concentrations must be strictly positive and finite.")

    # Validate biorep_ids upfront before any censoring filter (fixes C-BUG-03)
    br_list: Optional[List[Any]] = None
    if biorep_ids is not None:
        br_list = list(biorep_ids)
        if len(br_list) != int(c_arr.size):
            raise ValueError(
                f"biorep_ids length ({len(br_list)}) must match concentrations length ({c_arr.size})."
            )
        if any(b is None for b in br_list):
            raise ValueError("biorep_ids cannot contain None entries; supply explicit biological replicate labels.")

    meta = dict(metadata) if metadata else {}
    input_warnings: List[str] = []
    max_occ: Optional[float] = None

    if k_obs is not None:
        y_arr = np.asarray(k_obs, dtype=float)
        if y_arr.shape != c_arr.shape:
            raise ValueError("concentrations and k_obs must have identical length.")
        if incubation_time is not None:
            t_chk = np.asarray(incubation_time, dtype=float)
            if np.any(~np.isfinite(t_chk)) or np.any(t_chk <= 0.0):
                raise ValueError("incubation_time must be strictly positive and finite when provided.")
        if occupancies is not None:
            occ_chk = np.asarray(occupancies, dtype=float)
            if occ_chk.shape != c_arr.shape:
                raise ValueError("occupancies length must match concentrations length.")
            if np.any(np.isfinite(occ_chk)):
                max_occ = float(np.nanmax(occ_chk))
    elif occupancies is not None and incubation_time is not None:
        occ_arr = np.asarray(occupancies, dtype=float)
        if occ_arr.shape != c_arr.shape:
            raise ValueError("concentrations and occupancies must be 1D arrays of identical length.")
        t_arr = np.asarray(incubation_time, dtype=float)
        if t_arr.ndim > 1 or (t_arr.ndim == 1 and t_arr.shape != c_arr.shape):
            raise ValueError("incubation_time must be a positive scalar or 1D array matching concentrations.")
        if np.any(~np.isfinite(t_arr)) or np.any(t_arr <= 0.0):
            raise ValueError("incubation_time must be strictly positive and finite.")
        if np.any(np.isfinite(occ_arr)):
            max_occ = float(np.nanmax(occ_arr))
        if np.any(occ_arr < -0.5) or np.any(occ_arr > 1.5):
            input_warnings.append(
                f"Unphysical occupancy values detected (range [{float(np.nanmin(occ_arr)):.3f}, "
                f"{float(np.nanmax(occ_arr)):.3f}] outside [-0.5, 1.5]); check input scaling (fractional 0..1 expected)."
            )
        y_raw, c_low, c_high = occupancy_to_kobs(occ_arr, incubation_time)
        n_low = int(np.sum(c_low))
        n_high = int(np.sum(c_high))
        meta["n_censored_low"] = n_low
        meta["n_censored_high"] = n_high
        if n_low > 0:
            input_warnings.append(
                f"{n_low} left-censored observation(s) (occupancy <= 0) were mapped to k_obs = 0.0."
            )
        valid = np.isfinite(y_raw)
        n_dropped = int(c_arr.size - int(np.sum(valid)))
        if int(np.sum(valid)) == 0:
            raise ValueError("All observations are right-censored (occupancy >= 1) or non-finite.")
        if n_dropped > 0:
            input_warnings.append(
                f"{n_dropped} right-censored or non-finite observation(s) (occupancy >= 1) were excluded before "
                "k_obs curve fitting; remaining lower-dose points may understate high-dose saturation."
            )
        c_arr = c_arr[valid]
        y_arr = y_raw[valid]
        if br_list is not None:
            br_list = [b for b, keep in zip(br_list, valid) if keep]
    else:
        raise ValueError("Supply either k_obs or (occupancies and incubation_time).")

    # Unified BioRep-collapsed likelihood when nested technical replicates exist (fixes B-06 / C-BUG-03)
    raw_n_total = int(c_arr.size)
    precomputed_icc_tuple = None
    if br_list is not None:
        icc_val, n_eff_val, n_indep_val = estimate_technical_icc(c_arr, y_arr, br_list)
        precomputed_icc_tuple = (icc_val, n_eff_val, n_indep_val)
        if n_indep_val < raw_n_total:
            c_fit, y_fit, _ = validate_and_collapse_bioreps(c_arr, y_arr, br_list)
            meta["biorep_collapsed_for_fitting"] = True
            meta["n_raw_injections"] = raw_n_total
            meta["n_biorep_cells"] = n_indep_val
        else:
            c_fit, y_fit = c_arr, y_arr
    else:
        c_fit, y_fit = c_arr, y_arr

    # Module A: Scaled multistart solver on unified likelihood
    solver_res = fit_nested_models(c_fit, y_fit)
    if input_warnings:
        solver_res.warnings.extend(input_warnings)
        meta["input_warnings"] = list(input_warnings)

    # Module B: Structural vs practical identifiability diagnostics on same unified likelihood
    ident_res = compute_identifiability(
        c_fit,
        y_fit,
        solver_res,
        biorep_ids=None,
        noise_sd=noise_sd,
        noise_cv=noise_cv,
        max_observed_occupancy=max_occ,
        ci_level=ci_level,
        n_bootstrap=n_bootstrap,
        seed=seed,
        raw_n_total=raw_n_total,
    )

    # Module C: Guarded model selection & replicate-hierarchy audit on same unified likelihood
    ms_res = evaluate_model_selection(
        c_fit,
        y_fit,
        solver_res,
        biorep_ids=None,
        alpha_f_test=alpha_f_test,
        use_biorep_level=True,
        raw_n_total=raw_n_total,
        precomputed_icc_tuple=precomputed_icc_tuple,
    )

    # Module E: Decision classification & reporting
    return classify_and_report(
        solver=solver_res,
        ident=ident_res,
        ms=ms_res,
        conc_unit=conc_unit,
        time_unit=time_unit,
        ci_level=ci_level,
        metadata=meta,
    )


def analyze_single_point(
    concentration: float,
    incubation_time: float,
    occupancy: float,
    kinact_prior_samples: Optional[Sequence[float]] = None,
    kinact_prior_median: Optional[float] = None,
    kinact_prior_log10_sd: float = 0.0,
    occupancy_sd: float = 0.0,
    occ_detection_ceiling: float = 0.98,
    conc_unit: str = "M",
    time_unit: str = "s",
    ci_level: float = 0.90,
    n_mc: int = 10000,
    seed: int = 20261225,
) -> SparseInversionResult:
    """Convenience wrapper for Module D single-point occupancy inversion."""
    return invert_single_point(
        concentration=concentration,
        incubation_time=incubation_time,
        occupancy=occupancy,
        kinact_prior_samples=kinact_prior_samples,
        kinact_prior_median=kinact_prior_median,
        kinact_prior_log10_sd=kinact_prior_log10_sd,
        occupancy_sd=occupancy_sd,
        occ_detection_ceiling=occ_detection_ceiling,
        conc_unit=conc_unit,
        time_unit=time_unit,
        ci_level=ci_level,
        n_mc=n_mc,
        seed=seed,
    )


__all__ = [
    "DDRTCReport",
    "analyze_curve",
    "analyze_single_point",
    "fit_ddrtc_diagonal",
]
