"""
Module D: Sparse-Data Inversion (Single-Point & Diagonal dDRTC Inference).

Revision v0.1.1.dev0 fixes:
  - C-BUG-05 / D-01 / B-08: `fit_ddrtc_diagonal` validates finite inputs, rejects
    degenerate curves (all-zero, all-negative, all-saturated, decreasing, R^2 <= 0,
    or box-bound-clamped) instead of falsely certifying COMPOSITE_ONLY, warns on
    max_occupancy < 0.80 and precision-only pairs-bootstrap under-coverage, and
    returns a typed `DDRTCReport` dataclass (dict-compatible).
  - C-BUG-06: Fixed-point k_inact priors (log10_sd == 0) are capped at BOUND_ONLY
    rather than receiving INDIVIDUAL_PARAMETERS_WEAKLY_IDENTIFIED.
  - C-BUG-09: Left-censored occ <= 0 reports prob_nonpositive_KI = 0.0 (not 1.0);
    right-censored floor `occ_detection_ceiling` is an explicit documented parameter;
    prob_nonpos_total gating is unified consistently across decision branches.
  - C-BUG-10 / D-02: Defensive validation for occupancy_sd, n_mc, ci_level, and
    non-empty conc_unit/time_unit strings.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence

import numpy as np
from scipy.optimize import least_squares

from .semantics import (
    DDRTCReport,
    ParameterEstimate,
    ParameterKind,
    RankingConfidence,
    SparseInversionResult,
    StatusLabel,
)
from .solver import occupancy_to_kobs


def _validate_unit_label(label: str, name: str) -> str:
    if not isinstance(label, str) or not label.strip():
        raise ValueError(f"{name} must be a non-empty string (e.g., 'M', 'uM', 's', 'h').")
    return label.strip()


def invert_single_point(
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
    """
    Invert a single-point covalent occupancy measurement into:
      - Composite apparent efficiency k_obs / [I] (always a lower bound on k_inact / K_I)
      - Model-derived apparent K_I conditioned on an explicit k_inact prior
      - Exact incompatibility probability P(K_I <= 0)
      - Conservative one-sided bounds when point estimation is unsupported

    Note: `conc_unit` and `time_unit` are pure metadata labels with NO automatic
    unit conversion; caller must supply `concentration`, `incubation_time`, and
    `kinact_prior_*` in mutually consistent units.
    """
    conc_unit = _validate_unit_label(conc_unit, "conc_unit")
    time_unit = _validate_unit_label(time_unit, "time_unit")
    if concentration <= 0.0 or not math.isfinite(concentration):
        raise ValueError("concentration must be strictly positive and finite.")
    if incubation_time <= 0.0 or not math.isfinite(incubation_time):
        raise ValueError("incubation_time must be strictly positive and finite.")
    if not math.isfinite(occupancy):
        raise ValueError("occupancy must be finite.")
    if not (isinstance(occupancy_sd, (int, float)) and math.isfinite(occupancy_sd) and occupancy_sd >= 0.0):
        raise ValueError("occupancy_sd must be a non-negative finite number.")
    if not (isinstance(occ_detection_ceiling, (int, float)) and 0.5 < occ_detection_ceiling < 1.0):
        raise ValueError("occ_detection_ceiling must be strictly between 0.5 and 1.0.")
    if not (isinstance(ci_level, (int, float)) and math.isfinite(ci_level) and 0.0 < ci_level < 1.0):
        raise ValueError("ci_level must be a finite number strictly between 0 and 1.")
    if not isinstance(n_mc, (int, np.integer)) or int(n_mc) < 1:
        raise ValueError("n_mc must be a positive integer (>= 1).")
    if (kinact_prior_samples is None) == (kinact_prior_median is None):
        raise ValueError("Specify exactly one of kinact_prior_samples or kinact_prior_median.")

    n_mc_int = int(n_mc)
    rng = np.random.default_rng(seed)
    warnings_list: List[str] = []
    rationale: List[str] = []

    rate_unit = f"{time_unit}^-1"
    eff_unit = f"{conc_unit}^-1 {time_unit}^-1"

    # Build prior draw vector for k_inact (strictly positive)
    if kinact_prior_samples is not None:
        raw_s = np.asarray(kinact_prior_samples, dtype=float)
        raw_s = raw_s[np.isfinite(raw_s) & (raw_s > 0.0)]
        if raw_s.size == 0:
            raise ValueError("kinact_prior_samples must contain at least one positive finite value.")
        k_draws = rng.choice(raw_s, size=n_mc_int, replace=True)
        is_fixed_prior = bool(raw_s.size == 1 or float(np.std(raw_s)) == 0.0)
        prior_summary = {
            "type": "empirical_samples",
            "n_source_samples": int(raw_s.size),
            "median": float(np.median(raw_s)),
            "p05": float(np.quantile(raw_s, 0.05)),
            "p95": float(np.quantile(raw_s, 0.95)),
            "log10_sd": float(np.std(np.log10(raw_s), ddof=1)) if raw_s.size > 1 else 0.0,
            "is_fixed_point_prior": is_fixed_prior,
        }
        if is_fixed_prior:
            warnings_list.append(
                "Degenerate zero-variance empirical k_inact prior; capped at BOUND_ONLY."
            )
    else:
        assert kinact_prior_median is not None
        if kinact_prior_median <= 0.0 or not math.isfinite(kinact_prior_median):
            raise ValueError("kinact_prior_median must be strictly positive and finite.")
        if not math.isfinite(kinact_prior_log10_sd) or kinact_prior_log10_sd < 0.0:
            raise ValueError("kinact_prior_log10_sd must be non-negative and finite.")
        if kinact_prior_log10_sd == 0.0:
            k_draws = np.full(n_mc_int, float(kinact_prior_median), dtype=float)
            warnings_list.append(
                "Fixed-point k_inact prior (log10_sd = 0) ignores between-target and between-compound "
                "k_inact heterogeneity; resulting K_I intervals underestimate true epistemic uncertainty and are capped at BOUND_ONLY."
            )
        else:
            log10_draws = math.log10(kinact_prior_median) + rng.normal(0.0, kinact_prior_log10_sd, size=n_mc_int)
            k_draws = 10.0 ** log10_draws
        prior_summary = {
            "type": "lognormal" if kinact_prior_log10_sd > 0.0 else "fixed_point",
            "median": float(kinact_prior_median),
            "p05": float(np.quantile(k_draws, 0.05)),
            "p95": float(np.quantile(k_draws, 0.95)),
            "log10_sd": float(kinact_prior_log10_sd),
            "is_fixed_point_prior": bool(kinact_prior_log10_sd == 0.0),
        }

    # Evaluate point occupancy censoring
    kobs_arr, cens_low_arr, cens_high_arr = occupancy_to_kobs(occupancy, incubation_time)
    is_cens_low = bool(cens_low_arr)
    is_cens_high = bool(cens_high_arr)
    kobs_pt: Optional[float] = None if (is_cens_low or is_cens_high) else float(kobs_arr)

    if is_cens_low:
        warnings_list.append(
            f"Observed occupancy ({occupancy:.4f}) <= 0 (left-censored); cannot invert to finite positive K_I (K_I -> +inf)."
        )
    if is_cens_high:
        warnings_list.append(
            f"Observed occupancy ({occupancy:.4f}) >= 1 (right-censored / complete modification); "
            f"k_obs is unbounded above and lower bound uses explicit occ_detection_ceiling={occ_detection_ceiling:.3f}."
        )

    # Propagate measurement noise on occupancy
    if occupancy_sd > 0.0:
        occ_draws = occupancy + rng.normal(0.0, occupancy_sd, size=n_mc_int)
    else:
        occ_draws = np.full(n_mc_int, float(occupancy), dtype=float)

    valid_occ = (occ_draws > 0.0) & (occ_draws < 1.0 - 1e-12)
    prob_incompat_occ = float(1.0 - np.mean(valid_occ))

    kobs_draws = np.full(n_mc_int, np.nan, dtype=float)
    kobs_draws[valid_occ] = -np.log(1.0 - occ_draws[valid_occ]) / incubation_time
    eff_draws = kobs_draws[valid_occ] / concentration

    # Compute K_I draws ONLY where occ is valid (never replace K_I <= 0 with positive numbers!)
    KI_draws_all = np.full(n_mc_int, np.nan, dtype=float)
    KI_draws_all[valid_occ] = concentration * (k_draws[valid_occ] / kobs_draws[valid_occ] - 1.0)
    finite_mask = np.isfinite(KI_draws_all)
    right_cens_count = int(np.sum(occ_draws >= 1.0 - 1e-12))
    if np.any(finite_mask):
        nonpos_mask = finite_mask & (KI_draws_all <= 0.0)
        pos_mask = finite_mask & (KI_draws_all > 0.0)
        prob_nonpos_total = float(min(1.0, (int(np.sum(nonpos_mask)) + right_cens_count) / float(n_mc_int)))
    else:
        pos_mask = np.zeros(n_mc_int, dtype=bool)
        # Fixes C-BUG-09: left-censored occ <= 0 corresponds to k_obs = 0 (K_I -> +inf), NOT K_I <= 0!
        prob_nonpos_total = 1.0 if is_cens_high else 0.0

    alpha = 1.0 - ci_level

    # Composite efficiency estimate (always lower bound on true k_inact / K_I)
    if kobs_pt is not None and kobs_pt > 0.0:
        eff_pt = kobs_pt / concentration
        if eff_draws.size >= 50:
            e_lo, e_hi = np.quantile(eff_draws, [alpha / 2.0, 1.0 - alpha / 2.0])
            eff_ci = (float(e_lo), float(e_hi))
        else:
            eff_ci = (None, None)
        comp_est = ParameterEstimate(
            name="kinact_over_KI_apparent",
            kind=ParameterKind.COMPOSITE_EFFICIENCY,
            unit=eff_unit,
            value=float(eff_pt),
            ci_low=eff_ci[0],
            ci_high=eff_ci[1],
            ci_level=ci_level,
            ci_method="mc_occupancy_propagation" if occupancy_sd > 0 else "point_exact",
            bound_type="lower",
            bound_value=float(eff_pt),
            is_identifiable=True,
            note="Exact lower bound on true k_inact/K_I; equals k_inact/K_I only when [I] << K_I.",
        )
    elif is_cens_low:
        ub_val = None
        if occupancy_sd > 0.0:
            occ_ub = min(0.99, max(0.0, occupancy) + 1.645 * occupancy_sd)
            if occ_ub > 0.0:
                ub_val = float(-math.log(1.0 - occ_ub) / (incubation_time * concentration))
        comp_est = ParameterEstimate(
            name="kinact_over_KI_apparent",
            kind=ParameterKind.COMPOSITE_EFFICIENCY,
            unit=eff_unit,
            value=None,
            bound_type="upper" if ub_val is not None else None,
            bound_value=ub_val,
            is_identifiable=False,
            note="Left-censored occupancy (<= 0); only an upper bound on k_inact/K_I is defensible.",
        )
    else:
        # Right-censored occ >= 1 using explicit documented occ_detection_ceiling (fixes C-BUG-09)
        occ_floor = min(occ_detection_ceiling, max(0.90, 1.0 - 2.0 * occupancy_sd)) if occupancy_sd > 0.0 else occ_detection_ceiling
        lb_val = float(-math.log(1.0 - occ_floor) / (incubation_time * concentration))
        comp_est = ParameterEstimate(
            name="kinact_over_KI_apparent",
            kind=ParameterKind.COMPOSITE_EFFICIENCY,
            unit=eff_unit,
            value=None,
            bound_type="lower",
            bound_value=lb_val,
            is_identifiable=False,
            note=(
                f"Right-censored occupancy (>= 1); lower bound on k_inact/K_I calculated at "
                f"explicit occ_detection_ceiling={occ_floor:.3f}."
            ),
        )

    KI_pos = KI_draws_all[pos_mask]
    KI_lb_cons: Optional[float] = None
    KI_ub_cons: Optional[float] = None

    if KI_pos.size >= 50:
        ki_med = float(np.median(KI_pos))
        q_lo, q_hi = np.quantile(KI_pos, [alpha / 2.0, 1.0 - alpha / 2.0])
        ki_lo, ki_hi = float(q_lo), float(q_hi)
        KI_lb_cons = ki_lo
        KI_ub_cons = ki_hi
        fold_width = float(ki_hi / max(ki_lo, 1e-300))
    else:
        ki_med = None
        ki_lo = ki_hi = None
        fold_width = math.inf

    # Decision classification (unified prob_nonpos_total & fixed-point prior cap; fixes C-BUG-06 & C-BUG-09)
    if is_cens_low:
        status = StatusLabel.NOT_IDENTIFIABLE
        rationale.append("Left-censored occupancy (<= 0); no positive covalent modification detected.")
        rank_conf = RankingConfidence.UNRELIABLE
        rec_lang = (
            "No quantifiable covalent modification was observed (occupancy <= 0); "
            "neither individual kinetic parameters nor positive composite efficiency can be reported."
        )
        ki_est = ParameterEstimate(
            name="KI_model_derived",
            kind=ParameterKind.APPARENT_MODEL_DERIVED,
            unit=conc_unit,
            value=None,
            is_identifiable=False,
            note="Not identifiable from left-censored single-point occupancy.",
        )
    elif is_cens_high or (prob_nonpos_total >= 0.50):
        status = StatusLabel.NOT_IDENTIFIABLE if is_cens_high else StatusLabel.BOUND_ONLY
        rationale.append(
            f"Prior-observation incompatibility: P(K_I <= 0) = {prob_nonpos_total:.3f} "
            f"(observed k_obs meets or exceeds assumed k_inact prior)."
        )
        warnings_list.append(
            f"High nonpositive K_I probability ({prob_nonpos_total * 100:.1f}%); "
            "invalid negative K_I draws were NOT clamped to positive values."
        )
        rank_conf = RankingConfidence.LOW
        rec_lang = (
            f"Single-point inversion is incompatible with the assumed k_inact prior "
            f"(P(K_I <= 0) = {prob_nonpos_total * 100:.1f}%); do NOT report a point K_I estimate. "
            f"Report only the lower bound on composite k_inact/K_I >= {comp_est.bound_value:.3e} {eff_unit}"
            + (f" (assuming occ_detection_ceiling={occ_detection_ceiling:.3f})." if is_cens_high else ".")
            if comp_est.bound_value is not None
            else "Single-point observation is right-censored or prior-incompatible; do not report point K_I."
        )
        ki_est = ParameterEstimate(
            name="KI_model_derived",
            kind=ParameterKind.APPARENT_MODEL_DERIVED,
            unit=conc_unit,
            value=None,
            bound_type="upper" if KI_ub_cons is not None else None,
            bound_value=KI_ub_cons,
            is_identifiable=False,
            note=f"Prior-incompatible single-point inversion (P(K_I <= 0) = {prob_nonpos_total:.3f}); point value suppressed.",
        )
    elif occupancy < 0.20:
        status = StatusLabel.COMPOSITE_ONLY
        rationale.append(
            f"Low occupancy ({occupancy * 100:.1f}% < 20%): response lies in the linear regime where "
            "composite k_inact/K_I is informative, whereas single-point K_I scales 1:1 with the assumed k_inact prior."
        )
        rank_conf = RankingConfidence.MODERATE if (occupancy_sd == 0 or occupancy / max(occupancy_sd, 1e-12) >= 3.0) else RankingConfidence.LOW
        rec_lang = (
            f"Report composite apparent efficiency k_inact/K_I >= {comp_est.value:.3e} {eff_unit} "
            f"(linear low-occupancy regime, occ = {occupancy * 100:.1f}%). Do not report model-derived K_I "
            "as an experimentally resolved binding affinity."
        )
        ki_est = ParameterEstimate(
            name="KI_model_derived",
            kind=ParameterKind.APPARENT_MODEL_DERIVED,
            unit=conc_unit,
            value=ki_med,
            ci_low=ki_lo,
            ci_high=ki_hi,
            ci_level=ci_level,
            ci_method="conditional_prior_mc",
            bound_type="lower" if KI_lb_cons is not None else None,
            bound_value=KI_lb_cons,
            is_identifiable=False,
            note="Prior-dependent apparent K_I only; scales linearly with assumed k_inact prior.",
        )
    elif prior_summary["is_fixed_point_prior"] or prob_nonpos_total >= 0.05 or fold_width > 10.0:
        # Fixes C-BUG-06: fixed-point k_inact priors (log10_sd == 0) cannot earn WEAKLY_IDENTIFIED
        status = StatusLabel.BOUND_ONLY
        if prior_summary["is_fixed_point_prior"]:
            rationale.append(
                "Zero-variance fixed-point k_inact prior omits cross-target/cross-compound reactivity uncertainty; "
                "downgraded to BOUND_ONLY so conditional intervals are not mistaken for calibrated uncertainty."
            )
        else:
            rationale.append(
                f"Single-point inversion carries substantial prior/noise uncertainty "
                f"(P(K_I <= 0) = {prob_nonpos_total * 100:.1f}%, conditional {int(ci_level*100)}% CrI span = {fold_width:.1f}x)."
            )
        rank_conf = RankingConfidence.LOW if (prior_summary["is_fixed_point_prior"] or prob_nonpos_total >= 0.20) else RankingConfidence.MODERATE
        rec_lang = (
            f"Single-point data with an external k_inact prior yield only a conditional uncertainty bound "
            f"(P(K_I <= 0) = {prob_nonpos_total * 100:.1f}%; conditional {int(ci_level*100)}% CrI = "
            f"[{ki_lo:.3e}, {ki_hi:.3e}] {conc_unit}) alongside composite lower bound "
            f"k_inact/K_I >= {comp_est.value:.3e} {eff_unit}."
            if (ki_lo is not None and ki_hi is not None and comp_est.value is not None)
            else "Report only conservative parameter bounds; single-point K_I is not reliably resolved."
        )
        ki_est = ParameterEstimate(
            name="KI_model_derived",
            kind=ParameterKind.APPARENT_MODEL_DERIVED,
            unit=conc_unit,
            value=ki_med,
            ci_low=ki_lo,
            ci_high=ki_hi,
            ci_level=ci_level,
            ci_method="conditional_prior_mc",
            bound_type="lower" if KI_lb_cons is not None else None,
            bound_value=KI_lb_cons,
            is_identifiable=False,
            note="Conditional on assumed k_inact prior; not independently identified.",
        )
    else:
        status = StatusLabel.INDIVIDUAL_PARAMETERS_WEAKLY_IDENTIFIED
        rationale.append(
            f"Single-point measurement at moderate/high occupancy ({occupancy * 100:.1f}%) with calibrated "
            f"in-domain k_inact prior yields conditional {int(ci_level*100)}% CrI span = {fold_width:.2f}x "
            f"and P(K_I <= 0) = {prob_nonpos_total * 100:.1f}%. Strictly prior-conditioned (not independently identified)."
        )
        rank_conf = RankingConfidence.MODERATE
        rec_lang = (
            f"Conditioned on the specified k_inact prior (median {prior_summary['median']:.3e} {rate_unit}), "
            f"apparent model-derived K_I = {ki_med:.3e} {conc_unit} ({int(ci_level*100)}% CrI: "
            f"[{ki_lo:.3e}, {ki_hi:.3e}] {conc_unit}; P(K_I <= 0) = {prob_nonpos_total * 100:.1f}%), "
            f"with composite lower bound k_inact/K_I >= {comp_est.value:.3e} {eff_unit}. "
            "Must be reported as prior-conditioned apparent K_I, not independently measured K_I or K_D."
        )
        ki_est = ParameterEstimate(
            name="KI_model_derived",
            kind=ParameterKind.APPARENT_MODEL_DERIVED,
            unit=conc_unit,
            value=ki_med,
            ci_low=ki_lo,
            ci_high=ki_hi,
            ci_level=ci_level,
            ci_method="conditional_prior_mc",
            is_identifiable=False,
            note="Prior-conditioned apparent K_I from single-point inversion; valid only if k_inact prior holds.",
        )

    return SparseInversionResult(
        concentration=float(concentration),
        incubation_time=float(incubation_time),
        occupancy_observed=float(occupancy),
        is_censored_low=is_cens_low,
        is_censored_high=is_cens_high,
        k_obs_estimate=kobs_pt,
        composite_efficiency=comp_est,
        KI_inferred=ki_est,
        kinact_prior_summary=prior_summary,
        prob_nonpositive_KI=float(prob_nonpos_total),
        prob_incompatible_occupancy=float(prob_incompat_occ),
        KI_lower_bound_conservative=KI_lb_cons,
        KI_upper_bound_conservative=KI_ub_cons,
        status=status,
        status_rationale=rationale,
        ranking_confidence=rank_conf,
        recommended_reporting_language=rec_lang,
        warnings=warnings_list,
    )


def fit_ddrtc_diagonal(
    concentrations: Sequence[float],
    times: Sequence[float],
    occupancies: Sequence[float],
    conc_unit: str = "M",
    time_unit: str = "s",
    ci_level: float = 0.90,
    n_bootstrap: int = 400,
    occ_detection_ceiling: float = 0.98,
    seed: int = 20261225,
) -> DDRTCReport:
    """
    Fit composite covalent efficiency (k_inact / K_I) from a diagonal Dose-Response
    Time-Course (dDRTC) experiment using a 1-parameter pseudo-first-order exponential:
        occ(c_i, t_i) = 1 - exp(-e_comp * (c_i * t_i))

    Note: Differs from Jeon et al. (2025)'s 4PL OC_50 estimator + KinTek [P]=0.8 uM ODE
    check by fixing Hill slope = 1 and assuming excess ligand ([I] >> [E]_0).
    Pairs bootstrap intervals capture random sampling variability only and do not
    measure systematic curvature bias when [I] approaches K_I.
    """
    conc_unit = _validate_unit_label(conc_unit, "conc_unit")
    time_unit = _validate_unit_label(time_unit, "time_unit")
    if not (isinstance(ci_level, (int, float)) and math.isfinite(ci_level) and 0.0 < ci_level < 1.0):
        raise ValueError("ci_level must be a finite number strictly between 0 and 1.")
    if not isinstance(n_bootstrap, (int, np.integer)) or int(n_bootstrap) < 0:
        raise ValueError("n_bootstrap must be a non-negative integer.")
    if not (isinstance(occ_detection_ceiling, (int, float)) and 0.5 < occ_detection_ceiling < 1.0):
        raise ValueError("occ_detection_ceiling must be strictly between 0.5 and 1.0.")

    c_arr = np.asarray(concentrations, dtype=float)
    t_arr = np.asarray(times, dtype=float)
    occ_arr = np.asarray(occupancies, dtype=float)
    if not (c_arr.shape == t_arr.shape == occ_arr.shape) or c_arr.ndim != 1 or c_arr.size < 2:
        raise ValueError("concentrations, times, and occupancies must be 1D arrays of identical length >= 2.")
    if np.any(~np.isfinite(c_arr)) or np.any(~np.isfinite(t_arr)) or np.any(~np.isfinite(occ_arr)):
        raise ValueError("concentrations, times, and occupancies must contain only finite numeric values.")
    if np.any(c_arr <= 0.0) or np.any(t_arr <= 0.0):
        raise ValueError("concentrations and times must be strictly positive.")

    eff_unit = f"{conc_unit}^-1 {time_unit}^-1"
    exposure = c_arr * t_arr
    max_occ = float(np.max(occ_arr))
    min_occ = float(np.min(occ_arr))
    warnings_list: List[str] = []

    # Guard 1: All non-positive signal (inactive / zero occupancy; fixes C-BUG-05)
    if max_occ <= 0.0:
        warnings_list.append("All observed dDRTC occupancies are <= 0; no covalent modification detected.")
        est = ParameterEstimate(
            name="kinact_over_KI_ddrtc",
            kind=ParameterKind.COMPOSITE_EFFICIENCY,
            unit=eff_unit,
            value=None,
            is_identifiable=False,
            note="No positive occupancy observed across dDRTC exposure series.",
        )
        return DDRTCReport(
            status=StatusLabel.NOT_IDENTIFIABLE,
            composite_efficiency=est,
            r2_occupancy_fit=None,
            rmse_occupancy=float(math.sqrt(float(np.mean(occ_arr ** 2)))),
            n_points=int(c_arr.size),
            max_occupancy=max_occ,
            oc50_exposure=None,
            individual_parameters_supported=False,
            recommended_reporting_language=(
                "No positive covalent occupancy was observed across the diagonal dDRTC series; "
                "composite k_inact/K_I is not identifiable."
            ),
            warnings=warnings_list,
        )

    # Guard 2: Completely saturated series (all occ >= 1; fixes C-BUG-05)
    if min_occ >= 1.0 - 1e-9:
        min_exp = float(np.min(exposure))
        lb_eff = float(-math.log(1.0 - occ_detection_ceiling) / min_exp)
        warnings_list.append(
            f"All dDRTC occupancies are completely saturated (>= 1.0); only a lower bound on "
            f"k_inact/K_I >= {lb_eff:.3e} {eff_unit} (at occ_detection_ceiling={occ_detection_ceiling:.3f}) is defensible."
        )
        est = ParameterEstimate(
            name="kinact_over_KI_ddrtc",
            kind=ParameterKind.COMPOSITE_EFFICIENCY,
            unit=eff_unit,
            value=None,
            bound_type="lower",
            bound_value=lb_eff,
            is_identifiable=False,
            note=(
                f"Complete saturation across all dDRTC exposures; lower bound computed at "
                f"occ_detection_ceiling={occ_detection_ceiling:.3f}."
            ),
        )
        return DDRTCReport(
            status=StatusLabel.BOUND_ONLY,
            composite_efficiency=est,
            r2_occupancy_fit=None,
            rmse_occupancy=0.0,
            n_points=int(c_arr.size),
            max_occupancy=max_occ,
            oc50_exposure=None,
            individual_parameters_supported=False,
            recommended_reporting_language=(
                f"All dDRTC observations are saturated (occ >= 1.0); report only the lower bound "
                f"k_inact/K_I >= {lb_eff:.3e} {eff_unit} (occ_detection_ceiling={occ_detection_ceiling:.3f}) "
                "and re-assay at shorter exposures."
            ),
            warnings=warnings_list,
        )

    exp_scale = float(np.exp(np.mean(np.log(exposure))))
    et = exposure / exp_scale

    def res_fn(theta: np.ndarray) -> np.ndarray:
        rate_scaled = math.exp(float(theta[0]))
        pred = 1.0 - np.exp(-rate_scaled * et)
        return pred - occ_arr

    best_opt = None
    for x0 in (-6.0, -3.0, -1.0, 0.0, 1.0, 3.0, 6.0):
        opt = least_squares(res_fn, x0=np.array([x0]), bounds=([-20.0], [20.0]), ftol=1e-13, xtol=1e-13, gtol=1e-13)
        if best_opt is None or opt.cost < best_opt.cost:
            best_opt = opt

    assert best_opt is not None
    theta_hat = float(best_opt.x[0])
    e_hat = math.exp(theta_hat) / exp_scale
    pred_hat = 1.0 - np.exp(-e_hat * exposure)
    resid = occ_arr - pred_hat
    rss = float(np.sum(resid ** 2))
    tss = float(np.sum((occ_arr - np.mean(occ_arr)) ** 2))
    r2: Optional[float] = float(1.0 - rss / tss) if tss > 1e-30 else None
    rmse = float(math.sqrt(rss / float(c_arr.size)))

    # Guard 3: Non-monotone / negative R^2 / box-bound-clamped failure (fixes C-BUG-05)
    hit_bound = abs(theta_hat) >= 19.5
    bad_fit = (r2 is not None and r2 <= 0.0)
    if hit_bound or bad_fit or (not best_opt.success):
        reason_bits = []
        if hit_bound:
            reason_bits.append(f"parameter hit optimization bound (theta={theta_hat:.2f})")
        if bad_fit:
            reason_bits.append(f"non-positive R^2={r2:.3f} (decreasing or flat non-exponential profile)")
        if not best_opt.success:
            reason_bits.append("optimizer failed to converge")
        msg = "dDRTC 1-parameter exponential model failed quality gate: " + "; ".join(reason_bits) + "."
        warnings_list.append(msg)
        est = ParameterEstimate(
            name="kinact_over_KI_ddrtc",
            kind=ParameterKind.COMPOSITE_EFFICIENCY,
            unit=eff_unit,
            value=None,
            is_identifiable=False,
            note=msg,
        )
        return DDRTCReport(
            status=StatusLabel.NOT_IDENTIFIABLE,
            composite_efficiency=est,
            r2_occupancy_fit=r2,
            rmse_occupancy=rmse,
            n_points=int(c_arr.size),
            max_occupancy=max_occ,
            oc50_exposure=None,
            individual_parameters_supported=False,
            recommended_reporting_language=(
                "Diagonal dDRTC occupancy profile does not support an increasing exponential modification fit "
                f"({'; '.join(reason_bits)}); composite k_inact/K_I is NOT_IDENTIFIABLE."
            ),
            warnings=warnings_list,
        )

    if max_occ < 0.80:
        warnings_list.append(
            f"Maximum observed occupancy ({max_occ * 100:.1f}%) is below Jeon et al. (2025)'s 80% complete-curve QC heuristic."
        )

    # Pairs bootstrap (precision only; note B-08 caveat)
    rng = np.random.default_rng(seed)
    e_boot: List[float] = []
    if int(n_bootstrap) > 0 and c_arr.size >= 3:
        for _ in range(int(n_bootstrap)):
            idx = rng.integers(0, c_arr.size, size=c_arr.size)
            et_b = et[idx]
            occ_b = occ_arr[idx]
            opt_b = least_squares(
                lambda th: (1.0 - np.exp(-math.exp(float(th[0])) * et_b)) - occ_b,
                x0=best_opt.x.copy(),
                bounds=([-20.0], [20.0]),
                ftol=1e-10,
                xtol=1e-10,
                gtol=1e-10,
            )
            e_boot.append(math.exp(float(opt_b.x[0])) / exp_scale)

    alpha = 1.0 - ci_level
    ci_lo = float(np.quantile(e_boot, alpha / 2.0)) if len(e_boot) >= 20 else None
    ci_hi = float(np.quantile(e_boot, 1.0 - alpha / 2.0)) if len(e_boot) >= 20 else None
    if ci_lo is not None and c_arr.size <= 10:
        warnings_list.append(
            f"Sparse {c_arr.size}-point pairs bootstrap reflects random sampling precision only (may under-cover "
            "nominal coverage and cannot detect curvature bias when [I] approaches K_I)."
        )

    est = ParameterEstimate(
        name="kinact_over_KI_ddrtc",
        kind=ParameterKind.COMPOSITE_EFFICIENCY,
        unit=eff_unit,
        value=float(e_hat),
        ci_low=ci_lo,
        ci_high=ci_hi,
        ci_level=ci_level,
        ci_method="pairs_bootstrap" if ci_lo is not None else "point_only",
        is_identifiable=True,
        note=(
            "Composite second-order covalent efficiency from 1D diagonal dDRTC 1-parameter exponential fit. "
            "Valid in the unsaturated excess-ligand regime ([I] << K_I, [I] >> [E]_0); does NOT separately "
            "identify k_inact or K_I. Pairs bootstrap reflects sampling precision only."
        ),
    )

    r2_txt = f"{r2:.4f}" if r2 is not None else "N/A"
    return DDRTCReport(
        status=StatusLabel.COMPOSITE_ONLY,
        composite_efficiency=est,
        r2_occupancy_fit=r2,
        rmse_occupancy=rmse,
        n_points=int(c_arr.size),
        max_occupancy=max_occ,
        oc50_exposure=float(math.log(2.0) / e_hat) if e_hat > 0 else None,
        individual_parameters_supported=False,
        recommended_reporting_language=(
            f"Report composite covalent modification efficiency k_inact/K_I = {e_hat:.3e} {eff_unit} "
            f"(dDRTC 1D exposure fit, R^2 = {r2_txt}). Do NOT decompose diagonal dDRTC data into "
            "individual k_inact or kinetic K_I estimates."
        ),
        warnings=warnings_list,
    )
