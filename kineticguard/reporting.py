"""
Module E: KineticGuard Reporting Engine and Identifiability Classification Rules.

Produces deterministic, auditable classifications into the six canonical status
labels:
  - INDIVIDUAL_PARAMETERS_SUPPORTED
  - INDIVIDUAL_PARAMETERS_WEAKLY_IDENTIFIED
  - COMPOSITE_ONLY
  - BOUND_ONLY
  - NOT_IDENTIFIABLE
  - NUMERICALLY_UNSTABLE

Every output explicitly separates kinetic K_I from thermodynamic K_D and
reversible K_i, reports exact uncertainty intervals or one-sided bounds,
propagates all solver/model-selection/identifiability warnings, grades ranking
confidence, and generates ready-to-quote scientific reporting language.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from .semantics import (
    IdentifiabilityDiagnostics,
    KineticGuardReport,
    ModelSelectionGuardResult,
    ParameterEstimate,
    ParameterKind,
    RankingConfidence,
    SolverResult,
    StatusLabel,
)


def classify_and_report(
    solver: SolverResult,
    ident: IdentifiabilityDiagnostics,
    ms: ModelSelectionGuardResult,
    conc_unit: str = "M",
    time_unit: str = "s",
    ci_level: float = 0.90,
    metadata: Optional[Dict[str, Any]] = None,
) -> KineticGuardReport:
    """
    Combine solver, identifiability, and model-selection diagnostics into a
    single decision-ready KineticGuardReport with explicit rationale.
    """
    rate_unit = f"{time_unit}^-1"
    eff_unit = f"{conc_unit}^-1 {time_unit}^-1"

    rationale: List[str] = []
    solver_warns = list(solver.warnings)
    ms_warns = list(ms.warnings)
    id_warns = list(ident.warnings)

    # Helper for best available interval on K_I, k_inact, and efficiency
    def _best_ci(
        prof: Optional[Tuple[Optional[float], Optional[float]]],
        boot: Optional[Tuple[float, float]],
    ) -> Tuple[Optional[float], Optional[float], str]:
        if prof is not None and prof[0] is not None and prof[1] is not None:
            return prof[0], prof[1], "profile_likelihood"
        if boot is not None:
            return boot[0], boot[1], "parametric_bootstrap"
        return None, None, "none"

    ki_lo, ki_hi, ki_ci_meth = _best_ci(ident.profile_KI_ci90, ident.bootstrap_KI_ci90)
    ka_lo, ka_hi, ka_ci_meth = _best_ci(ident.profile_kinact_ci90, ident.bootstrap_kinact_ci90)
    ef_lo, ef_hi = ident.bootstrap_eff_ci90 if ident.bootstrap_eff_ci90 is not None else (None, None)
    ef_ci_meth = "parametric_bootstrap" if ef_lo is not None else "none"

    # ------------------------------------------------------------------
    # Deterministic Classification Ladder (6 mutually exclusive labels)
    # ------------------------------------------------------------------
    status: StatusLabel
    rank_conf: RankingConfidence
    rank_reason: str

    # Rule 0: Structurally unidentifiable experimental design (<2 concentrations or zero signal)
    # takes precedence over multistart ridge spread (which is expected on a structurally flat ridge).
    if (not ident.structural_identifiable) or (solver.boundary_type == "zero_limit"):
        status = StatusLabel.NOT_IDENTIFIABLE
        rationale.append(ident.structural_reason)
        rank_conf = RankingConfidence.UNRELIABLE
        rank_reason = "Experimental design is structurally unidentifiable or exhibits zero kinetic signal."

    # Rule 1: Numerical instability overrides statistical interpretation on structurally identifiable designs
    elif (
        (not solver.converged)
        or (not solver.nested_optimality_satisfied)
        or ((not solver.is_boundary_regime) and solver.multistart_KI_fold_spread > 1.25)
        or ((not solver.is_boundary_regime) and solver.grad_norm_dimensionless > 1e-4)
    ):
        status = StatusLabel.NUMERICALLY_UNSTABLE
        if not solver.converged:
            rationale.append("Optimization failed to meet convergence criteria.")
        if not solver.nested_optimality_satisfied:
            rationale.append(
                f"Nested-model optimality violated: Hyp RSS ({solver.rss_hyp:.3e}) exceeds "
                f"min(Const, Lin) RSS ({min(solver.rss_const, solver.rss_lin):.3e})."
            )
        if not solver.is_boundary_regime and solver.multistart_KI_fold_spread > 1.25:
            rationale.append(
                f"Multistart K_I estimates diverged by {solver.multistart_KI_fold_spread:.2f}x (> 1.25x) "
                "across initializations (multimodal objective or unscaled flat ridge)."
            )
        if not solver.is_boundary_regime and solver.grad_norm_dimensionless > 1e-4:
            rationale.append(
                f"Dimensionless gradient norm ({solver.grad_norm_dimensionless:.2e}) exceeds stationary tolerance (1e-4)."
            )
        rank_conf = RankingConfidence.UNRELIABLE
        rank_reason = "Unconverged or initialization-dependent parameter estimates cannot reliably rank compounds."

    # Rule 2: Zero-signal / pure-noise dataset (Zero reduced model selected)
    elif ms.selected_model_guarded == "Zero":
        status = StatusLabel.NOT_IDENTIFIABLE
        rationale.append(
            "Observed inactivation rates are statistically indistinguishable from zero signal "
            "(reduced Zero model selected)."
        )
        rank_conf = RankingConfidence.UNRELIABLE
        rank_reason = "No identifiable kinetic signal above baseline noise."

    # Rule 3: Zero independent residual degrees of freedom without noise calibration (e.g. exact 2-point n=2)
    elif ms.has_zero_df_hyp and ident.crlb_rse_KI is None and ident.profile_KI_ci90 is None:
        status = StatusLabel.BOUND_ONLY
        rationale.append(
            f"Saturated fit with zero independent residual degrees of freedom (n_indep={ident.n_independent_obs}, "
            f"df={ident.residual_df_independent}) and no external noise calibration."
        )
        rationale.append(
            "Although two positive concentrations algebraically determine (k_inact, K_I) in the interior, "
            "residual variance sigma^2 is undefined and AIC/BIC/F-tests are invalid; report bounds or composite efficiency only."
        )
        rank_conf = RankingConfidence.LOW
        rank_reason = "Zero-df exact interpolation provides no noise calibration or curvature validation."

    # Rule 4: Linear / unsaturated composite-only regime
    elif (
        solver.boundary_type == "lin_limit"
        or ms.selected_model_guarded == "Lin"
        or (
            not ident.profile_KI_bounded_high
            and ident.profile_KI_bounded_low
            and (ident.estimated_cmax_over_KI is None or ident.estimated_cmax_over_KI < 0.5)
        )
    ):
        status = StatusLabel.COMPOSITE_ONLY
        if solver.boundary_type == "lin_limit":
            rationale.append(
                "Global optimum lies on the linear boundary (K_I -> infinity): k_obs increases linearly with concentration."
            )
        elif ms.selected_model_guarded == "Lin":
            p_txt = f"p={ms.f_pvalue:.3g}" if ms.f_pvalue is not None else "F-test N/A"
            rationale.append(
                f"Guarded model selection favors the 1-parameter linear model over hyperbolic saturation ({p_txt})."
            )
        else:
            rationale.append(
                "1D profile likelihood for K_I is unbounded above (no curvature saturation achieved at tested concentrations)."
            )
        rationale.append(
            "Only the composite second-order efficiency k_inact/K_I (and a lower bound on K_I, if bounded below) is defensible."
        )
        # Composite efficiency ranking is often HIGH/MODERATE even when K_I is unidentifiable!
        if ident.crlb_rse_eff is not None and ident.crlb_rse_eff <= 0.25:
            rank_conf = RankingConfidence.HIGH
            rank_reason = (
                f"Composite k_inact/K_I is precisely estimated (RSE={ident.crlb_rse_eff*100:.1f}%), supporting "
                "reliable ranking by k_inact/K_I even though individual k_inact and K_I are unidentifiable."
            )
        elif solver.eff_lin > 0.0 and (ident.crlb_rse_eff is None or ident.crlb_rse_eff <= 0.50):
            rank_conf = RankingConfidence.MODERATE
            rank_reason = "Composite k_inact/K_I ranking is moderately reliable; individual K_I ranking is unsupported."
        else:
            rank_conf = RankingConfidence.LOW
            rank_reason = "High measurement noise degrades even composite k_inact/K_I ranking precision."

    # Rule 5: Saturated constant-limit / upper-bound-only regime
    elif (
        solver.boundary_type == "const_limit"
        or ms.selected_model_guarded == "Const"
        or (not ident.profile_KI_bounded_low and ident.profile_KI_bounded_high)
    ):
        status = StatusLabel.BOUND_ONLY
        if solver.boundary_type == "const_limit":
            rationale.append(
                "Global optimum lies on the saturated constant boundary (K_I -> 0+): all tested concentrations exceed K_I."
            )
        elif ms.selected_model_guarded == "Const":
            p_txt = f"p={ms.f_pvalue:.3g}" if ms.f_pvalue is not None else "F-test N/A"
            rationale.append(
                f"Guarded model selection favors the 1-parameter constant asymptotic k_inact model ({p_txt}); "
                "concentrations do not probe the descending sub-K_I region."
            )
        else:
            rationale.append(
                "1D profile likelihood for K_I is unbounded below; only an upper bound on K_I and asymptotic k_inact are supported."
            )
        rank_conf = RankingConfidence.MODERATE
        rank_reason = (
            "Asymptotic k_inact ranking is informative, but kinetic K_I is bounded above only (cannot rank sub-c_min affinities)."
        )

    # Rule 6: Unbounded on BOTH sides (extreme noise or severe collinearity)
    elif (
        ident.profile_KI_ci90 is not None
        and (not ident.profile_KI_bounded_low)
        and (not ident.profile_KI_bounded_high)
    ):
        status = StatusLabel.NOT_IDENTIFIABLE
        rationale.append(
            "1D profile likelihood for K_I is unbounded on both sides at the requested confidence level "
            "(severe measurement noise or flat likelihood surface)."
        )
        rank_conf = RankingConfidence.UNRELIABLE
        rank_reason = "Both K_I bounds are infinite under profile likelihood; kinetic parameters cannot rank compounds."

    # Rule 7: Strictly supported individual kinetic parameters (k_inact and kinetic K_I)
    elif (
        ident.practical_identifiable
        and ident.residual_df_independent >= 1
        and ms.selected_model_guarded == "Hyp"
        and ident.profile_KI_bounded_low
        and ident.profile_KI_bounded_high
        and ident.profile_kinact_bounded_low
        and ident.profile_kinact_bounded_high
        and ident.condition_number <= 30.0
        and (ident.crlb_rse_KI is None or ident.crlb_rse_KI <= 0.60)
        and (ident.bootstrap_interior_fraction is None or ident.bootstrap_interior_fraction >= 0.85)
        and (ident.bootstrap_KI_fold_width is None or ident.bootstrap_KI_fold_width <= 6.0)
        and (ident.estimated_cmax_over_KI is not None and ident.estimated_cmax_over_KI >= 0.5)
    ):
        status = StatusLabel.INDIVIDUAL_PARAMETERS_SUPPORTED
        rationale.append(
            f"Nested F-test supports hyperbolic curvature over {ms.best_reduced_model} "
            f"(F={ms.f_stat:.2f}, df=({ms.f_df1},{ms.f_df2}), p={ms.f_pvalue:.3g})."
            if (ms.f_stat is not None and ms.f_pvalue is not None)
            else "Hyperbolic curvature is statistically supported over reduced nested models."
        )
        rationale.append(
            f"Both kinetic K_I and k_inact have two-sided bounded profile likelihood CIs, well-conditioned "
            f"log-Jacobian (kappa={ident.condition_number:.1f}), and saturation coverage c_max/K_I={ident.estimated_cmax_over_KI:.2f}."
        )
        if ident.crlb_rse_KI is not None and ident.crlb_rse_KI <= 0.30:
            rank_conf = RankingConfidence.HIGH
            rank_reason = (
                f"Both individual parameters (CRLB RSE(K_I)={ident.crlb_rse_KI*100:.1f}%) and composite "
                "k_inact/K_I support high-confidence ranking."
            )
        else:
            rank_conf = RankingConfidence.MODERATE
            rank_reason = (
                "Individual kinetic K_I and k_inact are supported with moderate uncertainty; "
                "ranking differences smaller than the reported CI should not be over-interpreted."
            )

    # Rule 8: Interior hyperbolic estimate with partial curvature but wide uncertainty / weak saturation / non-nested edge
    else:
        # Check if profile K_I is completely unbounded on one side despite interior point -> BOUND_ONLY
        if ident.profile_KI_ci90 is not None and (not ident.profile_KI_bounded_low or not ident.profile_KI_bounded_high):
            status = StatusLabel.BOUND_ONLY
            side = "upper" if not ident.profile_KI_bounded_low else "lower"
            rationale.append(
                f"Interior point fit obtained, but 1D profile likelihood supports only a one-sided {side} bound on K_I."
            )
            rank_conf = RankingConfidence.LOW
            rank_reason = f"One-sided profile likelihood ({side} bound only) precludes reliable point-K_I ranking."
        else:
            status = StatusLabel.INDIVIDUAL_PARAMETERS_WEAKLY_IDENTIFIED
            reasons_weak = []
            if ident.condition_number > 30.0:
                reasons_weak.append(f"elevated Jacobian collinearity (kappa={ident.condition_number:.1f})")
            if ident.crlb_rse_KI is not None and ident.crlb_rse_KI > 0.60:
                reasons_weak.append(f"wide CRLB RSE(K_I)={ident.crlb_rse_KI*100:.1f}%")
            if ident.bootstrap_KI_fold_width is not None and ident.bootstrap_KI_fold_width > 6.0:
                reasons_weak.append(f"wide bootstrap 90% K_I span ({ident.bootstrap_KI_fold_width:.1f}x)")
            if ident.bootstrap_interior_fraction is not None and ident.bootstrap_interior_fraction < 0.85:
                reasons_weak.append(f"only {ident.bootstrap_interior_fraction*100:.1f}% interior bootstrap draws")
            if ident.estimated_cmax_over_KI is not None and ident.estimated_cmax_over_KI < 0.5:
                reasons_weak.append(f"limited saturation (c_max/K_I={ident.estimated_cmax_over_KI:.2f})")
            if ident.residual_df_independent <= 0:
                reasons_weak.append("zero independent residual df (relying on external noise calibration)")
            if ms.selected_model_guarded != "Hyp":
                reasons_weak.append(f"guarded model selection did not confirm Hyp (selected {ms.selected_model_guarded})")
            if not reasons_weak:
                reasons_weak.append("marginal curvature / finite-sample parameter coupling")
            rationale.append(
                "Interior hyperbolic fit is numerically stable, but individual (k_inact, kinetic K_I) are only "
                "weakly identified due to: " + "; ".join(reasons_weak) + "."
            )
            rank_conf = RankingConfidence.LOW if (ident.crlb_rse_KI is not None and ident.crlb_rse_KI > 1.0) else RankingConfidence.MODERATE
            rank_reason = (
                "Composite k_inact/K_I remains more stable than individual K_I; rank compounds primarily on "
                "k_inact/K_I and treat K_I differences within uncertainty intervals as unresolved."
            )

    # ------------------------------------------------------------------
    # Build semantically tagged ParameterEstimate dictionary
    # ------------------------------------------------------------------
    estimates: Dict[str, ParameterEstimate] = {}

    # 1. Composite efficiency (k_inact / K_I)
    if status == StatusLabel.COMPOSITE_ONLY:
        eff_val = solver.eff_lin if solver.boundary_type == "lin_limit" else solver.efficiency
        estimates["kinact_over_KI"] = ParameterEstimate(
            name="kinact_over_KI",
            kind=ParameterKind.COMPOSITE_EFFICIENCY,
            unit=eff_unit,
            value=float(eff_val) if (math.isfinite(eff_val) and eff_val > 0) else None,
            ci_low=ef_lo,
            ci_high=ef_hi,
            ci_level=ci_level,
            ci_method=ef_ci_meth,
            is_identifiable=True,
            note="Primary identifiable composite covalent efficiency in unsaturated regime.",
        )
    elif status in (StatusLabel.INDIVIDUAL_PARAMETERS_SUPPORTED, StatusLabel.INDIVIDUAL_PARAMETERS_WEAKLY_IDENTIFIED):
        estimates["kinact_over_KI"] = ParameterEstimate(
            name="kinact_over_KI",
            kind=ParameterKind.COMPOSITE_EFFICIENCY,
            unit=eff_unit,
            value=float(solver.efficiency),
            ci_low=ef_lo,
            ci_high=ef_hi,
            ci_level=ci_level,
            ci_method=ef_ci_meth,
            is_identifiable=True,
            note="Composite second-order covalent efficiency (k_inact / K_I).",
        )
    elif status == StatusLabel.BOUND_ONLY:
        # In saturated const_limit, k_const / c_min is the tightest lower bound on k_inact/K_I
        # (fixes M-01 where v0.1.0 divided by max_concentration instead of min_concentration).
        c_ref = ident.min_concentration if ident.min_concentration > 0.0 else ident.max_concentration
        lb_eff = solver.kinact_const / max(c_ref, 1e-300) if solver.kinact_const > 0 else None
        estimates["kinact_over_KI"] = ParameterEstimate(
            name="kinact_over_KI",
            kind=ParameterKind.COMPOSITE_EFFICIENCY,
            unit=eff_unit,
            value=float(solver.efficiency) if (not solver.is_boundary_regime and math.isfinite(solver.efficiency)) else None,
            bound_type="lower" if lb_eff is not None else None,
            bound_value=lb_eff,
            is_identifiable=False,
            note="Bound or uncalibrated composite efficiency; verify with expanded concentration coverage.",
        )
    else:
        estimates["kinact_over_KI"] = ParameterEstimate(
            name="kinact_over_KI",
            kind=ParameterKind.COMPOSITE_EFFICIENCY,
            unit=eff_unit,
            value=None,
            is_identifiable=False,
            note=f"Not reliably estimable ({status.value}).",
        )

    # 2. k_inact
    if status == StatusLabel.INDIVIDUAL_PARAMETERS_SUPPORTED:
        estimates["kinact"] = ParameterEstimate(
            name="kinact",
            kind=ParameterKind.KINACT,
            unit=rate_unit,
            value=float(solver.kinact),
            ci_low=ka_lo,
            ci_high=ka_hi,
            ci_level=ci_level,
            ci_method=ka_ci_meth,
            is_identifiable=True,
            note="Maximum covalent inactivation rate constant k_inact supported by saturation curvature.",
        )
    elif status == StatusLabel.INDIVIDUAL_PARAMETERS_WEAKLY_IDENTIFIED:
        estimates["kinact"] = ParameterEstimate(
            name="kinact",
            kind=ParameterKind.KINACT,
            unit=rate_unit,
            value=float(solver.kinact),
            ci_low=ka_lo,
            ci_high=ka_hi,
            ci_level=ci_level,
            ci_method=ka_ci_meth,
            is_identifiable=False,
            note="Weakly identified k_inact; strongly coupled to kinetic K_I.",
        )
    elif status == StatusLabel.BOUND_ONLY and (solver.boundary_type == "const_limit" or ms.selected_model_guarded == "Const"):
        estimates["kinact"] = ParameterEstimate(
            name="kinact",
            kind=ParameterKind.KINACT,
            unit=rate_unit,
            value=float(solver.kinact_const),
            ci_low=ka_lo,
            ci_high=ka_hi,
            ci_level=ci_level,
            ci_method=ka_ci_meth,
            is_identifiable=True,
            note="Asymptotic k_inact estimated from saturated plateau (K_I bounded above only).",
        )
    else:
        k_lb = ident.profile_kinact_ci90[0] if (ident.profile_kinact_ci90 is not None) else None
        estimates["kinact"] = ParameterEstimate(
            name="kinact",
            kind=ParameterKind.KINACT,
            unit=rate_unit,
            value=None,
            bound_type="lower" if k_lb is not None else None,
            bound_value=k_lb,
            is_identifiable=False,
            note=f"Individual k_inact not independently resolved ({status.value}).",
        )

    # 3. Kinetic K_I (NEVER conflated with thermodynamic K_D or reversible K_i!)
    if status == StatusLabel.INDIVIDUAL_PARAMETERS_SUPPORTED:
        estimates["kinetic_KI"] = ParameterEstimate(
            name="kinetic_KI",
            kind=ParameterKind.KINETIC_KI,
            unit=conc_unit,
            value=float(solver.KI),
            ci_low=ki_lo,
            ci_high=ki_hi,
            ci_level=ci_level,
            ci_method=ki_ci_meth,
            is_identifiable=True,
            note="Kinetic half-maximal inactivation constant K_I = (k_off + k_inact)/k_on (NOT thermodynamic K_D or reversible K_i).",
        )
    elif status == StatusLabel.INDIVIDUAL_PARAMETERS_WEAKLY_IDENTIFIED:
        estimates["kinetic_KI"] = ParameterEstimate(
            name="kinetic_KI",
            kind=ParameterKind.KINETIC_KI,
            unit=conc_unit,
            value=float(solver.KI),
            ci_low=ki_lo,
            ci_high=ki_hi,
            ci_level=ci_level,
            ci_method=ki_ci_meth,
            is_identifiable=False,
            note="Weakly identified kinetic K_I (NOT K_D or reversible K_i); report with full uncertainty interval.",
        )
    elif status == StatusLabel.COMPOSITE_ONLY:
        ki_lb = ident.profile_KI_ci90[0] if (ident.profile_KI_ci90 is not None) else None
        estimates["kinetic_KI"] = ParameterEstimate(
            name="kinetic_KI",
            kind=ParameterKind.KINETIC_KI,
            unit=conc_unit,
            value=None,
            bound_type="lower" if ki_lb is not None else None,
            bound_value=ki_lb,
            is_identifiable=False,
            note="Linear regime: kinetic K_I exceeds tested concentration range (only lower bound defensible).",
        )
    elif status == StatusLabel.BOUND_ONLY:
        ki_ub = ident.profile_KI_ci90[1] if (ident.profile_KI_ci90 is not None and ident.profile_KI_bounded_high) else None
        ki_lb = ident.profile_KI_ci90[0] if (ident.profile_KI_ci90 is not None and ident.profile_KI_bounded_low) else None
        btype = "upper" if ki_ub is not None else ("lower" if ki_lb is not None else None)
        bval = ki_ub if ki_ub is not None else ki_lb
        estimates["kinetic_KI"] = ParameterEstimate(
            name="kinetic_KI",
            kind=ParameterKind.KINETIC_KI,
            unit=conc_unit,
            value=None,
            bound_type=btype,
            bound_value=bval,
            is_identifiable=False,
            note="Individual kinetic K_I not point-identified; report one-sided bound only (NOT K_D).",
        )
    else:
        estimates["kinetic_KI"] = ParameterEstimate(
            name="kinetic_KI",
            kind=ParameterKind.KINETIC_KI,
            unit=conc_unit,
            value=None,
            is_identifiable=False,
            note=f"Kinetic K_I not identifiable ({status.value}).",
        )

    # ------------------------------------------------------------------
    # Ready-to-quote Recommended Reporting Language
    # ------------------------------------------------------------------
    if status == StatusLabel.INDIVIDUAL_PARAMETERS_SUPPORTED:
        rec_lang = (
            f"Hyperbolic covalent inactivation is supported (k_inact = {solver.kinact:.3e} {rate_unit}, "
            f"kinetic K_I = {solver.KI:.3e} {conc_unit}"
            + (f" [{int(ci_level*100)}% CI: {ki_lo:.3e}–{ki_hi:.3e}]" if ki_lo and ki_hi else "")
            + f", composite k_inact/K_I = {solver.efficiency:.3e} {eff_unit}). "
            "Report K_I strictly as kinetic K_I = (k_off + k_inact)/k_on rather than thermodynamic K_D or reversible K_i."
        )
    elif status == StatusLabel.INDIVIDUAL_PARAMETERS_WEAKLY_IDENTIFIED:
        rec_lang = (
            f"Individual kinetic parameters are weakly identified (apparent k_inact = {solver.kinact:.3e} {rate_unit}, "
            f"kinetic K_I = {solver.KI:.3e} {conc_unit}"
            + (f" [{int(ci_level*100)}% CI: {ki_lo:.3e}–{ki_hi:.3e}]" if ki_lo and ki_hi else "")
            + f"). Prioritize composite efficiency k_inact/K_I = {solver.efficiency:.3e} {eff_unit} for compound ranking "
            "and acquire higher-concentration or replicate data before interpreting kinetic K_I individually."
        )
    elif status == StatusLabel.COMPOSITE_ONLY:
        ev = estimates["kinact_over_KI"].value
        klb = estimates["kinetic_KI"].bound_value
        rec_lang = (
            f"Tested concentrations remain in the unsaturated linear regime; report ONLY composite second-order "
            f"efficiency k_inact/K_I = {ev:.3e} {eff_unit}"
            + (f" and lower bound kinetic K_I >= {klb:.3e} {conc_unit}." if klb is not None else ".")
            + " Do NOT report individual k_inact or kinetic K_I point estimates."
            if ev is not None
            else "Tested concentrations remain linear; report composite k_inact/K_I only."
        )
    elif status == StatusLabel.BOUND_ONLY:
        k_est = estimates["kinact"].value
        k_bnd = estimates["kinetic_KI"]
        if k_est is not None and k_bnd.bound_type == "upper" and k_bnd.bound_value is not None:
            rec_lang = (
                f"Concentrations are saturated above K_I; report asymptotic k_inact = {k_est:.3e} {rate_unit} "
                f"and upper bound kinetic K_I <= {k_bnd.bound_value:.3e} {conc_unit}. "
                "Acquire lower concentrations (< K_I) to resolve kinetic K_I."
            )
        else:
            rec_lang = (
                "Data do not support validated individual (k_inact, kinetic K_I) point estimates "
                "(saturated df=0 design or one-sided likelihood profile). Report conservative bounds or "
                "composite efficiency lower bounds only."
            )
    elif status == StatusLabel.NUMERICALLY_UNSTABLE:
        rec_lang = (
            "Nonlinear fit is numerically unstable (failed convergence, violated nested optimality, or "
            "initialization-dependent K_I). Do NOT report fitted parameters without rescaling and verifying convergence."
        )
    else:
        rec_lang = (
            "Covalent kinetic parameters are not identifiable from these observations "
            "(insufficient concentration design, zero signal, or unbounded noise). Do NOT report kinetic point estimates."
        )

    return KineticGuardReport(
        status=status,
        status_rationale=rationale,
        ranking_confidence=rank_conf,
        ranking_confidence_rationale=rank_reason,
        recommended_reporting_language=rec_lang,
        estimates=estimates,
        solver=solver,
        identifiability=ident,
        model_selection=ms,
        solver_warnings=solver_warns,
        model_selection_warnings=ms_warns,
        identifiability_warnings=id_warns,
        metadata=dict(metadata) if metadata else {},
    )
