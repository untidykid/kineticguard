"""
Module C: Model-Selection Guard & Replicate-Hierarchy Audit.

Explicitly guards against:
  - Saturated fits (zero residual degrees of freedom, df <= 0)
  - Degenerate / zero residual sum of squares (artificial eps-floor AIC traps)
  - Undefined AICc (n <= p + 1)
  - BIC < AIC penalty inversion when n <= 6 (ln(n) < 2)
  - Pseudo-replication from nested technical injections inside biological replicates

Revision v0.1.1.dev0 fixes:
  - B-03 / C-BUG-01: Scale-invariant concentration clustering (removes 1.0 floor & round(ci, 15)).
  - B-06 / C-BUG-03 / C-12: Strict biorep_ids length/None validation and exact
    Snedecor-Cochran / Satterthwaite effective cluster size m_0 for unbalanced ICC.
  - C-BUG-10: Defensive alpha_f_test validation.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import f as f_dist

from .semantics import ModelSelectionGuardResult, SolverResult
from .solver import (
    cluster_unique_concentrations,
    fit_nested_models,
    validate_and_collapse_bioreps,
)

COOKIE_PAPER_K: Dict[str, int] = {"Zero": 0, "Const": 1, "Lin": 1, "Hyp": 2}
FULL_LIKELIHOOD_P: Dict[str, int] = {"Zero": 1, "Const": 2, "Lin": 2, "Hyp": 3}


def estimate_technical_icc(
    c: Sequence[float],
    y: Sequence[float],
    biorep_ids: Sequence[Any],
) -> Tuple[Optional[float], float, int]:
    """
    Estimate within-concentration biological-vs-technical ICC via pooled one-way
    nested random-effects ANOVA across (concentration, biorep_id) clusters using
    exact Snedecor-Cochran / Satterthwaite unbalanced effective cluster size m_0.

    Returns
    -------
    icc : float or None
        Estimated intraclass correlation of technical replicates within the same
        biological replicate, clipped to [0, 1], or None if no technical replication.
    n_effective : float
        Kish effective sample size N / (1 + (m_0 - 1) * icc).
    n_independent : int
        Number of unique (concentration, biorep_id) biological cells.
    """
    c_arr = np.asarray(c, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if c_arr.shape != y_arr.shape or c_arr.ndim != 1 or c_arr.size == 0:
        raise ValueError("Concentrations c and rates y must be non-empty 1D arrays of identical length.")
    if np.any(~np.isfinite(c_arr)) or np.any(~np.isfinite(y_arr)):
        raise ValueError("Inputs c and y must contain only finite numeric values.")
    if np.any(c_arr <= 0.0):
        raise ValueError("All concentrations c must be strictly positive (> 0).")

    br_list = list(biorep_ids)
    if len(br_list) != int(c_arr.size):
        raise ValueError(
            f"biorep_ids length ({len(br_list)}) must match concentrations/k_obs length ({c_arr.size})."
        )
    if any(b is None for b in br_list):
        raise ValueError("biorep_ids cannot contain None entries; supply explicit biological replicate labels.")

    n_total = int(c_arr.size)
    _, cluster_ids = cluster_unique_concentrations(c_arr, rtol=1e-9)

    # Group by (conc_cluster_id, biorep_id)
    by_conc: Dict[int, Dict[str, List[float]]] = {}
    for cid, yi, bi in zip(cluster_ids, y_arr, br_list):
        by_conc.setdefault(int(cid), {}).setdefault(str(bi), []).append(float(yi))

    n_indep = sum(len(br_map) for br_map in by_conc.values())
    if n_indep == n_total:
        return None, float(n_total), n_indep

    # Pooled within-concentration ANOVA components + exact Satterthwaite m_0 numerator
    ss_between = 0.0
    df_between = 0
    ss_within = 0.0
    df_within = 0
    satterthwaite_num = 0.0

    for br_map in by_conc.values():
        groups = [np.asarray(v, dtype=float) for v in br_map.values() if len(v) > 0]
        if len(groups) >= 2:
            all_vals = np.concatenate(groups)
            n_j = float(all_vals.size)
            grand_mean = float(np.mean(all_vals))
            sum_m2 = 0.0
            for g in groups:
                m_jk = float(g.size)
                sum_m2 += m_jk ** 2
                ss_between += m_jk * (float(np.mean(g)) - grand_mean) ** 2
                ss_within += float(np.sum((g - float(np.mean(g))) ** 2))
                df_within += int(g.size) - 1
            df_between += len(groups) - 1
            satterthwaite_num += n_j - (sum_m2 / n_j)
        elif len(groups) == 1 and groups[0].size > 1:
            g = groups[0]
            ss_within += float(np.sum((g - float(np.mean(g))) ** 2))
            df_within += int(g.size) - 1

    if df_between <= 0 or df_within <= 0 or satterthwaite_num <= 0.0:
        return None, float(n_indep), n_indep

    ms_between = ss_between / float(df_between)
    ms_within = ss_within / float(df_within)
    # Exact Snedecor-Cochran / Satterthwaite effective cluster size m_0 (fixes B-06 / C-12)
    m0 = satterthwaite_num / float(df_between)
    var_tech = ms_within
    var_bio = max(0.0, (ms_between - ms_within) / max(m0, 1e-12))
    denom = var_bio + var_tech
    icc = float(np.clip(var_bio / denom, 0.0, 1.0)) if denom > 0.0 else 0.0
    n_eff = float(n_total) / (1.0 + max(0.0, m0 - 1.0) * icc)
    n_eff = max(float(n_indep), min(float(n_total), n_eff))
    return icc, n_eff, n_indep


def evaluate_model_selection(
    c: Sequence[float],
    y: Sequence[float],
    solver_result: SolverResult,
    biorep_ids: Optional[Sequence[Any]] = None,
    alpha_f_test: float = 0.05,
    use_biorep_level: bool = True,
    raw_n_total: Optional[int] = None,
    precomputed_icc_tuple: Optional[Tuple[Optional[float], float, int]] = None,
) -> ModelSelectionGuardResult:
    """
    Perform strictly guarded model selection across {Zero, Const, Lin, Hyp}.

    Never silently computes AIC, BIC, or AICc when residual df <= 0, RSS is
    degenerate (zero / numerical noise floor), or AICc denominator (n - p - 1) <= 0.
    """
    if not (isinstance(alpha_f_test, (int, float)) and math.isfinite(alpha_f_test) and 0.0 < alpha_f_test < 1.0):
        raise ValueError("alpha_f_test must be a finite number strictly between 0 and 1.")

    c_arr = np.asarray(c, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if c_arr.shape != y_arr.shape or c_arr.ndim != 1 or c_arr.size == 0:
        raise ValueError("Concentrations c and rates y must be non-empty 1D arrays of identical length.")
    if np.any(~np.isfinite(c_arr)) or np.any(~np.isfinite(y_arr)):
        raise ValueError("Inputs c and y must contain only finite numeric values.")
    if np.any(c_arr <= 0.0):
        raise ValueError("All concentrations c must be strictly positive (> 0).")

    warnings_list: List[str] = []

    if precomputed_icc_tuple is not None:
        icc, n_eff, n_indep = precomputed_icc_tuple
        n_total = int(raw_n_total) if raw_n_total is not None else int(c_arr.size)
        if n_indep < n_total:
            icc_str = f"{icc:.3f}" if icc is not None else "inestimable"
            warnings_list.append(
                f"Nested technical replication detected ({n_total} observations across {n_indep} biological cells; "
                f"ICC={icc_str}, n_eff={n_eff:.2f}). Evaluating model selection at independent biological level."
            )
        c_eval = c_arr
        y_eval = y_arr
        eval_solver = solver_result
    elif biorep_ids is not None:
        n_total = int(c_arr.size)
        icc, n_eff, n_indep = estimate_technical_icc(c_arr, y_arr, biorep_ids)
        if n_indep < n_total:
            icc_str = f"{icc:.3f}" if icc is not None else "inestimable"
            warnings_list.append(
                f"Nested technical replication detected ({n_total} observations across {n_indep} biological cells; "
                f"ICC={icc_str}, n_eff={n_eff:.2f}). Evaluating model selection at independent biological level."
            )
        if use_biorep_level and n_indep < n_total:
            c_eval, y_eval, _ = validate_and_collapse_bioreps(c_arr, y_arr, biorep_ids)
            eval_solver = fit_nested_models(c_eval, y_eval)
        else:
            c_eval = c_arr
            y_eval = y_arr
            eval_solver = solver_result
    else:
        n_total = int(raw_n_total) if raw_n_total is not None else int(c_arr.size)
        icc = None
        n_indep = int(c_arr.size)
        n_eff = float(n_indep)
        c_eval = c_arr
        y_eval = y_arr
        eval_solver = solver_result

    n_used = int(c_eval.size)
    rss_map = {
        "Zero": float(eval_solver.rss_zero),
        "Const": float(eval_solver.rss_const),
        "Lin": float(eval_solver.rss_lin),
        "Hyp": float(eval_solver.rss_hyp),
    }

    # Scale-invariant unique concentration count (fixes B-03 / C-BUG-01)
    uniq_c, _ = cluster_unique_concentrations(c_eval, rtol=1e-9)

    y_scale2 = max(eval_solver.y_scale ** 2, 1e-60)
    df_hyp = n_used - COOKIE_PAPER_K["Hyp"]
    has_zero_df_hyp = df_hyp <= 0
    is_saturated_hyp = (n_used <= 2) or (len(uniq_c) <= 2 and df_hyp <= 0)
    has_degenerate_rss = rss_map["Hyp"] <= 1e-24 * y_scale2

    if has_zero_df_hyp:
        warnings_list.append(
            f"Hyperbolic model is saturated (n={n_used}, df={df_hyp} <= 0); "
            "residual variance sigma^2 is undefined and AIC/BIC/F-test are invalid."
        )
    if has_degenerate_rss and not has_zero_df_hyp:
        warnings_list.append(
            f"Hyperbolic RSS ({rss_map['Hyp']:.2e}) is effectively zero relative to y_scale^2 ({y_scale2:.2e}); "
            "log(RSS/n) diverges and information criteria depend on arbitrary epsilon floors."
        )

    aic_applicable = (not has_zero_df_hyp) and (not has_degenerate_rss) and (n_used >= 3)
    bic_applicable = aic_applicable
    bic_less_strict = n_used <= 6
    if bic_applicable and bic_less_strict:
        warnings_list.append(
            f"Small-sample penalty inversion: for n={n_used} <= 6, ln(n)={math.log(n_used):.3f} < 2, "
            "so BIC penalizes extra parameters LESS strictly than AIC."
        )

    aicc_ok_paper = aic_applicable and (n_used > max(COOKIE_PAPER_K.values()) + 1)
    aicc_ok_full = aic_applicable and (n_used > max(FULL_LIKELIHOOD_P.values()) + 1)

    if aic_applicable and not aicc_ok_full:
        warnings_list.append(
            f"Full-likelihood AICc is mathematically UNDEFINED for Hyp (p=3 including sigma^2) at n={n_used} "
            f"(denominator n - p - 1 = {n_used - 4} <= 0). Do not apply AICc at n <= 4."
        )

    def _calc_aic_bic(
        param_map: Dict[str, int],
        compute_aicc: bool,
    ) -> Tuple[Dict[str, float], Dict[str, float], Optional[Dict[str, float]]]:
        aic_d: Dict[str, float] = {}
        bic_d: Dict[str, float] = {}
        aicc_d: Optional[Dict[str, float]] = {} if compute_aicc else None
        for m, k_m in param_map.items():
            rss_m = rss_map[m]
            if rss_m <= 1e-30 * y_scale2:
                aic_d[m] = -math.inf
                bic_d[m] = -math.inf
                if aicc_d is not None:
                    aicc_d[m] = -math.inf
                continue
            ll_term = float(n_used) * math.log(rss_m / float(n_used))
            aic_val = ll_term + 2.0 * float(k_m)
            bic_val = ll_term + math.log(float(n_used)) * float(k_m)
            aic_d[m] = aic_val
            bic_d[m] = bic_val
            if aicc_d is not None:
                denom = float(n_used - k_m - 1)
                aicc_d[m] = aic_val + (2.0 * float(k_m) * float(k_m + 1)) / denom
        return aic_d, bic_d, aicc_d

    aic_vals: Optional[Dict[str, float]] = None
    bic_vals: Optional[Dict[str, float]] = None
    aicc_vals_paper: Optional[Dict[str, float]] = None
    aicc_vals_full: Optional[Dict[str, float]] = None

    if aic_applicable:
        aic_vals, bic_vals, aicc_vals_full = _calc_aic_bic(FULL_LIKELIHOOD_P, aicc_ok_full)
        _, _, aicc_vals_paper = _calc_aic_bic(COOKIE_PAPER_K, aicc_ok_paper)

    # Classical nested F-test: Hyp (2 mean params) vs best 1-param reduced model (Const or Lin)
    best_red = "Const" if rss_map["Const"] <= rss_map["Lin"] else "Lin"
    rss_red = rss_map[best_red]
    f_ok = (df_hyp >= 1) and (rss_map["Hyp"] > 1e-24 * y_scale2)
    f_stat: Optional[float] = None
    f_pval: Optional[float] = None
    f_df1: Optional[int] = None
    f_df2: Optional[int] = None

    if f_ok:
        f_df1 = 1
        f_df2 = df_hyp
        delta_rss = max(0.0, rss_red - rss_map["Hyp"])
        f_stat = float((delta_rss / 1.0) / (rss_map["Hyp"] / float(df_hyp)))
        f_pval = float(f_dist.sf(f_stat, f_df1, f_df2))
    elif df_hyp >= 1 and rss_map["Hyp"] <= 1e-24 * y_scale2:
        if rss_red > 1e-18 * y_scale2:
            f_ok = True
            f_df1 = 1
            f_df2 = df_hyp
            f_stat = math.inf
            f_pval = 0.0

    # Guarded model selection decision
    if eval_solver.boundary_type == "zero_limit":
        selected = "Zero"
    elif has_zero_df_hyp:
        selected = "UNDECIDABLE_ZERO_DF"
    elif eval_solver.is_boundary_regime:
        if eval_solver.boundary_type == "const_limit":
            selected = "Const"
        elif eval_solver.boundary_type == "lin_limit":
            selected = "Lin"
        else:
            selected = best_red
    elif f_ok and f_pval is not None and f_pval < alpha_f_test:
        selected = "Hyp"
    else:
        if df_hyp + 1 >= 1 and rss_red > 1e-24 * y_scale2:
            f_red_zero = ((max(0.0, rss_map["Zero"] - rss_red)) / 1.0) / (rss_red / float(n_used - 1))
            p_red_zero = float(f_dist.sf(f_red_zero, 1, n_used - 1))
            selected = best_red if p_red_zero < alpha_f_test else "Zero"
        else:
            selected = best_red if rss_red < rss_map["Zero"] else "Zero"

    return ModelSelectionGuardResult(
        n_total_obs=n_total,
        n_independent_obs=n_indep,
        n_effective_obs=float(n_eff),
        replicate_icc=icc,
        is_saturated_hyp=bool(is_saturated_hyp),
        has_zero_df_hyp=bool(has_zero_df_hyp),
        has_degenerate_rss=bool(has_degenerate_rss),
        k_convention_paper=dict(COOKIE_PAPER_K),
        p_convention_full_likelihood=dict(FULL_LIKELIHOOD_P),
        aic_applicable=bool(aic_applicable),
        bic_applicable=bool(bic_applicable),
        aicc_applicable_paper_k=bool(aicc_ok_paper),
        aicc_applicable_full_p=bool(aicc_ok_full),
        bic_less_strict_than_aic=bool(bic_less_strict),
        aic_values=aic_vals,
        bic_values=bic_vals,
        aicc_values_paper_k=aicc_vals_paper,
        aicc_values_full_p=aicc_vals_full,
        selected_model_guarded=selected,
        f_test_applicable=bool(f_ok),
        f_stat=f_stat,
        f_df1=f_df1,
        f_df2=f_df2,
        f_pvalue=f_pval,
        best_reduced_model=best_red,
        warnings=warnings_list,
    )
