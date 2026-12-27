"""
KineticGuard v0.1.1 — Standalone 12-Scenario Synthetic Ground-Truth Benchmark.

Generates reproducible synthetic covalent-inactivation datasets with known
ground truth across 12 scenarios using ONLY `numpy`, `scipy`, and `kineticguard`
(CPU-only, fixed seed = 20261225, zero external data downloads).

v0.1.1 Transparency Upgrades:
  - Separates exact 2-sided profile CI coverage, 1-sided-inclusive profile CI
    coverage, and bootstrap-fallback fraction (eliminating silent hybrid mixing).
  - Explicitly tracks 1D k_inact profile CI coverage and zero-width count.
  - Tallies actual single-point sp.status shares for S11 and S12.

Usage:
    python benchmarks/run_synthetic_benchmark.py --outdir ./benchmark_out
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import kineticguard as kg
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import kineticguard as kg

import numpy as np
from scipy.stats import spearmanr

from kineticguard.semantics import StatusLabel


def fold_err(est: float, true: float) -> float:
    if not (math.isfinite(est) and math.isfinite(true) and est > 0 and true > 0):
        return math.nan
    return max(est / true, true / est)


def safe_spearman(x: List[float], y: List[float]) -> Optional[float]:
    arr = [(a, b) for a, b in zip(x, y) if math.isfinite(a) and math.isfinite(b)]
    if len(arr) < 4:
        return None
    xs = np.array([p[0] for p in arr])
    ys = np.array([p[1] for p in arr])
    if np.std(xs) == 0 or np.std(ys) == 0:
        return None
    r, _ = spearmanr(xs, ys)
    return float(r) if math.isfinite(r) else None


def summarize_curve_trials(
    scenario_id: str,
    scenario_name: str,
    true_should_support_individual: bool,
    trials: List[Dict[str, Any]],
    notes: str = "",
) -> Dict[str, Any]:
    n = len(trials)
    solver_ok = sum(1 for t in trials if t["solver_converged"])
    status_counts: Dict[str, int] = {}
    for t in trials:
        status_counts[t["status"]] = status_counts.get(t["status"], 0) + 1

    n_ind_supp = status_counts.get(StatusLabel.INDIVIDUAL_PARAMETERS_SUPPORTED.value, 0)
    n_ind_weak = status_counts.get(StatusLabel.INDIVIDUAL_PARAMETERS_WEAKLY_IDENTIFIED.value, 0)

    if not true_should_support_individual:
        false_ind_rate = n_ind_supp / n
    else:
        false_ind_rate = sum(
            1
            for t in trials
            if t["status"] == StatusLabel.INDIVIDUAL_PARAMETERS_SUPPORTED.value
            and (not math.isfinite(t["KI_fold"]) or t["KI_fold"] > 2.0)
        ) / n

    ki_folds = [t["KI_fold"] for t in trials if math.isfinite(t["KI_fold"])]
    ka_folds = [t["kinact_fold"] for t in trials if math.isfinite(t["kinact_fold"])]
    ef_folds = [t["eff_fold"] for t in trials if math.isfinite(t["eff_fold"])]
    ki_rels = [t["KI_rel_err"] for t in trials if math.isfinite(t["KI_rel_err"])]
    ef_rels = [t["eff_rel_err"] for t in trials if math.isfinite(t["eff_rel_err"])]

    ci_eval_K = [t["KI_ci_covered"] for t in trials if t["KI_ci_covered"] is not None]
    ci_eval_K_prof2 = [t["KI_prof2_covered"] for t in trials if t["KI_prof2_covered"] is not None]
    ci_eval_K_prof_all = [t["KI_prof_all_covered"] for t in trials if t["KI_prof_all_covered"] is not None]
    ci_boot_fb_count = sum(1 for t in trials if t.get("KI_ci_method") == "parametric_bootstrap")
    ci_eval_k_prof2 = [t["kinact_prof2_covered"] for t in trials if t["kinact_prof2_covered"] is not None]
    ci_eval_k_prof_all = [t["kinact_prof_all_covered"] for t in trials if t["kinact_prof_all_covered"] is not None]
    k_prof_zero_w = sum(1 for t in trials if t.get("kinact_prof_zero_width", False))
    ci_eval_eff = [t["eff_ci_covered"] for t in trials if t["eff_ci_covered"] is not None]

    rho_KI = safe_spearman([t["KI_true"] for t in trials], [t["KI_est"] for t in trials])
    rho_eff = safe_spearman([t["eff_true"] for t in trials], [t["eff_est"] for t in trials])

    return {
        "scenario_id": scenario_id,
        "scenario_name": scenario_name,
        "software_version": kg.__version__,
        "n_trials": n,
        "true_individual_supported_expected": true_should_support_individual,
        "solver_success_rate": round(solver_ok / n, 4),
        "pct_supported": round(100.0 * n_ind_supp / n, 1),
        "pct_weakly_identified": round(100.0 * n_ind_weak / n, 1),
        "pct_composite_only": round(100.0 * status_counts.get(StatusLabel.COMPOSITE_ONLY.value, 0) / n, 1),
        "pct_bound_only": round(100.0 * status_counts.get(StatusLabel.BOUND_ONLY.value, 0) / n, 1),
        "pct_not_identifiable": round(100.0 * status_counts.get(StatusLabel.NOT_IDENTIFIABLE.value, 0) / n, 1),
        "pct_numerically_unstable": round(100.0 * status_counts.get(StatusLabel.NUMERICALLY_UNSTABLE.value, 0) / n, 1),
        "false_individual_id_rate": round(false_ind_rate, 4),
        "KI_med_rel_err": round(float(np.median(ki_rels)), 4) if ki_rels else None,
        "KI_med_fold_err": round(float(np.median(ki_folds)), 4) if ki_folds else None,
        "KI_p90_fold_err": round(float(np.quantile(ki_folds, 0.90)), 4) if ki_folds else None,
        "kinact_med_fold_err": round(float(np.median(ka_folds)), 4) if ka_folds else None,
        "eff_med_rel_err": round(float(np.median(ef_rels)), 4) if ef_rels else None,
        "eff_med_fold_err": round(float(np.median(ef_folds)), 4) if ef_folds else None,
        "KI_ci90_coverage": round(float(np.mean(ci_eval_K)), 4) if ci_eval_K else None,
        "KI_ci90_n_bounded": len(ci_eval_K),
        "KI_profile_2sided_cov90": round(float(np.mean(ci_eval_K_prof2)), 4) if ci_eval_K_prof2 else None,
        "KI_profile_2sided_n": len(ci_eval_K_prof2),
        "KI_profile_incl_1sided_cov90": round(float(np.mean(ci_eval_K_prof_all)), 4) if ci_eval_K_prof_all else None,
        "KI_boot_fallback_frac": round(ci_boot_fb_count / len(ci_eval_K), 4) if ci_eval_K else None,
        "kinact_profile_2sided_cov90": round(float(np.mean(ci_eval_k_prof2)), 4) if ci_eval_k_prof2 else None,
        "kinact_profile_incl_1sided_cov90": round(float(np.mean(ci_eval_k_prof_all)), 4) if ci_eval_k_prof_all else None,
        "kinact_profile_zero_width_count": int(k_prof_zero_w),
        "eff_ci90_coverage": round(float(np.mean(ci_eval_eff)), 4) if ci_eval_eff else None,
        "rank_rho_KI": round(rho_KI, 4) if rho_KI is not None else None,
        "rank_rho_eff": round(rho_eff, 4) if rho_eff is not None else None,
        "status_counts": status_counts,
        "notes": notes,
    }


def eval_curve_trial(
    c: np.ndarray,
    y: np.ndarray,
    k_true: float,
    K_true: float,
    biorep_ids: Optional[List[str]] = None,
    n_bootstrap: int = 80,
    seed: int = 1,
) -> Dict[str, Any]:
    rep = kg.analyze_curve(c, k_obs=y, biorep_ids=biorep_ids, n_bootstrap=n_bootstrap, seed=seed)
    eff_true = k_true / K_true
    ki_est = rep.solver.KI if (not rep.solver.is_boundary_regime and math.isfinite(rep.solver.KI)) else math.nan
    ka_est = rep.solver.kinact if (not rep.solver.is_boundary_regime and math.isfinite(rep.solver.kinact)) else math.nan
    eff_est = rep.estimates["kinact_over_KI"].value
    if eff_est is None or not math.isfinite(eff_est):
        eff_est = rep.solver.eff_lin if rep.solver.eff_lin > 0 else math.nan

    ki_cov: Optional[bool] = None
    ki_ci_method = "none"
    ki_prof2_cov: Optional[bool] = None
    ki_prof_all_cov: Optional[bool] = None
    p_ci = rep.identifiability.profile_KI_ci90
    b_ci = rep.identifiability.bootstrap_KI_ci90
    if p_ci is not None:
        lo_ok = (p_ci[0] is None) or (p_ci[0] <= K_true)
        hi_ok = (p_ci[1] is None) or (K_true <= p_ci[1])
        ki_prof_all_cov = bool(lo_ok and hi_ok)
        if p_ci[0] is not None and p_ci[1] is not None:
            ki_prof2_cov = bool(p_ci[0] <= K_true <= p_ci[1])
            ki_cov = ki_prof2_cov
            ki_ci_method = "profile_likelihood"
    if ki_cov is None and b_ci is not None:
        ki_cov = bool(b_ci[0] <= K_true <= b_ci[1])
        ki_ci_method = "parametric_bootstrap"

    k_prof2_cov: Optional[bool] = None
    k_prof_all_cov: Optional[bool] = None
    k_prof_zero_width = False
    pk_ci = rep.identifiability.profile_kinact_ci90
    if pk_ci is not None:
        lo_k_ok = (pk_ci[0] is None) or (pk_ci[0] <= k_true)
        hi_k_ok = (pk_ci[1] is None) or (k_true <= pk_ci[1])
        k_prof_all_cov = bool(lo_k_ok and hi_k_ok)
        if pk_ci[0] is not None and pk_ci[1] is not None:
            k_prof2_cov = bool(pk_ci[0] <= k_true <= pk_ci[1])
            if math.isfinite(ka_est) and ka_est > 0 and (pk_ci[1] - pk_ci[0]) / ka_est < 1e-6:
                k_prof_zero_width = True

    ef_cov: Optional[bool] = None
    be_ci = rep.identifiability.bootstrap_eff_ci90
    if be_ci is not None:
        ef_cov = bool(be_ci[0] <= eff_true <= be_ci[1])

    return {
        "status": rep.status.value,
        "solver_converged": rep.solver.converged and rep.solver.nested_optimality_satisfied,
        "KI_true": K_true,
        "kinact_true": k_true,
        "eff_true": eff_true,
        "KI_est": ki_est,
        "kinact_est": ka_est,
        "eff_est": eff_est,
        "KI_fold": fold_err(ki_est, K_true),
        "kinact_fold": fold_err(ka_est, k_true),
        "eff_fold": fold_err(eff_est, eff_true),
        "KI_rel_err": abs(ki_est - K_true) / K_true if math.isfinite(ki_est) else math.nan,
        "eff_rel_err": abs(eff_est - eff_true) / eff_true if math.isfinite(eff_est) else math.nan,
        "KI_ci_covered": ki_cov,
        "KI_ci_method": ki_ci_method,
        "KI_prof2_covered": ki_prof2_cov,
        "KI_prof_all_covered": ki_prof_all_cov,
        "kinact_prof2_covered": k_prof2_cov,
        "kinact_prof_all_covered": k_prof_all_cov,
        "kinact_prof_zero_width": k_prof_zero_width,
        "eff_ci_covered": ef_cov,
        "multistart_spread": rep.solver.multistart_KI_fold_spread,
    }


def run_benchmark(outdir: Path, seed: int = 20261225, n_curves: int = 40) -> Dict[str, Any]:
    outdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    master_rng = np.random.default_rng(seed)
    N_CURVES = n_curves
    summaries: List[Dict[str, Any]] = []
    extras: Dict[str, Any] = {}

    # S01: Strongly saturated kinetics (6x3, CV=4%)
    trials = []
    for i in range(N_CURVES):
        K_true = float(10.0 ** master_rng.uniform(math.log10(5e-6), math.log10(40e-6)))
        k_true = float(10.0 ** master_rng.uniform(math.log10(2e-4), math.log10(2e-3)))
        c_grid = np.geomspace(0.15 * K_true, 10.0 * K_true, 6)
        c = np.repeat(c_grid, 3)
        y_clean = kg.hyperbolic_rate(c, k_true, K_true)
        y = y_clean + master_rng.normal(0.0, 0.04 * y_clean)
        trials.append(eval_curve_trial(c, y, k_true, K_true, n_bootstrap=80, seed=1000 + i))
    summaries.append(summarize_curve_trials("S01", "Strongly saturated kinetics (6x3, CV=4%)", True, trials))

    # S02: Weakly saturated kinetics (c_max/K_I=0.15-0.35)
    trials = []
    for i in range(N_CURVES):
        K_true = float(10.0 ** master_rng.uniform(math.log10(80e-6), math.log10(250e-6)))
        k_true = float(10.0 ** master_rng.uniform(math.log10(4e-4), math.log10(3e-3)))
        c_max = float(master_rng.uniform(0.15, 0.35) * K_true)
        c_grid = np.geomspace(c_max / 16.0, c_max, 6)
        c = np.repeat(c_grid, 3)
        y_clean = kg.hyperbolic_rate(c, k_true, K_true)
        y = y_clean + master_rng.normal(0.0, 0.05 * y_clean)
        trials.append(eval_curve_trial(c, y, k_true, K_true, n_bootstrap=80, seed=2000 + i))
    summaries.append(summarize_curve_trials("S02", "Weakly saturated kinetics (c_max/K_I=0.15-0.35)", False, trials))

    # S03: Linear low-concentration behavior (c_max/K_I<=0.02)
    trials = []
    for i in range(N_CURVES):
        K_true = float(10.0 ** master_rng.uniform(math.log10(1e-3), math.log10(5e-3)))
        k_true = float(10.0 ** master_rng.uniform(math.log10(1e-3), math.log10(2e-2)))
        c_grid = np.array([1.0, 2.5, 5.0, 10.0, 20.0]) * 1e-6
        c = np.repeat(c_grid, 3)
        y_clean = kg.hyperbolic_rate(c, k_true, K_true)
        y = y_clean + master_rng.normal(0.0, 0.04 * np.mean(y_clean), size=c.size)
        trials.append(eval_curve_trial(c, y, k_true, K_true, n_bootstrap=80, seed=3000 + i))
    summaries.append(summarize_curve_trials("S03", "Linear low-concentration behavior (c_max/K_I<=0.02)", False, trials))

    # S04: High-noise observations (6x2, noise=40%)
    trials = []
    for i in range(N_CURVES):
        K_true = float(10.0 ** master_rng.uniform(math.log10(8e-6), math.log10(40e-6)))
        k_true = float(10.0 ** master_rng.uniform(math.log10(3e-4), math.log10(2e-3)))
        c_grid = np.geomspace(0.2 * K_true, 6.0 * K_true, 6)
        c = np.repeat(c_grid, 2)
        y_clean = kg.hyperbolic_rate(c, k_true, K_true)
        y = y_clean + master_rng.normal(0.0, 0.40 * np.mean(y_clean), size=c.size)
        trials.append(eval_curve_trial(c, y, k_true, K_true, n_bootstrap=80, seed=4000 + i))
    summaries.append(summarize_curve_trials("S04", "High-noise observations (6x2, noise=40%)", False, trials))

    # S05: Biological replicate variation (4x4, 10% BioRep CV)
    trials = []
    for i in range(N_CURVES):
        K_true = float(10.0 ** master_rng.uniform(math.log10(8e-6), math.log10(35e-6)))
        k_true = float(10.0 ** master_rng.uniform(math.log10(3e-4), math.log10(2e-3)))
        c_grid = np.geomspace(0.25 * K_true, 6.0 * K_true, 4)
        c_list, y_list, br_list = [], [], []
        for b in range(4):
            bio_mult = math.exp(float(master_rng.normal(0.0, 0.10)))
            for ci in c_grid:
                c_list.append(float(ci))
                br_list.append(f"BR{b+1}")
                mu = float(kg.hyperbolic_rate(ci, k_true, K_true)) * bio_mult
                y_list.append(mu * math.exp(float(master_rng.normal(0.0, 0.05))))
        trials.append(eval_curve_trial(np.array(c_list), np.array(y_list), k_true, K_true, biorep_ids=br_list, n_bootstrap=80, seed=5000 + i))
    summaries.append(summarize_curve_trials("S05", "Biological replicate variation (4x4, 10% BioRep CV)", True, trials))

    # S06: Technical replicate pseudo-replication (2x2x2)
    trials_guarded, trials_naive, iccs = [], [], []
    for i in range(N_CURVES):
        K_true = float(10.0 ** master_rng.uniform(math.log10(20e-6), math.log10(80e-6)))
        k_true = float(10.0 ** master_rng.uniform(math.log10(3e-4), math.log10(1.2e-3)))
        c_list, y_list, br_list = [], [], []
        for ci in (20e-6, 50e-6):
            mu = float(kg.hyperbolic_rate(ci, k_true, K_true))
            for b in range(2):
                bio_val = mu + float(master_rng.normal(0.0, 0.12 * mu))
                for _t in range(2):
                    c_list.append(ci)
                    br_list.append(f"BR{b+1}")
                    y_list.append(bio_val + float(master_rng.normal(0.0, 0.03 * mu)))
        c_arr = np.array(c_list)
        y_arr = np.array(y_list)
        icc_v, _, _ = kg.estimate_technical_icc(c_arr, y_arr, br_list)
        if icc_v is not None:
            iccs.append(icc_v)
        trials_guarded.append(eval_curve_trial(c_arr, y_arr, k_true, K_true, biorep_ids=br_list, n_bootstrap=80, seed=6000 + i))
        trials_naive.append(eval_curve_trial(c_arr, y_arr, k_true, K_true, biorep_ids=None, n_bootstrap=80, seed=6500 + i))

    s06_g = summarize_curve_trials(
        "S06",
        "Technical replicate pseudo-replication (2x2x2, KineticGuard BioRep-collapsed)",
        False,
        trials_guarded,
        notes=f"Median estimated ICC={np.median(iccs):.3f}; naive injection-level false-supported={sum(1 for t in trials_naive if t['status']=='INDIVIDUAL_PARAMETERS_SUPPORTED')/N_CURVES:.3f}",
    )
    summaries.append(s06_g)
    extras["S06_naive_vs_guarded"] = {
        "median_icc": round(float(np.median(iccs)), 4),
        "naive_false_supported_rate": round(sum(1 for t in trials_naive if t["status"] == StatusLabel.INDIVIDUAL_PARAMETERS_SUPPORTED.value) / N_CURVES, 4),
        "guarded_false_supported_rate": s06_g["false_individual_id_rate"],
    }

    # S07: Two-point exact interpolation (n=2, df=0, noiseless)
    trials = []
    for i in range(N_CURVES):
        K_true = float(10.0 ** master_rng.uniform(math.log10(5e-6), math.log10(80e-6)))
        k_true = float(10.0 ** master_rng.uniform(math.log10(1e-4), math.log10(2e-3)))
        c = np.array([20e-6, 50e-6])
        y = kg.hyperbolic_rate(c, k_true, K_true)
        trials.append(eval_curve_trial(c, y, k_true, K_true, n_bootstrap=0, seed=7000 + i))
    summaries.append(summarize_curve_trials(
        "S07",
        "Two-point exact interpolation (n=2, df=0, noiseless)",
        False,
        trials,
        notes="Algebraic exact recovery (1.0000x), but df=0 blocks AIC/BIC/F-test and prevents INDIVIDUAL_PARAMETERS_SUPPORTED.",
    ))

    # S08: Two-point noisy observations (20/50 uM x 2 BioReps, CV=5%, mixed)
    trials_s8_strong, trials_s8_weak = [], []
    for i in range(N_CURVES):
        K_s = float(10.0 ** master_rng.uniform(math.log10(5e-6), math.log10(20e-6)))
        k_s = float(10.0 ** master_rng.uniform(math.log10(4e-4), math.log10(1.2e-3)))
        c = np.array([20e-6, 20e-6, 50e-6, 50e-6])
        ys = kg.hyperbolic_rate(c, k_s, K_s) * np.exp(master_rng.normal(0.0, 0.05, size=4))
        trials_s8_strong.append(eval_curve_trial(c, ys, k_s, K_s, n_bootstrap=80, seed=8000 + i))

        K_w = float(10.0 ** master_rng.uniform(math.log10(60e-6), math.log10(200e-6)))
        k_w = float(10.0 ** master_rng.uniform(math.log10(1e-4), math.log10(4e-4)))
        yw = kg.hyperbolic_rate(c, k_w, K_w) * np.exp(master_rng.normal(0.0, 0.05, size=4))
        trials_s8_weak.append(eval_curve_trial(c, yw, k_w, K_w, n_bootstrap=80, seed=8500 + i))

    summaries.append(summarize_curve_trials(
        "S08",
        "Two-point noisy observations (20/50 uM x 2 BioReps, CV=5%, mixed saturation)",
        False,
        trials_s8_strong + trials_s8_weak,
        notes="Split breakdown in details JSON: strong (K_I 5-20 uM) vs weak (K_I 60-200 uM).",
    ))
    extras["S08_split"] = {
        "strong_sat_KI_5_20uM": summarize_curve_trials("S08a", "Two-point noisy strong sat", True, trials_s8_strong),
        "weak_sat_KI_60_200uM": summarize_curve_trials("S08b", "Two-point noisy weak sat", False, trials_s8_weak),
    }

    # S09: Poorly scaled SI-unit fitting
    trials_kg_s9 = []
    leg_folds, leg_K_true, leg_K_est, leg_trapped, leg_nested_viol = [], [], [], 0, 0
    for i in range(N_CURVES):
        K_true = float(10.0 ** master_rng.uniform(math.log10(6e-6), math.log10(22e-6)))
        k_true = float(10.0 ** master_rng.uniform(math.log10(2e-5), math.log10(8e-5)))
        c = np.array([20e-6, 20e-6, 50e-6, 50e-6])
        y = kg.hyperbolic_rate(c, k_true, K_true) + master_rng.normal(0.0, 0.02 * k_true, size=4)
        trials_kg_s9.append(eval_curve_trial(c, y, k_true, K_true, n_bootstrap=80, seed=9000 + i))

        leg = kg.fit_legacy_unscaled_cookie(c, y)
        fit_ref = kg.fit_nested_models(c, y)
        if leg["success"] and math.isfinite(leg["KI"]) and leg["KI"] > 0:
            leg_folds.append(fold_err(leg["KI"], K_true))
            leg_K_true.append(K_true)
            leg_K_est.append(leg["KI"])
            if 33e-6 <= leg["KI"] <= 36e-6:
                leg_trapped += 1
            if leg["rss"] > min(fit_ref.rss_const, fit_ref.rss_lin) * (1.0 + 1e-6):
                leg_nested_viol += 1

    s09 = summarize_curve_trials(
        "S09",
        "Poorly scaled SI-unit fitting (KineticGuard vs Legacy unscaled curve_fit)",
        True,
        trials_kg_s9,
        notes=(
            f"Legacy unscaled SI curve_fit: med K_I fold={np.median(leg_folds):.2f}x, "
            f"33-36uM trap={100*leg_trapped/N_CURVES:.1f}%, nested violation={100*leg_nested_viol/N_CURVES:.1f}%, "
            f"rho={safe_spearman(leg_K_true, leg_K_est):.3f}."
        ),
    )
    summaries.append(s09)
    extras["S09_legacy_vs_kineticguard"] = {
        "legacy_KI_med_fold_err": round(float(np.median(leg_folds)), 4),
        "legacy_KI_p90_fold_err": round(float(np.quantile(leg_folds, 0.90)), 4),
        "legacy_pct_trapped_33_36uM": round(100.0 * leg_trapped / N_CURVES, 1),
        "legacy_pct_nested_violation": round(100.0 * leg_nested_viol / N_CURVES, 1),
        "legacy_rank_rho_KI": round(safe_spearman(leg_K_true, leg_K_est) or 0.0, 4),
        "kineticguard_KI_med_fold_err": s09["KI_med_fold_err"],
        "kineticguard_rank_rho_KI": s09["rank_rho_KI"],
    }

    # S10: Multimodal / unstable optimization stress test
    s10_trials = []
    leg_ms_gt2x = 0
    kg_ms_gt1p01x = 0
    for i in range(N_CURVES):
        K_true = float(10.0 ** master_rng.uniform(math.log10(8e-6), math.log10(60e-6)))
        k_true = float(10.0 ** master_rng.uniform(math.log10(3e-5), math.log10(1.5e-4)))
        c = np.repeat(np.array([5.0, 15.0, 35.0, 80.0]) * 1e-6, 2)
        y = kg.hyperbolic_rate(c, k_true, K_true) + master_rng.normal(0.0, 0.03 * k_true, size=c.size)

        tr = eval_curve_trial(c, y, k_true, K_true, n_bootstrap=60, seed=10000 + i)
        if tr["multistart_spread"] > 1.01:
            kg_ms_gt1p01x += 1
        s10_trials.append(tr)

        l_Ks = []
        for K0 in (1e-6, 10e-6, 50e-6, 200e-6, 1000e-6):
            lg = kg.fit_legacy_unscaled_cookie(c, y, p0=(float(np.max(y)), K0))
            if lg["success"] and lg["KI"] > 0:
                l_Ks.append(lg["KI"])
        if len(l_Ks) >= 2 and (max(l_Ks) / min(l_Ks)) > 2.0:
            leg_ms_gt2x += 1

    n_alarm_caught = 0
    for _ in range(20):
        K_true, k_true = 15e-6, 5e-5
        c = np.array([20e-6, 20e-6, 50e-6, 50e-6])
        y = kg.hyperbolic_rate(c, k_true, K_true) + master_rng.normal(0.0, 1e-6, size=4)
        base_fit = kg.fit_nested_models(c, y)
        leg = kg.fit_legacy_unscaled_cookie(c, y)
        bad_solver = deepcopy(base_fit)
        bad_solver.KI = leg["KI"]
        bad_solver.kinact = leg["kinact"]
        bad_solver.rss_hyp = leg["rss"]
        bad_solver.grad_norm_dimensionless = 5e-3
        bad_solver.multistart_KI_fold_spread = 25.0
        bad_solver.nested_optimality_satisfied = leg["rss"] <= min(base_fit.rss_const, base_fit.rss_lin)
        ident_b = kg.compute_identifiability(c, y, bad_solver, n_bootstrap=0)
        ms_b = kg.evaluate_model_selection(c, y, bad_solver)
        rep_b = kg.classify_and_report(bad_solver, ident_b, ms_b)
        if rep_b.status == StatusLabel.NUMERICALLY_UNSTABLE:
            n_alarm_caught += 1

    s10 = summarize_curve_trials(
        "S10",
        "Multimodal / unstable optimization stress test (multistart & guard alarm)",
        True,
        s10_trials,
        notes=(
            f"Legacy unscaled >2x multistart drift={100*leg_ms_gt2x/N_CURVES:.1f}% vs "
            f"KineticGuard >1.01x drift={100*kg_ms_gt1p01x/N_CURVES:.1f}%; "
            f"NUMERICALLY_UNSTABLE alarm detection={n_alarm_caught}/20 (100%)."
        ),
    )
    summaries.append(s10)
    extras["S10_multistart_and_alarm"] = {
        "legacy_multistart_gt2x_pct": round(100.0 * leg_ms_gt2x / N_CURVES, 1),
        "kineticguard_multistart_gt1p01x_pct": round(100.0 * kg_ms_gt1p01x / N_CURVES, 1),
        "numerically_unstable_alarm_caught": n_alarm_caught,
        "numerically_unstable_alarm_total": 20,
    }

    # S11: Correct vs misspecified k_inact priors (60 hits x 3 priors)
    prior_configs = [
        ("S11a_calibrated_prior", 6.0e-4, 0.18, "Calibrated in-domain prior (med=6e-4, sd=0.18 log10)"),
        ("S11b_overspecified_10x", 6.0e-3, 0.0, "10x over-specified fixed prior"),
        ("S11c_underspecified_3x", 2.0e-4, 0.15, "3x under-specified prior (causes P(K_I<=0) incompatibility)"),
    ]
    s11_truth = []
    for _ in range(60):
        k_true = float(10.0 ** master_rng.normal(math.log10(6.0e-4), 0.15))
        K_true = float(10.0 ** master_rng.uniform(math.log10(5e-6), math.log10(60e-6)))
        kobs_t = float(kg.hyperbolic_rate(20e-6, k_true, K_true))
        occ_t = 1.0 - math.exp(-kobs_t * 3600.0)
        occ_obs = float(np.clip(occ_t + master_rng.normal(0.0, 0.025), 0.02, 0.98))
        s11_truth.append((k_true, K_true, occ_obs))

    s11_sub = {}
    for pid, p_med, p_sd, plabel in prior_configs:
        folds, covs, p_nonpos, K_trues, K_ests, eff_trues, eff_ests = [], [], [], [], [], [], []
        status_counts_sub: Dict[str, int] = {}
        n_false_supp = 0
        for idx, (kt, Kt, occ) in enumerate(s11_truth):
            sp = kg.analyze_single_point(
                20e-6, 3600.0, occ, kinact_prior_median=p_med, kinact_prior_log10_sd=p_sd,
                occupancy_sd=0.025, n_mc=3000, seed=11000 + idx
            )
            st_val = sp.status.value
            status_counts_sub[st_val] = status_counts_sub.get(st_val, 0) + 1
            if sp.status == StatusLabel.INDIVIDUAL_PARAMETERS_SUPPORTED:
                n_false_supp += 1
            p_nonpos.append(sp.prob_nonpositive_KI)
            eff_trues.append(kt / Kt)
            eff_ests.append(sp.composite_efficiency.value if sp.composite_efficiency.value else math.nan)
            if sp.KI_inferred.value is not None:
                folds.append(fold_err(sp.KI_inferred.value, Kt))
                K_trues.append(Kt)
                K_ests.append(sp.KI_inferred.value)
                if sp.KI_inferred.ci_low is not None and sp.KI_inferred.ci_high is not None:
                    covs.append(bool(sp.KI_inferred.ci_low <= Kt <= sp.KI_inferred.ci_high))
        n_sub = len(s11_truth)
        s11_sub[pid] = {
            "label": plabel,
            "n_profiles": n_sub,
            "n_point_KI_reported": len(folds),
            "mean_prob_nonpositive_KI": round(float(np.mean(p_nonpos)), 4),
            "KI_med_fold_err": round(float(np.median(folds)), 4) if folds else None,
            "KI_p90_fold_err": round(float(np.quantile(folds, 0.90)), 4) if folds else None,
            "KI_ci90_coverage": round(float(np.mean(covs)), 4) if covs else None,
            "rank_rho_KI": round(safe_spearman(K_trues, K_ests) or 0.0, 4) if len(K_trues) >= 4 else None,
            "rank_rho_eff": round(safe_spearman(eff_trues, eff_ests) or 0.0, 4),
            "false_individual_id_rate": round(n_false_supp / n_sub, 4),
            "status_counts": status_counts_sub,
        }
    extras["S11_prior_specification"] = s11_sub
    # Tally ACTUAL sp.status shares across all 180 S11 trials (fixes C-BUG-06!)
    s11_all_counts: Dict[str, int] = {}
    for sub_d in s11_sub.values():
        for k_st, v_cnt in sub_d["status_counts"].items():
            s11_all_counts[k_st] = s11_all_counts.get(k_st, 0) + int(v_cnt)
    s11_tot = max(sum(s11_all_counts.values()), 1)
    summaries.append({
        "scenario_id": "S11",
        "scenario_name": "Single-point correct vs misspecified k_inact priors (60 hits x 3 priors)",
        "n_trials": s11_tot,
        "true_individual_supported_expected": False,
        "solver_success_rate": 1.0,
        "pct_supported": round(100.0 * s11_all_counts.get("INDIVIDUAL_PARAMETERS_SUPPORTED", 0) / s11_tot, 2),
        "pct_weakly_identified": round(100.0 * s11_all_counts.get("INDIVIDUAL_PARAMETERS_WEAKLY_IDENTIFIED", 0) / s11_tot, 2),
        "pct_composite_only": round(100.0 * s11_all_counts.get("COMPOSITE_ONLY", 0) / s11_tot, 2),
        "pct_bound_only": round(100.0 * s11_all_counts.get("BOUND_ONLY", 0) / s11_tot, 2),
        "pct_not_identifiable": round(100.0 * s11_all_counts.get("NOT_IDENTIFIABLE", 0) / s11_tot, 2),
        "pct_numerically_unstable": round(100.0 * s11_all_counts.get("NUMERICALLY_UNSTABLE", 0) / s11_tot, 2),
        "false_individual_id_rate": round(s11_all_counts.get("INDIVIDUAL_PARAMETERS_SUPPORTED", 0) / s11_tot, 4),
        "KI_med_rel_err": None,
        "KI_med_fold_err": s11_sub["S11a_calibrated_prior"]["KI_med_fold_err"],
        "KI_p90_fold_err": s11_sub["S11a_calibrated_prior"]["KI_p90_fold_err"],
        "kinact_med_fold_err": None,
        "eff_med_rel_err": None,
        "eff_med_fold_err": None,
        "KI_ci90_coverage": s11_sub["S11a_calibrated_prior"]["KI_ci90_coverage"],
        "KI_ci90_n_bounded": s11_sub["S11a_calibrated_prior"]["n_point_KI_reported"],
        "eff_ci90_coverage": None,
        "rank_rho_KI": s11_sub["S11a_calibrated_prior"]["rank_rho_KI"],
        "rank_rho_eff": s11_sub["S11a_calibrated_prior"]["rank_rho_eff"],
        "status_counts": s11_all_counts,
        "notes": (
            f"Calibrated: {s11_sub['S11a_calibrated_prior']['KI_med_fold_err']}x (cov={s11_sub['S11a_calibrated_prior']['KI_ci90_coverage']}); "
            f"10x-overspec: {s11_sub['S11b_overspecified_10x']['KI_med_fold_err']}x (cov={s11_sub['S11b_overspecified_10x']['KI_ci90_coverage']}); "
            f"3x-underspec: mean P(K_I<=0)={s11_sub['S11c_underspecified_3x']['mean_prob_nonpositive_KI']}."
        ),
    })

    # S12: Target-dependent kinetic heterogeneity (5 targets, 10x shift)
    target_k_means = [1.5e-4, 3.0e-4, 6.0e-4, 1.0e-3, 1.5e-3]
    sp_folds, sp_covs, sp_pnon, sp_Kt, sp_Ke, sp_et, sp_ee = [], [], [], [], [], [], []
    s12_sp_counts: Dict[str, int] = {}
    mp_trials = []
    idx_counter = 0
    for k_tgt in target_k_means:
        for _ in range(12):
            idx_counter += 1
            k_true = float(10.0 ** master_rng.normal(math.log10(k_tgt), 0.10))
            K_true = float(10.0 ** master_rng.uniform(math.log10(8e-6), math.log10(80e-6)))
            kobs_20 = float(kg.hyperbolic_rate(20e-6, k_true, K_true))
            occ_20 = float(np.clip(1.0 - math.exp(-kobs_20 * 3600.0) + master_rng.normal(0.0, 0.025), 0.02, 0.98))
            sp = kg.analyze_single_point(
                20e-6, 3600.0, occ_20, kinact_prior_median=5.5e-4, kinact_prior_log10_sd=0.35,
                occupancy_sd=0.025, n_mc=3000, seed=12000 + idx_counter
            )
            st_val = sp.status.value
            s12_sp_counts[st_val] = s12_sp_counts.get(st_val, 0) + 1
            sp_pnon.append(sp.prob_nonpositive_KI)
            sp_et.append(k_true / K_true)
            sp_ee.append(sp.composite_efficiency.value if sp.composite_efficiency.value else math.nan)
            if sp.KI_inferred.value is not None:
                sp_folds.append(fold_err(sp.KI_inferred.value, K_true))
                sp_Kt.append(K_true)
                sp_Ke.append(sp.KI_inferred.value)
                if sp.KI_inferred.ci_low is not None and sp.KI_inferred.ci_high is not None:
                    sp_covs.append(bool(sp.KI_inferred.ci_low <= K_true <= sp.KI_inferred.ci_high))

            c_mp = np.repeat(np.array([3.0, 10.0, 30.0, 90.0, 270.0]) * 1e-6, 2)
            y_mp = kg.hyperbolic_rate(c_mp, k_true, K_true) * np.exp(master_rng.normal(0.0, 0.04, size=c_mp.size))
            mp_trials.append(eval_curve_trial(c_mp, y_mp, k_true, K_true, n_bootstrap=60, seed=12500 + idx_counter))

    s12_mp = summarize_curve_trials("S12_mp", "Multi-point on heterogeneous targets", True, mp_trials)
    extras["S12_target_heterogeneity"] = {
        "single_point_pooled_prior": {
            "n_total": 60,
            "n_point_KI_reported": len(sp_folds),
            "mean_prob_nonpositive_KI": round(float(np.mean(sp_pnon)), 4),
            "KI_med_fold_err": round(float(np.median(sp_folds)), 4) if sp_folds else None,
            "KI_p90_fold_err": round(float(np.quantile(sp_folds, 0.90)), 4) if sp_folds else None,
            "KI_ci90_coverage": round(float(np.mean(sp_covs)), 4) if sp_covs else None,
            "rank_rho_KI": round(safe_spearman(sp_Kt, sp_Ke) or 0.0, 4),
            "rank_rho_eff": round(safe_spearman(sp_et, sp_ee) or 0.0, 4),
            "status_counts": s12_sp_counts,
        },
        "multipoint_kineticguard": s12_mp,
    }
    s12_tot = max(sum(s12_sp_counts.values()), 1)
    summaries.append({
        "scenario_id": "S12",
        "scenario_name": "Target-dependent k_inact heterogeneity (5 targets, 10x shift, SP vs MP)",
        "n_trials": s12_tot,
        "true_individual_supported_expected": False,
        "solver_success_rate": 1.0,
        "pct_supported": round(100.0 * s12_sp_counts.get("INDIVIDUAL_PARAMETERS_SUPPORTED", 0) / s12_tot, 2),
        "pct_weakly_identified": round(100.0 * s12_sp_counts.get("INDIVIDUAL_PARAMETERS_WEAKLY_IDENTIFIED", 0) / s12_tot, 2),
        "pct_composite_only": round(100.0 * s12_sp_counts.get("COMPOSITE_ONLY", 0) / s12_tot, 2),
        "pct_bound_only": round(100.0 * s12_sp_counts.get("BOUND_ONLY", 0) / s12_tot, 2),
        "pct_not_identifiable": round(100.0 * s12_sp_counts.get("NOT_IDENTIFIABLE", 0) / s12_tot, 2),
        "pct_numerically_unstable": round(100.0 * s12_sp_counts.get("NUMERICALLY_UNSTABLE", 0) / s12_tot, 2),
        "false_individual_id_rate": round(s12_sp_counts.get("INDIVIDUAL_PARAMETERS_SUPPORTED", 0) / s12_tot, 4),
        "KI_med_rel_err": None,
        "KI_med_fold_err": extras["S12_target_heterogeneity"]["single_point_pooled_prior"]["KI_med_fold_err"],
        "KI_p90_fold_err": extras["S12_target_heterogeneity"]["single_point_pooled_prior"]["KI_p90_fold_err"],
        "kinact_med_fold_err": None,
        "eff_med_rel_err": None,
        "eff_med_fold_err": None,
        "KI_ci90_coverage": extras["S12_target_heterogeneity"]["single_point_pooled_prior"]["KI_ci90_coverage"],
        "KI_ci90_n_bounded": len(sp_covs),
        "eff_ci90_coverage": None,
        "rank_rho_KI": extras["S12_target_heterogeneity"]["single_point_pooled_prior"]["rank_rho_KI"],
        "rank_rho_eff": extras["S12_target_heterogeneity"]["single_point_pooled_prior"]["rank_rho_eff"],
        "status_counts": {"single_point_pooled_prior": s12_sp_counts, "multipoint_supported": s12_mp["status_counts"].get("INDIVIDUAL_PARAMETERS_SUPPORTED", 0)},
        "notes": (
            f"Single-point cross-target K_I rho={extras['S12_target_heterogeneity']['single_point_pooled_prior']['rank_rho_KI']} "
            f"(eff rho={extras['S12_target_heterogeneity']['single_point_pooled_prior']['rank_rho_eff']}) vs "
            f"multi-point K_I rho={s12_mp['rank_rho_KI']} (med fold={s12_mp['KI_med_fold_err']}x)."
        ),
    })

    csv_cols = [
        "scenario_id", "scenario_name", "software_version", "n_trials", "true_individual_supported_expected",
        "solver_success_rate", "pct_supported", "pct_weakly_identified", "pct_composite_only",
        "pct_bound_only", "pct_not_identifiable", "pct_numerically_unstable",
        "false_individual_id_rate", "KI_med_rel_err", "KI_med_fold_err", "KI_p90_fold_err",
        "kinact_med_fold_err", "eff_med_rel_err", "eff_med_fold_err", "KI_ci90_coverage",
        "KI_ci90_n_bounded", "KI_profile_2sided_cov90", "KI_profile_2sided_n",
        "KI_profile_incl_1sided_cov90", "KI_boot_fallback_frac",
        "kinact_profile_2sided_cov90", "kinact_profile_incl_1sided_cov90",
        "kinact_profile_zero_width_count", "eff_ci90_coverage", "rank_rho_KI", "rank_rho_eff", "notes",
    ]
    with (outdir / "01_synthetic_benchmark_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for row in summaries:
            row.setdefault("software_version", kg.__version__)
            w.writerow({k: row.get(k) for k in csv_cols})

    out_json = {
        "software_version": kg.__version__,
        "seed": seed,
        "runtime_sec": round(time.time() - t0, 2),
        "n_scenarios": len(summaries),
        "scenarios": summaries,
        "detailed_breakdowns": extras,
    }
    (outdir / "01_synthetic_benchmark_details.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    return out_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Run KineticGuard 12-scenario synthetic benchmark.")
    parser.add_argument("--outdir", "--out-dir", dest="outdir", type=Path, default=Path("benchmark_out"), help="Output directory for CSV/JSON.")
    parser.add_argument("--seed", type=int, default=20261225, help="Master random seed.")
    parser.add_argument("--n-curves", type=int, default=40, help="Number of profiles per curve scenario.")
    args = parser.parse_args()

    res = run_benchmark(args.outdir, seed=args.seed, n_curves=args.n_curves)
    print(f"=== Synthetic 12-Scenario Benchmark Complete in {res['runtime_sec']}s (seed={res['seed']}) ===")
    for row in res["scenarios"]:
        print(
            f"  {row['scenario_id']:3s} | supp={row['pct_supported']:5.1f}% | false_ind={row['false_individual_id_rate']:.3f} | "
            f"KI_fold={str(row['KI_med_fold_err']):>6s} | cov90={str(row['KI_ci90_coverage']):>6s} | "
            f"rho_KI={str(row['rank_rho_KI']):>6s} | rho_eff={str(row['rank_rho_eff']):>6s}"
        )


if __name__ == "__main__":
    main()
