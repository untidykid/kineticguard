"""
Module B: Structural vs Practical Identifiability Diagnostics.

Separates:
  - Structural identifiability (model/design geometry under noiseless data)
  - Practical identifiability (finite-sample curvature, collinearity, profile
    likelihood boundedness, replicate-aware uncertainty, and saturation coverage)

Revision v0.1.1.dev0 fixes:
  - B-01 / C-12: Exact continuous inner K_I minimization (`minimize_scalar` +
    `brentq`) in 1D k_inact profile likelihood, fixing the v0.1.0 coarse-grid
    zero-width CI collapse on S01.
  - B-03 / C-BUG-01: Scale-invariant concentration clustering & biorep collapse.
  - B-04: Small-df chi^2_df-scaled parametric bootstrap uncertainty propagation
    for empirical sigma_hat when noise_sd/noise_cv are not externally fixed.
  - C-BUG-03: Unified BioRep-collapsed likelihood compatibility with pipeline.py.
  - C-BUG-04: Explicit handling of exact noiseless multi-point hyperbolic curves
    (df >= 1, RSS ~ 0) with degenerate zero-variance warning instead of false
    "profile likelihood unbounded" downgrade.
  - C-BUG-10: Missing `Any` import and comprehensive input validation.
"""
from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import chi2, f as f_dist

from .semantics import IdentifiabilityDiagnostics, SolverResult
from .solver import (
    cluster_unique_concentrations,
    fit_nested_models,
    hyperbolic_rate,
    validate_and_collapse_bioreps,
)


def _collapse_by_biorep(
    c: np.ndarray,
    y: np.ndarray,
    biorep_ids: Optional[Sequence[Any]],
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Collapse technical injections to independent biological-replicate means at
    each (concentration cluster, biorep_id) cell using scale-invariant clustering.
    """
    return validate_and_collapse_bioreps(c, y, biorep_ids, rtol=1e-9)


def _profile_KI_curve(
    c: np.ndarray,
    y: np.ndarray,
    KI_grid: np.ndarray,
) -> np.ndarray:
    """Exact closed-form 1D profile RSS over K_I (optimizing k_inact >= 0 analytically)."""
    basis = c[None, :] / (KI_grid[:, None] + c[None, :])
    num = basis @ y
    den = np.sum(basis ** 2, axis=1)
    k_hat = np.maximum(0.0, num / np.maximum(den, 1e-300))
    pred = k_hat[:, None] * basis
    return np.sum((pred - y[None, :]) ** 2, axis=1)


def _profile_kinact_point_exact(
    c: np.ndarray,
    y: np.ndarray,
    kval: float,
    logK_coarse: np.ndarray,
    basis_coarse: np.ndarray,
) -> float:
    """
    Exact continuous 1D profile RSS at fixed k_inact = kval:
        min_{K_I in [K_lo, K_hi]} sum_i (kval * c_i / (K_I + c_i) - y_i)^2
    Uses a uniform log-spaced coarse scan to locate the global basin, then
    refines continuously via bounded Brent minimization (`minimize_scalar`)
    over a guaranteed non-degenerate bracket around the coarse minimizer
    (preventing near-duplicate grid-point bracket collapse).
    """
    pred_coarse = kval * basis_coarse
    rss_coarse = np.sum((pred_coarse - y[None, :]) ** 2, axis=1)
    idx0 = int(np.argmin(rss_coarse))
    logK_min = float(logK_coarse[0])
    logK_max = float(logK_coarse[-1])
    center_logK = float(logK_coarse[idx0])
    half_span = max(
        float(logK_coarse[min(logK_coarse.size - 1, idx0 + 1)] - logK_coarse[max(0, idx0 - 1)]),
        0.5,
    )
    lo_b = max(logK_min, center_logK - half_span)
    hi_b = min(logK_max, center_logK + half_span)

    def _obj(logK: float) -> float:
        K = math.exp(logK)
        diff = (kval * c) / (K + c) - y
        return float(np.dot(diff, diff))

    if hi_b > lo_b:
        res = minimize_scalar(_obj, bounds=(lo_b, hi_b), method="bounded", options={"xatol": 1e-11})
        return float(min(rss_coarse[idx0], res.fun))
    return float(rss_coarse[idx0])


def compute_identifiability(
    c: Sequence[float],
    y: Sequence[float],
    solver_result: SolverResult,
    biorep_ids: Optional[Sequence[Any]] = None,
    noise_sd: Optional[float] = None,
    noise_cv: Optional[float] = None,
    max_observed_occupancy: Optional[float] = None,
    ci_level: float = 0.90,
    n_bootstrap: int = 200,
    seed: int = 20261225,
    raw_n_total: Optional[int] = None,
) -> IdentifiabilityDiagnostics:
    """
    Compute full structural and practical identifiability diagnostics for a
    covalent k_obs(c) curve.
    """
    # Defensive input validation (fixes C-BUG-10)
    if not (isinstance(ci_level, (int, float)) and math.isfinite(ci_level) and 0.0 < ci_level < 1.0):
        raise ValueError("ci_level must be a finite number strictly between 0 and 1.")
    if not isinstance(n_bootstrap, (int, np.integer)) or int(n_bootstrap) < 0:
        raise ValueError("n_bootstrap must be a non-negative integer.")
    if noise_sd is not None and (not math.isfinite(noise_sd) or noise_sd <= 0.0):
        raise ValueError("noise_sd must be strictly positive and finite when provided.")
    if noise_cv is not None and (not math.isfinite(noise_cv) or noise_cv <= 0.0):
        raise ValueError("noise_cv must be strictly positive and finite when provided.")

    c_arr = np.asarray(c, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if c_arr.shape != y_arr.shape or c_arr.ndim != 1 or c_arr.size == 0:
        raise ValueError("Concentrations c and rates y must be non-empty 1D arrays of identical length.")
    if np.any(~np.isfinite(c_arr)) or np.any(~np.isfinite(y_arr)):
        raise ValueError("Inputs c and y must contain only finite numeric values.")
    if np.any(c_arr <= 0.0):
        raise ValueError("All concentrations c must be strictly positive (> 0).")

    warnings_list: List[str] = []
    n_total = int(raw_n_total) if raw_n_total is not None else int(c_arr.size)

    # Purely relative scale-invariant unique concentration count (fixes B-03 / C-BUG-01)
    uniq_c, _ = cluster_unique_concentrations(c_arr, rtol=1e-9)
    n_unique_c = len(uniq_c)

    # Independent biological observation collapse
    c_ind, y_ind, n_indep = _collapse_by_biorep(c_arr, y_arr, biorep_ids)
    # If caller passed biorep_ids directly (outside pipeline.py) with technical collapse,
    # ensure solver_ind matches the collapsed biological likelihood (fixes B-06 / C-BUG-03)
    if biorep_ids is not None and n_indep < int(c_arr.size):
        ind_solver = fit_nested_models(c_ind, y_ind)
    else:
        ind_solver = solver_result

    n_mean_params = 2
    n_lik_params = 3  # (k_inact, K_I, sigma^2)
    df_total = n_total - n_mean_params
    df_indep = n_indep - n_mean_params

    # 1. Structural identifiability (noiseless model geometry)
    if n_unique_c < 2:
        struct_ok = False
        struct_reason = (
            f"Only {n_unique_c} distinct concentration(s); a 2-parameter hyperbolic curve "
            "requires at least 2 distinct positive concentrations for structural identifiability."
        )
        warnings_list.append(struct_reason)
    elif ind_solver.boundary_type == "zero_limit":
        struct_ok = False
        struct_reason = "All observed rates are non-positive; zero-signal data cannot identify hyperbolic parameters."
        warnings_list.append(struct_reason)
    else:
        struct_ok = True
        if n_unique_c == 2:
            struct_reason = (
                "Structurally identifiable under noiseless interior data (2 distinct concentrations "
                "uniquely solve 2 unknowns), but provides zero curvature redundancy for model validation."
            )
        else:
            struct_reason = (
                f"Structurally identifiable ({n_unique_c} distinct positive concentrations provide "
                f"{n_unique_c - 2} concentration-level curvature degree(s) of freedom)."
            )

    # 2. Local log-parameter Jacobian J at independent design
    k_hat = ind_solver.kinact
    K_hat = ind_solver.KI
    c_max = float(np.max(c_ind))
    c_min = float(np.min(c_ind))
    y_scale = max(ind_solver.y_scale, 1e-30)

    is_exact_noiseless_interior = False
    if (
        struct_ok
        and np.isfinite(k_hat)
        and np.isfinite(K_hat)
        and k_hat > 0.0
        and K_hat > 0.0
        and not ind_solver.is_boundary_regime
    ):
        denom = K_hat + c_ind
        f_hat = (k_hat * c_ind) / denom
        J_log = np.empty((c_ind.size, 2), dtype=float)
        J_log[:, 0] = f_hat
        J_log[:, 1] = -f_hat * (K_hat / denom)
        J_dimless = J_log / y_scale

        sv = np.linalg.svd(J_dimless, compute_uv=False)
        sv_list = [float(s) for s in sv]
        j_rank = int(np.sum(sv > 1e-10 * max(sv[0], 1e-300)))
        cond_num = float(sv[0] / sv[1]) if (sv.size >= 2 and sv[1] > 1e-300) else math.inf

        rss_ind = float(np.sum((f_hat - y_ind) ** 2))
        rss_red_ind = min(ind_solver.rss_const, ind_solver.rss_lin)
        is_exact_noiseless_interior = (
            df_indep >= 1
            and noise_sd is None
            and noise_cv is None
            and rss_ind <= 1e-30 * (y_scale ** 2)
            and rss_red_ind > 1e-18 * (y_scale ** 2)
        )

        sigma2_est: Optional[float] = None
        if noise_sd is not None:
            sigma2_est = float(noise_sd ** 2)
        elif noise_cv is not None:
            sig_i = noise_cv * np.maximum(f_hat, 0.05 * y_scale)
            W_inv = 1.0 / (sig_i ** 2)
            FIM = (J_log.T * W_inv) @ J_log
            sigma2_est = -1.0  # sentinel for weighted FIM
        elif df_indep >= 1 and rss_ind > 1e-30 * (y_scale ** 2):
            sigma2_est = rss_ind / float(df_indep)
        elif is_exact_noiseless_interior:
            sigma2_est = 0.0
            warnings_list.append(
                "Exact noiseless multi-point fit (RSS ~ 0): profile confidence intervals degenerate to "
                "point estimates [hat, hat]; supply noise_sd/noise_cv or experimental replicates for empirical uncertainty."
            )
        else:
            warnings_list.append(
                f"Residual variance is undefined (independent df={df_indep}, RSS={rss_ind:.2e}) and no external "
                "noise model was provided; analytical CRLB standard errors cannot be estimated."
            )

        jtj = J_dimless.T @ J_dimless
        if j_rank == 2 and np.linalg.cond(jtj) < 1e24:
            inv_jtj = np.linalg.inv(jtj)
            param_corr = float(inv_jtj[0, 1] / math.sqrt(max(inv_jtj[0, 0] * inv_jtj[1, 1], 1e-300)))
        else:
            param_corr = None

        if j_rank == 2 and sigma2_est is not None:
            if sigma2_est == -1.0:
                cov_log = np.linalg.inv(FIM)
            elif sigma2_est == 0.0:
                cov_log = np.zeros((2, 2), dtype=float)
            else:
                cov_log = sigma2_est * np.linalg.inv(J_log.T @ J_log)
            if np.all(np.isfinite(cov_log)) and cov_log[0, 0] >= 0.0 and cov_log[1, 1] >= 0.0:
                crlb_k = float(math.sqrt(cov_log[0, 0]))
                crlb_K = float(math.sqrt(cov_log[1, 1]))
                var_eff = max(0.0, float(cov_log[0, 0] + cov_log[1, 1] - 2.0 * cov_log[0, 1]))
                crlb_eff = float(math.sqrt(var_eff))
            else:
                crlb_k = crlb_K = crlb_eff = None
        else:
            crlb_k = crlb_K = crlb_eff = None

        sat_cmax = float(c_max / (K_hat + c_max))
        cmax_over_KI = float(c_max / K_hat)
    else:
        sv_list = [0.0, 0.0]
        j_rank = 1 if (struct_ok and ind_solver.boundary_type in ("lin_limit", "const_limit")) else 0
        cond_num = math.inf
        param_corr = None
        crlb_k = crlb_K = crlb_eff = None
        sat_cmax = None
        cmax_over_KI = None
        if ind_solver.is_boundary_regime:
            warnings_list.append(
                f"Point estimate lies on boundary ({ind_solver.boundary_type}); local hyperbolic Jacobian is singular."
            )

    # 3. Profile Likelihood Diagnostics (exact 1D profile over K_I and exact continuous profile over k_inact)
    prof_K_ci: Optional[Tuple[Optional[float], Optional[float]]] = None
    prof_K_low_ok = False
    prof_K_high_ok = False
    prof_k_ci: Optional[Tuple[Optional[float], Optional[float]]] = None
    prof_k_low_ok = False
    prof_k_high_ok = False

    if struct_ok and n_indep >= 2:
        rss_best_ind = min(ind_solver.rss_hyp, ind_solver.rss_const, ind_solver.rss_lin)
        k_ref_ind = k_hat if (np.isfinite(k_hat) and k_hat > 0) else max(float(np.max(np.abs(y_ind))), 1e-30)

        if is_exact_noiseless_interior:
            # Fixes C-BUG-04: exact zero-noise multi-point curve degenerates cleanly to [hat, hat]
            prof_K_ci = (float(K_hat), float(K_hat))
            prof_K_low_ok = True
            prof_K_high_ok = True
            prof_k_ci = (float(k_hat), float(k_hat))
            prof_k_low_ok = True
            prof_k_high_ok = True
            rss_thresh = None
        else:
            rss_thresh = None
            if df_indep >= 1 and rss_best_ind > 1e-30 * (y_scale ** 2):
                f_crit = float(f_dist.ppf(ci_level, 1, df_indep))
                rss_thresh = rss_best_ind * (1.0 + f_crit / float(df_indep))
            elif noise_sd is not None:
                rss_thresh = rss_best_ind + (noise_sd ** 2) * float(chi2.ppf(ci_level, 1))
            elif noise_cv is not None:
                sig_ref = noise_cv * max(float(np.mean(np.abs(y_ind))), 0.1 * y_scale)
                rss_thresh = rss_best_ind + (sig_ref ** 2) * float(chi2.ppf(ci_level, 1))

        if rss_thresh is not None:
            KI_lo_bound = c_min * 1e-4
            KI_hi_bound = c_max * 1e4
            g_broad = np.geomspace(KI_lo_bound, KI_hi_bound, 241)
            k_center = K_hat if (np.isfinite(K_hat) and KI_lo_bound < K_hat < KI_hi_bound) else math.sqrt(c_min * c_max)
            g_local = np.geomspace(max(KI_lo_bound, k_center * 0.05), min(KI_hi_bound, k_center * 20.0), 161)
            KI_grid = np.unique(np.concatenate([g_broad, g_local, np.array([k_center])]))
            prof_K_rss = _profile_KI_curve(c_ind, y_ind, KI_grid)
            min_idx = int(np.argmin(prof_K_rss))
            min_grid_rss = float(prof_K_rss[min_idx])
            rss_thresh_eff = max(rss_thresh, min_grid_rss * (1.0 + 1e-12))

            def _prof_K_diff(logK: float) -> float:
                val = float(_profile_KI_curve(c_ind, y_ind, np.array([math.exp(logK)]))[0])
                return val - rss_thresh_eff

            low_val: Optional[float] = None
            for idx in range(min_idx, 0, -1):
                if prof_K_rss[idx - 1] > rss_thresh_eff and prof_K_rss[idx] <= rss_thresh_eff:
                    try:
                        root = brentq(_prof_K_diff, math.log(KI_grid[idx - 1]), math.log(KI_grid[idx]), xtol=1e-10)
                        low_val = float(math.exp(root))
                    except Exception:
                        low_val = float(KI_grid[idx - 1])
                    break
            high_val: Optional[float] = None
            for idx in range(min_idx, KI_grid.size - 1):
                if prof_K_rss[idx] <= rss_thresh_eff and prof_K_rss[idx + 1] > rss_thresh_eff:
                    try:
                        root = brentq(_prof_K_diff, math.log(KI_grid[idx]), math.log(KI_grid[idx + 1]), xtol=1e-10)
                        high_val = float(math.exp(root))
                    except Exception:
                        high_val = float(KI_grid[idx + 1])
                    break
            prof_K_low_ok = low_val is not None
            prof_K_high_ok = high_val is not None
            prof_K_ci = (low_val, high_val)

            # Exact continuous 1D profile likelihood for k_inact (fixes B-01 & C-12!)
            k_lo = max(float(np.max(np.abs(y_ind))) * 1e-2, 1e-30)
            k_hi = max(k_ref_ind, float(np.max(np.abs(y_ind)))) * 1e3
            gk_broad = np.geomspace(k_lo, k_hi, 49)
            gk_local = np.geomspace(max(k_lo, k_ref_ind * 0.2), min(k_hi, k_ref_ind * 5.0), 49)
            gk_fine = np.geomspace(max(k_lo, k_ref_ind * 0.85), min(k_hi, k_ref_ind * 1.15), 25)
            k_grid = np.unique(np.concatenate([gk_broad, gk_local, gk_fine, np.array([k_ref_ind])]))

            # Uniform log-spaced K_I coarse basis + k_center anchor (avoids colliding grid-point brackets)
            KI_coarse = np.unique(np.concatenate([np.geomspace(KI_lo_bound, KI_hi_bound, 121), np.array([k_center])]))
            logK_coarse = np.log(KI_coarse)
            basis_coarse = c_ind[None, :] / (KI_coarse[:, None] + c_ind[None, :])

            prof_k_rss = np.array(
                [_profile_kinact_point_exact(c_ind, y_ind, float(kv), logK_coarse, basis_coarse) for kv in k_grid],
                dtype=float,
            )
            k_min_idx = int(np.argmin(prof_k_rss))
            min_k_rss = float(prof_k_rss[k_min_idx])
            rss_thresh_k = max(rss_thresh, min_k_rss * (1.0 + 1e-12))

            def _prof_k_diff(logk: float) -> float:
                return _profile_kinact_point_exact(c_ind, y_ind, math.exp(logk), logK_coarse, basis_coarse) - rss_thresh_k

            k_low_val: Optional[float] = None
            for idx in range(k_min_idx, 0, -1):
                if prof_k_rss[idx - 1] > rss_thresh_k and prof_k_rss[idx] <= rss_thresh_k:
                    try:
                        root = brentq(_prof_k_diff, math.log(k_grid[idx - 1]), math.log(k_grid[idx]), xtol=1e-10)
                        k_low_val = float(math.exp(root))
                    except Exception:
                        k_low_val = float(k_grid[idx - 1])
                    break
            k_high_val: Optional[float] = None
            for idx in range(k_min_idx, k_grid.size - 1):
                if prof_k_rss[idx] <= rss_thresh_k and prof_k_rss[idx + 1] > rss_thresh_k:
                    try:
                        root = brentq(_prof_k_diff, math.log(k_grid[idx]), math.log(k_grid[idx + 1]), xtol=1e-10)
                        k_high_val = float(math.exp(root))
                    except Exception:
                        k_high_val = float(k_grid[idx + 1])
                    break
            prof_k_low_ok = k_low_val is not None
            prof_k_high_ok = k_high_val is not None
            prof_k_ci = (k_low_val, k_high_val)

    # 4. Seeded Practical Uncertainty Bootstrap (chi2_df-calibrated for empirical sigma_hat; fixes B-04)
    boot_K_ci = boot_k_ci = boot_eff_ci = None
    boot_K_width = None
    boot_interior_frac = None

    if struct_ok and n_bootstrap > 0 and not ind_solver.is_boundary_regime:
        boot_sigma: Optional[np.ndarray] = None
        use_chi2_scaling = False
        f_ind = hyperbolic_rate(c_ind, k_hat, K_hat)
        rss_ind_b = float(np.sum((f_ind - y_ind) ** 2))
        if noise_sd is not None:
            boot_sigma = np.full(c_ind.size, float(noise_sd), dtype=float)
        elif noise_cv is not None:
            boot_sigma = noise_cv * np.maximum(f_ind, 0.05 * y_scale)
        elif df_indep >= 1 and rss_ind_b > 1e-30 * (y_scale ** 2):
            boot_sigma = np.full(c_ind.size, math.sqrt(rss_ind_b / float(df_indep)), dtype=float)
            use_chi2_scaling = True

        if boot_sigma is not None:
            rng = np.random.default_rng(seed)
            K_draws: List[float] = []
            k_draws: List[float] = []
            eff_draws: List[float] = []
            n_int = 0
            for _ in range(int(n_bootstrap)):
                if use_chi2_scaling:
                    # Pivotal Student-t variance propagation: sigma* = s_hat * sqrt(df / chi2_df)
                    chi2_draw = float(rng.chisquare(df_indep))
                    scale_factor = math.sqrt(float(df_indep) / max(chi2_draw, 1e-6))
                    sigma_draw = boot_sigma * scale_factor
                else:
                    sigma_draw = boot_sigma
                y_sim = f_ind + rng.normal(0.0, sigma_draw)
                if np.all(y_sim <= 0.0):
                    continue
                b_fit = fit_nested_models(
                    c_ind,
                    y_sim,
                    multistart_K_multipliers=(0.1, 1.0, 10.0),
                    tol=1e-10,
                    max_nfev=400,
                )
                if b_fit.converged and not b_fit.is_boundary_regime and np.isfinite(b_fit.KI) and b_fit.KI > 0:
                    n_int += 1
                    K_draws.append(b_fit.KI)
                    k_draws.append(b_fit.kinact)
                    eff_draws.append(b_fit.efficiency)
                elif b_fit.boundary_type == "lin_limit" and b_fit.eff_lin > 0:
                    eff_draws.append(b_fit.eff_lin)

            boot_interior_frac = float(n_int / int(n_bootstrap))
            alpha = 1.0 - ci_level
            if len(K_draws) >= max(20, int(0.5 * int(n_bootstrap))):
                klo, khi = np.quantile(K_draws, [alpha / 2.0, 1.0 - alpha / 2.0])
                boot_K_ci = (float(klo), float(khi))
                boot_K_width = float(khi / max(klo, 1e-300))
                kalo, kahi = np.quantile(k_draws, [alpha / 2.0, 1.0 - alpha / 2.0])
                boot_k_ci = (float(kalo), float(kahi))
            if len(eff_draws) >= max(20, int(0.5 * int(n_bootstrap))):
                elo, ehi = np.quantile(eff_draws, [alpha / 2.0, 1.0 - alpha / 2.0])
                boot_eff_ci = (float(elo), float(ehi))

    # 5. Practical identifiability verdict
    prac_reasons: List[str] = []
    if not struct_ok:
        prac_ok = False
        prac_reasons.append("Structurally unidentifiable design.")
    elif ind_solver.is_boundary_regime:
        prac_ok = False
        prac_reasons.append(f"Solution collapsed to {ind_solver.boundary_type} boundary.")
    elif df_indep <= 0 and noise_sd is None and noise_cv is None:
        prac_ok = False
        prac_reasons.append(
            f"Zero independent residual degrees of freedom (df={df_indep}) without external noise calibration; "
            "practical identifiability cannot be verified."
        )
    else:
        fail_flags = []
        if not prof_K_low_ok or not prof_K_high_ok:
            fail_flags.append(
                f"1D profile likelihood for K_I is unbounded (bounded_low={prof_K_low_ok}, bounded_high={prof_K_high_ok})"
            )
        if cond_num > 50.0:
            fail_flags.append(f"Ill-conditioned log-Jacobian (kappa={cond_num:.1f} > 50)")
        if crlb_K is not None and crlb_K > 1.0:
            fail_flags.append(f"CRLB relative SE for K_I exceeds 100% ({crlb_K * 100:.1f}%)")
        if boot_interior_frac is not None and boot_interior_frac < 0.75:
            fail_flags.append(f"Only {boot_interior_frac * 100:.1f}% of noisy bootstrap resamples stay interior")
        if boot_K_width is not None and boot_K_width > 10.0:
            fail_flags.append(f"Bootstrap 90% K_I CI spans {boot_K_width:.1f}x (> 10x)")
        if ind_solver.multistart_KI_fold_spread > 1.25:
            fail_flags.append(f"Multistart K_I spread = {ind_solver.multistart_KI_fold_spread:.2f}x")

        if fail_flags:
            prac_ok = False
            prac_reasons.extend(fail_flags)
            warnings_list.extend(fail_flags)
        else:
            prac_ok = True
            if is_exact_noiseless_interior:
                prac_reasons.append(
                    f"Exact noiseless multi-point hyperbolic fit (kappa={cond_num:.1f}, "
                    f"c_max/K_I={cmax_over_KI:.2f}; degenerate zero empirical variance)."
                )
            else:
                prac_reasons.append(
                    f"Both K_I and k_inact are practically identifiable (kappa={cond_num:.1f}, "
                    f"profile K_I bounded={prof_K_low_ok and prof_K_high_ok}, "
                    f"c_max/K_I={cmax_over_KI:.2f})."
                )

    return IdentifiabilityDiagnostics(
        n_total_obs=n_total,
        n_unique_concentrations=n_unique_c,
        n_independent_obs=n_indep,
        n_mean_params=n_mean_params,
        n_likelihood_params=n_lik_params,
        residual_df_total=df_total,
        residual_df_independent=df_indep,
        structural_identifiable=struct_ok,
        structural_reason=struct_reason,
        jacobian_rank=j_rank,
        jacobian_singular_values=sv_list,
        condition_number=cond_num,
        param_correlation_log=param_corr,
        crlb_rse_kinact=crlb_k,
        crlb_rse_KI=crlb_K,
        crlb_rse_eff=crlb_eff,
        bootstrap_KI_ci90=boot_K_ci,
        bootstrap_kinact_ci90=boot_k_ci,
        bootstrap_eff_ci90=boot_eff_ci,
        bootstrap_KI_fold_width=boot_K_width,
        bootstrap_interior_fraction=boot_interior_frac,
        profile_KI_ci90=prof_K_ci,
        profile_KI_bounded_low=prof_K_low_ok,
        profile_KI_bounded_high=prof_K_high_ok,
        profile_kinact_ci90=prof_k_ci,
        profile_kinact_bounded_low=prof_k_low_ok,
        profile_kinact_bounded_high=prof_k_high_ok,
        max_concentration=c_max,
        estimated_saturation_at_cmax=sat_cmax,
        estimated_cmax_over_KI=cmax_over_KI,
        max_observed_occupancy=max_observed_occupancy,
        starting_value_KI_fold_spread=ind_solver.multistart_KI_fold_spread,
        practical_identifiable=prac_ok,
        practical_reason="; ".join(prac_reasons),
        warnings=warnings_list,
        min_concentration=c_min,
    )
