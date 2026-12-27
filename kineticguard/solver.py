"""
Module A: Dimensionless Scaled, Multistart & Analytical Covalent Kinetic Solver.

Fits the two-step irreversible covalent inactivation rate law:
    k_obs(c) = k_inact * c / (K_I + c),    k_inact > 0, K_I > 0

alongside its nested reduced models:
    - Zero:     k_obs(c) = 0
    - Linear:   k_obs(c) = (k_inact / K_I) * c          (K_I -> infinity limit)
    - Constant: k_obs(c) = k_inact                      (K_I -> 0+ saturation limit)

Revision v0.1.1.dev0 fixes:
  - B-03 / C-BUG-01: Purely relative scale-invariant concentration clustering
    and biological-replicate bucketing (zero 1.0 floor, zero round(ci, 15)),
    preserving exact scale invariance from femtomolar (1e-18 M) to molar (1e+6 M).
  - C-BUG-02: Boundary-closure RSS reconciliation eliminates false
    NUMERICALLY_UNSTABLE flags on exact and low-noise constant/linear curves
    while preserving strict nested-optimality auditing on interior/unconverged fits.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import curve_fit, least_squares

from .semantics import SolverResult


def cluster_unique_concentrations(
    c_arr: np.ndarray,
    rtol: float = 1e-9,
) -> Tuple[List[float], np.ndarray]:
    """
    Scale-invariant clustering of strictly positive concentrations using a
    purely relative tolerance (no absolute floor).

    Returns
    -------
    centers : list[float]
        Sorted mean concentration of each unique concentration cluster.
    cluster_ids : np.ndarray[int]
        Integer cluster index (0..len(centers)-1) for every element in c_arr.
    """
    if c_arr.size == 0:
        return [], np.empty(0, dtype=int)
    order = np.argsort(c_arr, kind="mergesort")
    c_sorted = c_arr[order]
    clusters_idx: List[List[int]] = [[int(order[0])]]
    ref_val = float(c_sorted[0])
    for pos in range(1, c_sorted.size):
        val = float(c_sorted[pos])
        if abs(val - ref_val) > rtol * max(abs(val), abs(ref_val)):
            clusters_idx.append([int(order[pos])])
            ref_val = val
        else:
            clusters_idx[-1].append(int(order[pos]))

    centers: List[float] = []
    cluster_ids = np.empty(c_arr.size, dtype=int)
    for cid, members in enumerate(clusters_idx):
        centers.append(float(np.mean(c_arr[members])))
        cluster_ids[members] = cid
    return centers, cluster_ids


def validate_and_collapse_bioreps(
    c_arr: np.ndarray,
    y_arr: np.ndarray,
    biorep_ids: Optional[Sequence[Any]],
    rtol: float = 1e-9,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Validate biorep_ids (length match and no None labels) and collapse technical
    replicates sharing the same (concentration cluster, biorep_id) cell using
    strictly scale-invariant concentration clustering.
    """
    if biorep_ids is None:
        return c_arr, y_arr, int(c_arr.size)
    br_list = list(biorep_ids)
    if len(br_list) != int(c_arr.size):
        raise ValueError(
            f"biorep_ids length ({len(br_list)}) must match concentrations/k_obs length ({c_arr.size})."
        )
    if any(b is None for b in br_list):
        raise ValueError("biorep_ids cannot contain None entries; supply explicit biological replicate labels.")

    centers, cluster_ids = cluster_unique_concentrations(c_arr, rtol=rtol)
    cells: Dict[Tuple[int, str], List[float]] = {}
    for cid, yi, bi in zip(cluster_ids, y_arr, br_list):
        cells.setdefault((int(cid), str(bi)), []).append(float(yi))

    c_ind = np.array([centers[k[0]] for k in cells.keys()], dtype=float)
    y_ind = np.array([float(np.mean(v)) for v in cells.values()], dtype=float)
    return c_ind, y_ind, int(c_ind.size)


def hyperbolic_rate(c: np.ndarray, kinact: float, KI: float) -> np.ndarray:
    """Evaluate k_obs(c) = kinact * c / (KI + c)."""
    c_arr = np.asarray(c, dtype=float)
    return (kinact * c_arr) / (KI + c_arr)


def occupancy_to_kobs(
    occupancy: np.ndarray | float,
    incubation_time: np.ndarray | float,
    eps_upper: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert fractional covalent occupancy (0..1) at incubation time t into
    pseudo-first-order observed rate k_obs = -ln(1 - occ) / t.

    Returns
    -------
    k_obs : np.ndarray
        Computed rate (NaN where occ >= 1.0 - eps_upper or t <= 0; 0.0 where occ <= 0).
    censored_low : np.ndarray[bool]
        True where occ <= 0 (non-positive measured occupancy / left-censored rate).
    censored_high : np.ndarray[bool]
        True where occ >= 1 - eps_upper (complete saturation / right-censored rate).
    """
    occ = np.asarray(occupancy, dtype=float)
    t = np.asarray(incubation_time, dtype=float)
    cens_low = occ <= 0.0
    cens_high = occ >= (1.0 - eps_upper)
    k_obs = np.full(np.broadcast(occ, t).shape, np.nan, dtype=float)
    valid = (~cens_low) & (~cens_high) & (t > 0.0) & np.isfinite(occ) & np.isfinite(t)
    occ_b, t_b = np.broadcast_arrays(occ, t)
    k_obs[valid] = -np.log(1.0 - occ_b[valid]) / t_b[valid]
    k_obs[cens_low & (t_b > 0.0) & np.isfinite(occ_b)] = 0.0
    return k_obs, cens_low, cens_high


def analytical_two_point_ols(
    c: Sequence[float],
    y: Sequence[float],
    rtol_unique: float = 1e-9,
) -> Optional[Dict[str, Any]]:
    """
    Exact closed-form global OLS solution for any two-concentration dataset.

    Because RSS(k, K_I) decomposes orthogonally into within-concentration SS plus
    n1*(ybar1 - f(c1))^2 + n2*(ybar2 - f(c2))^2, the exact global minimizer over
    (k_inact > 0, K_I > 0) is analytically determined by the two concentration means:
      - Interior hyperbolic iff 0 < ybar1 < ybar2 and ybar2 / c2 < ybar1 / c1.
      - Constant boundary (K_I -> 0+) iff ybar2 <= ybar1 (with positive mean).
      - Linear boundary (K_I -> inf) iff ybar2 / c2 >= ybar1 / c1 (with positive slope).

    Returns None if the dataset does not contain exactly 2 distinct positive concentrations.
    """
    c_arr = np.asarray(c, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if c_arr.shape != y_arr.shape or c_arr.ndim != 1 or c_arr.size < 2:
        return None
    if np.any(~np.isfinite(c_arr)) or np.any(~np.isfinite(y_arr)):
        return None
    if np.any(c_arr <= 0.0):
        return None

    # Purely relative scale-invariant concentration clustering (fixes B-03 / C-BUG-01)
    centers, cids = cluster_unique_concentrations(c_arr, rtol=rtol_unique)
    if len(centers) != 2:
        return None

    c1, c2 = centers[0], centers[1]
    m1 = cids == 0
    m2 = cids == 1
    y1, y2 = y_arr[m1], y_arr[m2]
    ybar1, ybar2 = float(np.mean(y1)), float(np.mean(y2))
    ss_within = float(np.sum((y1 - ybar1) ** 2) + np.sum((y2 - ybar2) ** 2))

    # Reduced models
    rss_zero = float(np.sum(y_arr ** 2))
    k_const = max(0.0, float(np.mean(y_arr)))
    rss_const = float(np.sum((y_arr - k_const) ** 2))
    eff_lin = max(0.0, float(np.dot(c_arr, y_arr) / np.dot(c_arr, c_arr)))
    rss_lin = float(np.sum((y_arr - eff_lin * c_arr) ** 2))

    denom = c2 * ybar1 - c1 * ybar2
    is_interior = (ybar1 > 0.0) and (ybar2 > ybar1) and (denom > 0.0)

    if is_interior:
        KI_star = (c1 * c2 * (ybar2 - ybar1)) / denom
        kinact_star = (ybar1 * ybar2 * (c2 - c1)) / denom
        eff_star = kinact_star / KI_star
        rss_star = ss_within
        regime = "interior"
    elif max(ybar1, ybar2) <= 0.0:
        KI_star = math.nan
        kinact_star = 0.0
        eff_star = 0.0
        rss_star = rss_zero
        regime = "zero_limit"
    elif rss_const <= rss_lin:
        KI_star = 0.0
        kinact_star = k_const
        eff_star = math.inf if k_const > 0.0 else 0.0
        rss_star = rss_const
        regime = "const_limit"
    else:
        KI_star = math.inf
        kinact_star = math.inf
        eff_star = eff_lin
        rss_star = rss_lin
        regime = "lin_limit"

    return {
        "c1": c1,
        "c2": c2,
        "n1": int(y1.size),
        "n2": int(y2.size),
        "ybar1": ybar1,
        "ybar2": ybar2,
        "ratio_y2_over_y1": (ybar2 / ybar1) if ybar1 > 0.0 else math.nan,
        "ratio_c2_over_c1": c2 / c1,
        "regime": regime,
        "is_interior": is_interior,
        "kinact": float(kinact_star),
        "KI": float(KI_star),
        "efficiency": float(eff_star),
        "rss_exact": float(rss_star),
        "ss_within": ss_within,
        "rss_const": rss_const,
        "rss_lin": rss_lin,
        "rss_zero": rss_zero,
    }


def fit_nested_models(
    c: Sequence[float],
    y: Sequence[float],
    multistart_K_multipliers: Sequence[float] = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0),
    log_k_bounds: Tuple[float, float] = (-24.0, 24.0),
    log_K_bounds: Tuple[float, float] = (-20.0, 20.0),
    tol: float = 1e-13,
    max_nfev: int = 2000,
) -> SolverResult:
    """
    Fit hyperbolic covalent kinetics and all nested reduced models using exact
    dimensionless scaling, strict log-positivity constraints, analytical Jacobians,
    and deterministic multistart trust-region reflective optimization.
    """
    c_arr = np.asarray(c, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    warnings_list: List[str] = []

    if c_arr.shape != y_arr.shape or c_arr.ndim != 1 or c_arr.size == 0:
        raise ValueError("Concentrations c and rates y must be non-empty 1D arrays of identical length.")
    if np.any(~np.isfinite(c_arr)) or np.any(~np.isfinite(y_arr)):
        raise ValueError("Inputs c and y must contain only finite numeric values.")
    if np.any(c_arr <= 0.0):
        raise ValueError("All concentrations c must be strictly positive (> 0).")

    # Reduced nested models (closed-form global OLS on nonnegative domain)
    rss_zero = float(np.sum(y_arr ** 2))
    k_const = max(0.0, float(np.mean(y_arr)))
    rss_const = float(np.sum((y_arr - k_const) ** 2))
    eff_lin = max(0.0, float(np.dot(c_arr, y_arr) / np.dot(c_arr, c_arr)))
    rss_lin = float(np.sum((y_arr - eff_lin * c_arr) ** 2))

    # Analytical two-point reference (if exactly 2 distinct concentrations)
    two_pt = analytical_two_point_ols(c_arr, y_arr)

    # Degenerate all-nonpositive y case
    if np.all(y_arr <= 0.0) or max(k_const, eff_lin) <= 0.0:
        warnings_list.append("All observed rates are non-positive; hyperbolic parameters are unidentifiable (zero limit).")
        return SolverResult(
            kinact=0.0,
            KI=math.nan,
            efficiency=0.0,
            rss_hyp=rss_zero,
            rss_const=rss_const,
            rss_lin=rss_lin,
            rss_zero=rss_zero,
            kinact_const=0.0,
            eff_lin=0.0,
            converged=True,
            solver_method="dimensionless_log_trf_multistart",
            n_starts=0,
            n_converged_starts=0,
            nfev_best=0,
            grad_norm_dimensionless=0.0,
            grad_norm_unscaled=0.0,
            active_bounds=["zero_limit"],
            nested_optimality_satisfied=True,
            multistart_KI_fold_spread=math.nan,
            multistart_kinact_fold_spread=math.nan,
            multistart_rss_rel_spread=0.0,
            is_boundary_regime=True,
            boundary_type="zero_limit",
            analytical_two_point=two_pt,
            c_scale=float(np.median(c_arr)),
            y_scale=1.0,
            warnings=warnings_list,
        )

    # Scale-invariant dimensionless normalization
    c_scale = float(np.exp(np.mean(np.log(c_arr))))  # geometric mean of concentrations
    y_scale = float(np.max(np.abs(y_arr)))
    if y_scale <= 0.0:
        y_scale = 1.0

    ct = c_arr / c_scale
    yt = y_arr / y_scale

    # Dimensionless log-space residual and exact Jacobian:
    # theta = [log(k_tilde), log(K_tilde)]
    def res_fn(theta: np.ndarray) -> np.ndarray:
        kt = math.exp(float(theta[0]))
        Kt = math.exp(float(theta[1]))
        pred = (kt * ct) / (Kt + ct)
        return pred - yt

    def jac_fn(theta: np.ndarray) -> np.ndarray:
        kt = math.exp(float(theta[0]))
        Kt = math.exp(float(theta[1]))
        denom = Kt + ct
        pred = (kt * ct) / denom
        J = np.empty((ct.size, 2), dtype=float)
        J[:, 0] = pred
        J[:, 1] = -pred * (Kt / denom)
        return J

    lb = np.array([log_k_bounds[0], log_K_bounds[0]], dtype=float)
    ub = np.array([log_k_bounds[1], log_K_bounds[1]], dtype=float)

    # Build deterministic multistart initializations in dimensionless space
    starts: List[Tuple[float, float]] = []
    for k_mult in multistart_K_multipliers:
        Kt0 = float(k_mult)
        basis = ct / (Kt0 + ct)
        kt0 = float(np.dot(basis, yt) / max(np.dot(basis, basis), 1e-30))
        kt0 = max(kt0, 1e-4)
        starts.append((
            float(np.clip(math.log(kt0), lb[0] + 0.5, ub[0] - 0.5)),
            float(np.clip(math.log(Kt0), lb[1] + 0.5, ub[1] - 0.5)),
        ))

    # Add analytical two-point interior start if available
    if two_pt is not None and two_pt["is_interior"]:
        kt_tp = two_pt["kinact"] / y_scale
        Kt_tp = two_pt["KI"] / c_scale
        if kt_tp > 0.0 and Kt_tp > 0.0:
            starts.append((
                float(np.clip(math.log(kt_tp), lb[0] + 0.1, ub[0] - 0.1)),
                float(np.clip(math.log(Kt_tp), lb[1] + 0.1, ub[1] - 0.1)),
            ))

    solutions = []
    for x0 in starts:
        try:
            opt = least_squares(
                res_fn,
                x0=np.array(x0, dtype=float),
                jac=jac_fn,
                bounds=(lb, ub),
                method="trf",
                ftol=tol,
                xtol=tol,
                gtol=tol,
                max_nfev=max_nfev,
            )
            rss_scaled = float(np.sum(opt.fun ** 2))
            rss_orig = rss_scaled * (y_scale ** 2)
            solutions.append({
                "x": opt.x.copy(),
                "rss_orig": rss_orig,
                "rss_scaled": rss_scaled,
                "success": bool(opt.success),
                "status": int(opt.status),
                "nfev": int(opt.nfev),
                "grad_dimless": float(np.linalg.norm(opt.grad, ord=np.inf)),
                "active_mask": opt.active_mask.copy(),
            })
        except Exception:
            continue

    if not solutions:
        raise RuntimeError("All multistart optimization attempts failed unexpectedly.")

    # Choose global minimum RSS across all starts
    best = min(solutions, key=lambda d: d["rss_orig"])
    log_kt_best, log_Kt_best = float(best["x"][0]), float(best["x"][1])
    kinact_best = math.exp(log_kt_best) * y_scale
    KI_best = math.exp(log_Kt_best) * c_scale
    eff_best = kinact_best / KI_best
    rss_hyp = float(best["rss_orig"])

    # Compute unscaled gradient norm at best solution for transparent diagnostics
    denom_u = KI_best + c_arr
    pred_u = (kinact_best * c_arr) / denom_u
    resid_u = pred_u - y_arr
    grad_k_u = float(np.dot(resid_u, c_arr / denom_u))
    grad_K_u = float(np.dot(resid_u, -(kinact_best * c_arr) / (denom_u ** 2)))
    grad_norm_unscaled = max(abs(grad_k_u), abs(grad_K_u))

    # Active-bound detection
    active_bounds: List[str] = []
    if log_kt_best <= lb[0] + 0.1:
        active_bounds.append("kinact_lower_bound")
    if log_kt_best >= ub[0] - 0.1:
        active_bounds.append("kinact_upper_bound")
    if log_Kt_best <= lb[1] + 0.1:
        active_bounds.append("KI_lower_bound")
    if log_Kt_best >= ub[1] - 0.1:
        active_bounds.append("KI_upper_bound")

    # Boundary-regime detection (K_I -> 0+ const limit or K_I -> inf lin limit)
    rss_reduced_min = min(rss_const, rss_lin)
    is_boundary = False
    boundary_type: Optional[str] = None
    rel_tol_boundary = 1e-10
    if "KI_lower_bound" in active_bounds or (
        KI_best < 1e-4 * float(np.min(c_arr))
        and abs(rss_hyp - rss_const) <= rel_tol_boundary * max(rss_const, y_scale ** 2)
    ):
        is_boundary = True
        boundary_type = "const_limit"
    elif "KI_upper_bound" in active_bounds or "kinact_upper_bound" in active_bounds or (
        KI_best > 1e4 * float(np.max(c_arr))
        and abs(rss_hyp - rss_lin) <= rel_tol_boundary * max(rss_lin, y_scale ** 2)
    ):
        is_boundary = True
        boundary_type = "lin_limit"
    elif two_pt is not None and not two_pt["is_interior"]:
        is_boundary = True
        boundary_type = two_pt["regime"]

    # Exact nested-model optimality check (fixes C-BUG-02):
    # On the finite box [exp(log_K_bounds[0]), exp(log_K_bounds[1])], an exact
    # constant (K_I -> 0+) or linear (K_I -> inf) boundary curve has a known
    # box-discretization residual gap of O(eps_box * y_scale) in prediction.
    if is_boundary:
        ct_min = float(np.min(ct))
        ct_max = float(np.max(ct))
        if boundary_type == "const_limit":
            box_eps = math.exp(float(log_K_bounds[0])) / max(ct_min, 1e-30)
            target_rss = rss_const
        elif boundary_type == "lin_limit":
            box_eps = ct_max / math.exp(float(log_K_bounds[1]))
            target_rss = rss_lin
        else:
            box_eps = 1e-6
            target_rss = rss_reduced_min
        # Upper bound on RSS excess purely from finite box wall:
        # |pred_box - pred_limit| <= c_n * box_eps * y_scale
        box_rss_tol = (
            10.0 * float(c_arr.size) * (box_eps ** 2) * (y_scale ** 2)
            + 10.0 * math.sqrt(float(c_arr.size)) * box_eps * y_scale * math.sqrt(max(target_rss, 0.0))
            + 1e-12 * max(target_rss, y_scale ** 2)
        )
        if rss_hyp <= target_rss + box_rss_tol and target_rss <= rss_reduced_min * (1.0 + 1e-9) + 1e-30 * (y_scale ** 2):
            # Snap boundary-closure RSS to exact mathematical closure min(rss_hyp, target_rss)
            rss_hyp = min(rss_hyp, target_rss)
            nested_ok = True
        else:
            nested_ok = rss_hyp <= rss_reduced_min * (1.0 + 1e-6) + box_rss_tol
    else:
        nested_ok = rss_hyp <= rss_reduced_min * (1.0 + 1e-9) + 1e-30 * (y_scale ** 2)

    if not nested_ok:
        warnings_list.append(
            f"Hyperbolic RSS ({rss_hyp:.3e}) exceeds min(Const, Lin) RSS ({rss_reduced_min:.3e}); boundary limit dominates."
        )

    # Multistart spread across converged solutions (strictly comparing converged starts)
    conv_sols = [s for s in solutions if s["success"]]
    n_conv = len(conv_sols)
    if n_conv >= 2:
        K_vals = [math.exp(float(s["x"][1])) * c_scale for s in conv_sols]
        k_vals = [math.exp(float(s["x"][0])) * y_scale for s in conv_sols]
        rss_vals = [s["rss_orig"] for s in conv_sols]
        ms_KI_spread = max(K_vals) / max(min(K_vals), 1e-300)
        ms_k_spread = max(k_vals) / max(min(k_vals), 1e-300)
        ms_rss_spread = (max(rss_vals) - min(rss_vals)) / max(min(rss_vals), 1e-30 * (y_scale ** 2))
    elif n_conv == 1:
        ms_KI_spread = 1.0
        ms_k_spread = 1.0
        ms_rss_spread = 0.0
    else:
        ms_KI_spread = math.inf
        ms_k_spread = math.inf
        ms_rss_spread = math.inf

    if is_boundary:
        warnings_list.append(
            f"Optimizer reached boundary regime ({boundary_type}); individual kinact and K_I are not both interior-identifiable."
        )
    elif ms_KI_spread > 1.05:
        warnings_list.append(
            f"Multistart K_I solutions varied by {ms_KI_spread:.2f}x across initializations (flat ridge or multimodality)."
        )

    # Verify agreement against closed-form analytical two-point solution if interior
    if two_pt is not None and two_pt["is_interior"] and not is_boundary:
        rel_K = abs(KI_best - two_pt["KI"]) / max(two_pt["KI"], 1e-300)
        rel_k = abs(kinact_best - two_pt["kinact"]) / max(two_pt["kinact"], 1e-300)
        if max(rel_K, rel_k) > 1e-3:
            warnings_list.append(
                f"Numerical fit deviated from closed-form two-point OLS (rel_K={rel_K:.2e}, rel_k={rel_k:.2e})."
            )

    return SolverResult(
        kinact=float(kinact_best),
        KI=float(KI_best),
        efficiency=float(eff_best),
        rss_hyp=rss_hyp,
        rss_const=rss_const,
        rss_lin=rss_lin,
        rss_zero=rss_zero,
        kinact_const=k_const,
        eff_lin=eff_lin,
        converged=bool(best["success"]),
        solver_method="dimensionless_log_trf_multistart",
        n_starts=len(starts),
        n_converged_starts=n_conv,
        nfev_best=int(best["nfev"]),
        grad_norm_dimensionless=float(best["grad_dimless"]),
        grad_norm_unscaled=float(grad_norm_unscaled),
        active_bounds=active_bounds,
        nested_optimality_satisfied=bool(nested_ok),
        multistart_KI_fold_spread=float(ms_KI_spread),
        multistart_kinact_fold_spread=float(ms_k_spread),
        multistart_rss_rel_spread=float(ms_rss_spread),
        is_boundary_regime=bool(is_boundary),
        boundary_type=boundary_type,
        analytical_two_point=two_pt,
        c_scale=c_scale,
        y_scale=y_scale,
        warnings=warnings_list,
    )


def fit_legacy_unscaled_cookie(
    c: Sequence[float],
    y: Sequence[float],
    p0: Optional[Tuple[float, float]] = None,
    bounds: Tuple[Tuple[float, float], Tuple[float, float]] = ((0.0, 0.0), (1e10, 1e10)),
) -> Dict[str, Any]:
    """
    Reproduce the legacy unscaled SI-unit `scipy.optimize.curve_fit` behavior
    documented in COOKIE-Pro (default gtol=1e-8, p0=[max(y), mean(c)]).

    Explicitly provided ONLY as a diagnostic comparator to quantify scaling-induced
    premature termination; NEVER use as the primary KineticGuard estimator.
    """
    c_arr = np.asarray(c, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    init = (float(np.max(y_arr)), float(np.mean(c_arr))) if p0 is None else p0
    try:
        popt, pcov = curve_fit(
            hyperbolic_rate,
            c_arr,
            y_arr,
            p0=init,
            bounds=bounds,
            maxfev=5000,
        )
        pred = hyperbolic_rate(c_arr, float(popt[0]), float(popt[1]))
        resid = pred - y_arr
        rss = float(np.sum(resid ** 2))
        denom = float(popt[1]) + c_arr
        grad_k = float(np.dot(resid, c_arr / denom))
        grad_K = float(np.dot(resid, -(float(popt[0]) * c_arr) / (denom ** 2)))
        return {
            "success": True,
            "kinact": float(popt[0]),
            "KI": float(popt[1]),
            "efficiency": float(popt[0] / popt[1]) if popt[1] > 0 else math.nan,
            "rss": rss,
            "grad_norm_unscaled": max(abs(grad_k), abs(grad_K)),
            "p0": list(init),
            "pcov_finite": bool(np.all(np.isfinite(pcov))),
        }
    except Exception as exc:
        return {
            "success": False,
            "error": str(exc),
            "kinact": math.nan,
            "KI": math.nan,
            "efficiency": math.nan,
            "rss": math.nan,
            "grad_norm_unscaled": math.nan,
            "p0": list(init),
            "pcov_finite": False,
        }
