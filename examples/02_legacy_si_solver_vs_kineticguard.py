"""
Example 02: Demonstrating Unscaled SI-Unit Premature Termination vs KineticGuard.

Reproduces the MGMT_145 + CL112 two-concentration SI-scale termination
sensitivity mechanism and demonstrates exact scale invariance of KineticGuard.

Run from the repository root:
    python examples/02_legacy_si_solver_vs_kineticguard.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import kineticguard as kg


def main() -> None:
    print("=== KineticGuard Example 02: Scaling Invariance vs Legacy Unscaled SI Solver ===\n")

    # Representative two-concentration SI-unit profile (20 uM & 50 uM, 2 BioReps each)
    c_M = np.array([20e-6, 20e-6, 50e-6, 50e-6])
    k_true, K_true = 4.5e-5, 1.5e-5  # s^-1, M
    y_s = kg.hyperbolic_rate(c_M, k_true, K_true) + np.array([1.0e-6, -1.0e-6, 1.0e-6, -1.0e-6])

    legacy = kg.fit_legacy_unscaled_cookie(c_M, y_s)
    scaled_M = kg.fit_nested_models(c_M, y_s)
    scaled_uM_min = kg.fit_nested_models(c_M * 1e6, y_s * 60.0)
    exact_tp = kg.analytical_two_point_ols(c_M, y_s)

    print(f"Exact analytical 2-pt OLS:   K_I = {exact_tp['KI']*1e6:7.3f} uM,  k_inact = {exact_tp['kinact']:.4e} s^-1,  RSS = {exact_tp['rss_exact']:.3e}")
    print(f"KineticGuard (M, s^-1):      K_I = {scaled_M.KI*1e6:7.3f} uM,  k_inact = {scaled_M.kinact:.4e} s^-1,  RSS = {scaled_M.rss_hyp:.3e},  multistart spread = {scaled_M.multistart_KI_fold_spread:.6f}x")
    print(f"KineticGuard (uM, min^-1):   K_I = {scaled_uM_min.KI:7.3f} uM,  k_inact = {scaled_uM_min.kinact/60:.4e} s^-1,  RSS_orig = {scaled_uM_min.rss_hyp/3600:.3e}")
    print(f"Legacy unscaled curve_fit:   K_I = {legacy['KI']*1e6:7.3f} uM,  k_inact = {legacy['kinact']:.4e} s^-1,  RSS = {legacy['rss']:.3e},  unscaled |grad| = {legacy['grad_norm_unscaled']:.2e} (trf optimality ~ |grad|*K_I < gtol=1e-8!)")


if __name__ == "__main__":
    main()
