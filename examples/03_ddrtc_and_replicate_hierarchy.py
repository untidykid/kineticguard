"""
Example 03: Replicate-Hierarchy Guard (ICC & BioRep Collapse) and dDRTC Composite Fit.

Run from the repository root:
    python examples/03_ddrtc_and_replicate_hierarchy.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import kineticguard as kg


def main() -> None:
    print("=== KineticGuard Example 03: Replicate Hierarchy & dDRTC Composite Efficiency ===\n")

    # 1. Nested technical injections (2 concs x 2 BioReps x 2 TechReps = 8 injections)
    c = np.array([20e-6, 20e-6, 20e-6, 20e-6, 50e-6, 50e-6, 50e-6, 50e-6])
    bioreps = ["BR1", "BR1", "BR2", "BR2", "BR1", "BR1", "BR2", "BR2"]
    y = np.array([2.20e-4, 2.25e-4, 2.75e-4, 2.79e-4, 3.60e-4, 3.65e-4, 4.45e-4, 4.50e-4])

    rep_guarded = kg.analyze_curve(c, k_obs=y, biorep_ids=bioreps, n_bootstrap=100, seed=2026)
    print("[Part A: Biological vs Technical Replicate Guard]")
    print(f"  Total injections:        {rep_guarded.identifiability.n_total_obs}")
    print(f"  Independent BioReps:     {rep_guarded.identifiability.n_independent_obs}")
    print(f"  Estimated Tech ICC:      {rep_guarded.model_selection.replicate_icc:.3f}")
    print(f"  Effective n (Kish):      {rep_guarded.model_selection.n_effective_obs:.2f}")
    print(f"  AICc valid (p=3, full):  {rep_guarded.model_selection.aicc_applicable_full_p}")
    print(f"  Status:                  {rep_guarded.status.value}")
    print(f"  Warnings ({len(rep_guarded.model_selection_warnings)}): {rep_guarded.model_selection_warnings}\n")

    # 2. Diagonal Dose-Response Time-Course (dDRTC Series 1 schedule from Jeon et al. 2025)
    t_s = np.array([15, 60, 120, 360, 900, 1800, 3600, 10800], dtype=float)
    c_M = np.array([1.65, 1.65, 3.8, 5.8, 10.9, 25.0, 57.0, 85.0], dtype=float) * 1e-6
    # ARS-853-like unsaturated reaction (k_inact / K_I = 250 M^-1 s^-1, K_I = 200 uM)
    k_true, K_true = 0.05, 200e-6
    occ = 1.0 - np.exp(-kg.hyperbolic_rate(c_M, k_true, K_true) * t_s)

    ddrtc = kg.fit_ddrtc_diagonal(c_M, t_s, occ, conc_unit="M", time_unit="s", n_bootstrap=200, seed=2026)
    print("[Part B: Diagonal dDRTC Composite Efficiency Fit]")
    print(f"  Status:                  {ddrtc['status']}")
    print(f"  True k_inact/K_I:        {k_true / K_true:.2f} M^-1 s^-1")
    print(f"  dDRTC k_inact/K_I:       {ddrtc['composite_efficiency']['value']:.2f} M^-1 s^-1 (90% CI: {ddrtc['composite_efficiency']['ci_low']:.2f}–{ddrtc['composite_efficiency']['ci_high']:.2f})")
    print(f"  Individual params OK?:   {ddrtc['individual_parameters_supported']}")
    print(f"  Recommendation:          {ddrtc['recommended_reporting_language']}")


if __name__ == "__main__":
    main()
