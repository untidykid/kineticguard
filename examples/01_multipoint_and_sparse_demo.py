"""
Example 01: Multi-point, Linear, Saturated, and Single-Point KineticGuard Demo.

Run from the repository root:
    python examples/01_multipoint_and_sparse_demo.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly without installing into site-packages
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import kineticguard as kg


def main() -> None:
    print("=== KineticGuard Example 01: Multi-Regime Diagnostics ===\n")

    # 1. Well-saturated 6-concentration curve -> INDIVIDUAL_PARAMETERS_SUPPORTED
    rng = np.random.default_rng(2026)
    c1 = np.repeat(np.array([2.0, 6.0, 15.0, 40.0, 100.0, 250.0]) * 1e-6, 2)
    y1 = kg.hyperbolic_rate(c1, 8.0e-4, 2.0e-5) + rng.normal(0.0, 1.5e-5, size=c1.size)
    rep1 = kg.analyze_curve(c1, k_obs=y1, conc_unit="M", time_unit="s", n_bootstrap=100, seed=2026)
    print("[Case 1: Well-saturated 6x2 curve]")
    print("  Status:            ", rep1.status.value)
    print("  Ranking confidence:", rep1.ranking_confidence.value)
    print("  kinact (s^-1):     ", rep1.estimates["kinact"].value)
    print("  kinetic K_I (M):   ", rep1.estimates["kinetic_KI"].value)
    print("  Recommendation:    ", rep1.recommended_reporting_language, "\n")

    # 2. Linear unsaturated curve -> COMPOSITE_ONLY
    c2 = np.repeat(np.array([1.0, 2.5, 5.0, 10.0, 20.0]) * 1e-6, 2)
    y2 = kg.hyperbolic_rate(c2, 5.0e-3, 5.0e-3) + rng.normal(0.0, 4e-7, size=c2.size)
    rep2 = kg.analyze_curve(c2, k_obs=y2, conc_unit="M", time_unit="s", n_bootstrap=100, seed=2026)
    print("[Case 2: Linear low-concentration curve (K_I >> c_max)]")
    print("  Status:            ", rep2.status.value)
    print("  Composite eff:     ", rep2.estimates["kinact_over_KI"].value, "M^-1 s^-1")
    print("  kinetic K_I value: ", rep2.estimates["kinetic_KI"].value, "(bound:", rep2.estimates["kinetic_KI"].bound_type, rep2.estimates["kinetic_KI"].bound_value, ")")
    print("  Recommendation:    ", rep2.recommended_reporting_language, "\n")

    # 3. Single-point occupancy inversion with empirical prior uncertainty
    sp = kg.analyze_single_point(
        concentration=20e-6,
        incubation_time=3600.0,
        occupancy=0.60,
        kinact_prior_median=6.3e-4,
        kinact_prior_log10_sd=0.20,
        occupancy_sd=0.04,
        conc_unit="M",
        time_unit="s",
        n_mc=5000,
        seed=2026,
    )
    print("[Case 3: Single-point occupancy inversion (20 uM, 1 h, 60% occ)]")
    print("  Status:            ", sp.status.value)
    print("  P(K_I <= 0):       ", f"{sp.prob_nonpositive_KI * 100:.2f}%")
    print("  Model-derived K_I: ", sp.KI_inferred.value, "CI90:", (sp.KI_inferred.ci_low, sp.KI_inferred.ci_high))
    print("  Parameter kind:    ", sp.KI_inferred.kind.value)
    print("  Recommendation:    ", sp.recommended_reporting_language)


if __name__ == "__main__":
    main()
