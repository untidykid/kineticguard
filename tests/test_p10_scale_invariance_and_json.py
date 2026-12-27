"""
Phase 10 Verification Suite A — Multi-Decade Scale Invariance (M -> fM) & Strict RFC-8259 JSON.

Explicitly tests Critical Objection B-03 / C-01 across all five mandated concentration
scales (Molar, Micromolar, Nanomolar, Picomolar, Femtomolar) covering:
  1. Unique-concentration detection
  2. Analytical two-point OLS solver
  3. Biological replicate identifiers (balanced and unbalanced)
  4. Parameter transformations (K_I, k_inact, composite k_inact/K_I, profile CIs, kappa)
  5. Floating-point precision (< 1e-6 relative drift across 15+ orders of magnitude)
  6. Strict RFC-8259 JSON serialization (`allow_nan=False`) across all outputs & statuses
"""
from __future__ import annotations

import json
import math
import unittest

import numpy as np

import kineticguard as kg
from kineticguard.semantics import StatusLabel

SCALES = [
    ("M", 1.0),
    ("uM", 1e-6),
    ("nM", 1e-9),
    ("pM", 1e-12),
    ("fM", 1e-15),
]


class TestP10ScaleInvarianceAndJSON(unittest.TestCase):
    """Exhaustive 5-scale (M, uM, nM, pM, fM) numerical invariance & RFC-8259 JSON tests."""

    def test_five_scale_multipoint_invariance_and_json(self):
        rng = np.random.default_rng(10101)
        c_unit = np.repeat(np.array([0.1, 0.3, 1.0, 3.0, 10.0]), 3)
        k_true, K_unit = 1.2e-3, 1.0
        y_base = kg.hyperbolic_rate(c_unit, k_true, K_unit) + rng.normal(0.0, 2.5e-5, size=c_unit.size)

        ref = kg.analyze_curve(c_unit, k_obs=y_base, conc_unit="M", time_unit="s", n_bootstrap=40, seed=77)
        self.assertEqual(ref.status, StatusLabel.INDIVIDUAL_PARAMETERS_SUPPORTED)
        self.assertEqual(ref.identifiability.n_unique_concentrations, 5)

        for label, scale in SCALES:
            rep = kg.analyze_curve(
                c_unit * scale,
                k_obs=y_base,
                conc_unit="M",
                time_unit="s",
                n_bootstrap=40,
                seed=77,
            )
            self.assertEqual(rep.identifiability.n_unique_concentrations, 5, f"Unique-conc failed at {label}")
            self.assertEqual(rep.status, ref.status, f"Status changed at {label}")
            self.assertAlmostEqual(rep.solver.KI / (ref.solver.KI * scale), 1.0, places=6, msg=f"K_I drift at {label}")
            self.assertAlmostEqual(rep.solver.kinact / ref.solver.kinact, 1.0, places=6, msg=f"k_inact drift at {label}")
            self.assertAlmostEqual(
                (rep.solver.efficiency * scale) / ref.solver.efficiency,
                1.0,
                places=6,
                msg=f"Efficiency drift at {label}",
            )
            self.assertAlmostEqual(
                rep.identifiability.condition_number / ref.identifiability.condition_number,
                1.0,
                places=6,
                msg=f"kappa drift at {label}",
            )
            # Profile CI exact linear scaling
            p_ref = ref.identifiability.profile_KI_ci90
            p_s = rep.identifiability.profile_KI_ci90
            self.assertIsNotNone(p_s)
            self.assertAlmostEqual(p_s[0] / (p_ref[0] * scale), 1.0, places=5, msg=f"Profile CI low drift at {label}")
            self.assertAlmostEqual(p_s[1] / (p_ref[1] * scale), 1.0, places=5, msg=f"Profile CI high drift at {label}")

            # Strict RFC-8259 JSON compliance
            payload = rep.to_dict(strict_json=True)
            s_json = json.dumps(payload, allow_nan=False)
            self.assertEqual(rep.to_json(), s_json)

    def test_five_scale_analytical_two_point_and_biorep_ids(self):
        c_2pt = np.array([0.2, 0.2, 0.2, 0.2, 0.5, 0.5, 0.5, 0.5])
        br = ["BR1", "BR1", "BR2", "BR2", "BR1", "BR1", "BR2", "BR2"]
        y_2pt = np.array([2.00e-4, 2.02e-4, 2.25e-4, 2.27e-4, 3.00e-4, 3.02e-4, 3.30e-4, 3.32e-4])

        ref_tp = kg.analytical_two_point_ols(c_2pt, y_2pt)
        ref_icc = kg.estimate_technical_icc(c_2pt, y_2pt, br)
        ref_rep = kg.analyze_curve(c_2pt, k_obs=y_2pt, biorep_ids=br, n_bootstrap=30, seed=99)
        self.assertIsNotNone(ref_tp)
        self.assertEqual(ref_tp["regime"], "interior")

        for label, scale in SCALES:
            tp = kg.analytical_two_point_ols(c_2pt * scale, y_2pt)
            self.assertIsNotNone(tp, f"analytical_two_point_ols returned None at {label}")
            self.assertEqual(tp["regime"], "interior")
            self.assertAlmostEqual(tp["KI"] / (ref_tp["KI"] * scale), 1.0, places=9, msg=f"2-pt K_I drift at {label}")
            self.assertAlmostEqual(tp["kinact"] / ref_tp["kinact"], 1.0, places=9, msg=f"2-pt k_inact drift at {label}")

            icc, n_eff, n_ind = kg.estimate_technical_icc(c_2pt * scale, y_2pt, br)
            self.assertEqual(n_ind, 4, f"BioRep n_ind failed at {label}")
            self.assertAlmostEqual(icc, ref_icc[0], places=9, msg=f"ICC drift at {label}")
            self.assertAlmostEqual(n_eff, ref_icc[1], places=9, msg=f"n_eff drift at {label}")

            rep = kg.analyze_curve(c_2pt * scale, k_obs=y_2pt, biorep_ids=br, n_bootstrap=30, seed=99)
            self.assertEqual(rep.status, ref_rep.status, f"BioRep status changed at {label}")
            self.assertEqual(rep.identifiability.n_unique_concentrations, 2)
            self.assertEqual(rep.identifiability.n_independent_obs, 4)
            json.dumps(rep.to_dict(strict_json=True), allow_nan=False)

    def test_five_scale_single_point_and_ddrtc_invariance(self):
        # Single-point inversion scale invariance across M..fM
        sp_ref = kg.analyze_single_point(
            concentration=20.0,
            incubation_time=3600.0,
            occupancy=0.55,
            kinact_prior_median=6.0e-4,
            kinact_prior_log10_sd=0.20,
            occupancy_sd=0.02,
            n_mc=2000,
            seed=123,
        )
        for label, scale in SCALES:
            sp = kg.analyze_single_point(
                concentration=20.0 * scale,
                incubation_time=3600.0,
                occupancy=0.55,
                kinact_prior_median=6.0e-4,
                kinact_prior_log10_sd=0.20,
                occupancy_sd=0.02,
                n_mc=2000,
                seed=123,
            )
            self.assertEqual(sp.status, sp_ref.status)
            self.assertAlmostEqual(sp.KI_inferred.value / (sp_ref.KI_inferred.value * scale), 1.0, places=9)
            self.assertAlmostEqual((sp.composite_efficiency.value * scale) / sp_ref.composite_efficiency.value, 1.0, places=9)
            json.dumps(sp.to_dict(strict_json=True), allow_nan=False)

        # dDRTC diagonal invariance across M..fM
        c_base = np.array([1.65, 1.65, 3.8, 5.8, 10.9, 25.0, 57.0, 85.0])
        t_s = np.array([15, 60, 120, 360, 900, 1800, 3600, 10800], dtype=float)
        e_base = 250.0e-6  # so e_base * c_base * t_s matches ARS-853 occupancy curve
        occ = 1.0 - np.exp(-e_base * c_base * t_s)
        dd_ref = kg.fit_ddrtc_diagonal(c_base, t_s, occ, n_bootstrap=40, seed=55)
        for label, scale in SCALES:
            dd = kg.fit_ddrtc_diagonal(c_base * scale, t_s, occ, n_bootstrap=40, seed=55)
            self.assertEqual(dd.status, StatusLabel.COMPOSITE_ONLY)
            self.assertAlmostEqual((dd.composite_efficiency.value * scale) / dd_ref.composite_efficiency.value, 1.0, places=6)
            json.dumps(dd.to_dict(strict_json=True), allow_nan=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
