"""
Phase 9 Regression Test Suite for KineticGuard v0.1.1.dev0.

Explicitly verifies every Critical, Major, and Minor software/statistical
defect identified in Internal Adversarial Reviews B and C:
  - B-01 / C-12: Exact continuous 1D k_inact profile likelihood (no zero-width collapse)
  - B-03 / C-BUG-01: Full SI-molar scale invariance across fM, pM, nM, uM, mM, M
  - B-04: chi^2_df-scaled parametric bootstrap at df=2 restores ~90% coverage
  - B-06 / C-BUG-03 / C-12: Unbalanced biorep_ids unified likelihood, strict validation, Satterthwaite m_0
  - C-BUG-02: Exact & low-noise constant/linear boundary curves never falsely NUMERICALLY_UNSTABLE
  - C-BUG-04: Exact noiseless multi-point hyperbolic curves classify SUPPORTED with zero-variance warning
  - C-BUG-05 / D-01: fit_ddrtc_diagonal rejects garbage curves & returns typed dict-compatible DDRTCReport
  - C-BUG-06: Fixed-point k_inact priors capped at BOUND_ONLY (never WEAKLY_IDENTIFIED)
  - C-BUG-07: Strict RFC-8259 JSON compliance (`allow_nan=False`) across all statuses and edge cases
  - C-BUG-08: Benchmark CLI supports both --outdir and --out-dir
  - C-BUG-09: Left-censored occ <= 0 prob_nonpositive_KI=0.0; explicit occ_detection_ceiling; censoring warnings
  - C-BUG-10 / D-02: typing.get_type_hints(_collapse_by_biorep) & all 9 defensive ValueError checks + unit validation
  - M-01 / M-02: Saturated lower bound uses c_min; CITATION.cff Lin et al. (2025) title fixed
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import typing
import unittest
from pathlib import Path

import numpy as np

import kineticguard as kg
from kineticguard.identifiability import _collapse_by_biorep
from kineticguard.semantics import DDRTCReport, StatusLabel


class TestV011Regressions(unittest.TestCase):
    """Comprehensive regression suite covering all Phase 9 verified software defects."""

    def test_b01_kinact_profile_ci_no_zero_width_and_calibrated_coverage(self):
        """B-01: Exact continuous k_inact profile likelihood restores ~90% homoscedastic coverage at CV=1% and CV=4%."""
        c = np.repeat(np.array([2.0, 6.0, 15.0, 40.0, 100.0, 250.0]) * 1e-6, 3)
        k_true, K_true = 1.0e-3, 2.0e-5
        y_clean = kg.hyperbolic_rate(c, k_true, K_true)

        for cv in (0.01, 0.04):
            rng = np.random.default_rng(9001 if cv == 0.01 else 9004)
            covered_k = 0
            covered_K = 0
            zero_width = 0
            mle_outside = 0
            n_trials = 50
            for _ in range(n_trials):
                y = y_clean + rng.normal(0.0, cv * k_true, size=c.size)
                fit = kg.fit_nested_models(c, y)
                ident = kg.compute_identifiability(c, y, fit, ci_level=0.90, n_bootstrap=0)
                kci = ident.profile_kinact_ci90
                Kci = ident.profile_KI_ci90
                self.assertIsNotNone(kci)
                self.assertIsNotNone(kci[0])
                self.assertIsNotNone(kci[1])
                if (kci[1] - kci[0]) / max(fit.kinact, 1e-30) < 1e-6:
                    zero_width += 1
                if not (kci[0] <= fit.kinact <= kci[1]):
                    mle_outside += 1
                if kci[0] <= k_true <= kci[1]:
                    covered_k += 1
                if Kci and Kci[0] and Kci[1] and Kci[0] <= K_true <= Kci[1]:
                    covered_K += 1
            self.assertEqual(zero_width, 0, f"Zero-width k_inact profile CI detected at CV={cv}")
            self.assertEqual(mle_outside, 0, f"MLE fell outside its own k_inact profile CI at CV={cv}")
            self.assertGreaterEqual(covered_k / n_trials, 0.80, f"k_inact coverage too low at CV={cv}: {covered_k}/{n_trials}")
            self.assertGreaterEqual(covered_K / n_trials, 0.80, f"K_I coverage too low at CV={cv}: {covered_K}/{n_trials}")

    def test_b03_cbug01_subnanomolar_picomolar_femtomolar_si_scale_invariance(self):
        """B-03 / C-BUG-01: End-to-end scale invariance across 24 orders of magnitude (fM to M)."""
        rng = np.random.default_rng(778)
        c_nM = np.repeat(np.array([0.1, 0.3, 0.8]), 3)
        y_base = kg.hyperbolic_rate(c_nM, 1e-3, 0.25) + rng.normal(0.0, 1e-5, size=c_nM.size)

        r_nM = kg.analyze_curve(c_nM, k_obs=y_base, conc_unit="nM", n_bootstrap=40, seed=42)
        self.assertEqual(r_nM.identifiability.n_unique_concentrations, 3)
        self.assertEqual(r_nM.status, StatusLabel.INDIVIDUAL_PARAMETERS_SUPPORTED)

        for scale, unit in [(1e-9, "M"), (1e-12, "M"), (1e-15, "M"), (1e-18, "M"), (1e3, "pM")]:
            r_s = kg.analyze_curve(c_nM * scale, k_obs=y_base, conc_unit=unit, n_bootstrap=40, seed=42)
            self.assertEqual(r_s.identifiability.n_unique_concentrations, 3, f"Failed n_unique at scale={scale}")
            self.assertEqual(r_s.status, r_nM.status, f"Status changed at scale={scale}")
            self.assertAlmostEqual(r_s.solver.KI / (r_nM.solver.KI * scale), 1.0, places=6)

        # 6-point nanomolar curve in M
        c6 = np.repeat(np.array([0.05, 0.15, 0.4, 1.0, 2.5, 6.0]), 3) * 1e-9
        y6 = kg.hyperbolic_rate(c6, 1e-3, 0.5e-9) + np.random.default_rng(777).normal(0, 2e-5, 18)
        r6 = kg.analyze_curve(c6, k_obs=y6, n_bootstrap=0)
        self.assertEqual(r6.identifiability.n_unique_concentrations, 6)

        # Picomolar analytical_two_point_ols
        tp = kg.analytical_two_point_ols([0.2e-12, 0.5e-12], [2e-4, 3.5e-4])
        self.assertIsNotNone(tp)
        self.assertEqual(tp["regime"], "interior")

        # Femtomolar SI with biorep_ids (previously crashed with ValueError)
        rf = kg.analyze_curve(
            [1e-16, 1e-16, 4e-16, 4e-16],
            k_obs=[2.0e-4, 2.1e-4, 3.5e-4, 3.6e-4],
            biorep_ids=["BR1", "BR2", "BR1", "BR2"],
            n_bootstrap=0,
        )
        self.assertEqual(rf.identifiability.n_unique_concentrations, 2)

    def test_cbug02_exact_and_low_noise_boundary_curves_not_numerically_unstable(self):
        """C-BUG-02: Exact and low-noise constant & linear curves classify BOUND_ONLY / COMPOSITE_ONLY."""
        c = np.array([1e-6, 5e-6, 20e-6, 100e-6])
        r_const = kg.analyze_curve(c, k_obs=[5e-4, 5e-4, 5e-4, 5e-4], n_bootstrap=0)
        self.assertEqual(r_const.status, StatusLabel.BOUND_ONLY)
        self.assertTrue(r_const.solver.nested_optimality_satisfied)

        r_lin = kg.analyze_curve(c, k_obs=10.0 * c, n_bootstrap=0)
        self.assertEqual(r_lin.status, StatusLabel.COMPOSITE_ONLY)
        self.assertTrue(r_lin.solver.nested_optimality_satisfied)

        rng = np.random.default_rng(2026)
        for cv in (1e-4, 1e-3, 5e-3, 1e-2):
            for _ in range(10):
                yc = 5e-4 * (1.0 + rng.normal(0.0, cv, size=c.size))
                rc = kg.analyze_curve(c, k_obs=yc, n_bootstrap=0)
                self.assertNotEqual(rc.status, StatusLabel.NUMERICALLY_UNSTABLE)

                yl = (10.0 * c) * (1.0 + rng.normal(0.0, cv, size=c.size))
                rl = kg.analyze_curve(c, k_obs=yl, n_bootstrap=0)
                self.assertNotEqual(rl.status, StatusLabel.NUMERICALLY_UNSTABLE)

    def test_b06_cbug03_unbalanced_biorep_unified_likelihood_and_satterthwaite_m0(self):
        """B-06 / C-BUG-03 / C-12: Unbalanced biorep_ids keeps point estimate inside CI, validates lengths, uses m_0."""
        c_grid = np.array([2.0, 6.0, 20.0, 60.0, 200.0]) * 1e-6
        c, y, br = [], [], []
        for name, kt, Kt, n_tech in [("BR1", 6.0e-4, 5.0e-6, 1), ("BR3", 6.2e-4, 6.0e-6, 1), ("BR2", 1.5e-3, 120.0e-6, 20)]:
            for ci in c_grid:
                val = float(kg.hyperbolic_rate(ci, kt, Kt))
                c.extend([ci] * n_tech)
                y.extend([val] * n_tech)
                br.extend([name] * n_tech)

        rep = kg.analyze_curve(c, k_obs=y, biorep_ids=br, n_bootstrap=40, seed=42)
        est = rep.estimates["kinetic_KI"]
        self.assertIsNotNone(est.value)
        self.assertIsNotNone(est.ci_low)
        self.assertIsNotNone(est.ci_high)
        # Point estimate MUST lie strictly inside its own 90% CI!
        self.assertLessEqual(est.ci_low, est.value)
        self.assertLessEqual(est.value, est.ci_high)

        # Mismatched lengths & None entries must raise ValueError everywhere
        with self.assertRaises(ValueError):
            kg.estimate_technical_icc([1e-6, 2e-6, 5e-6, 10e-6], [1e-4, 2e-4, 3e-4, 4e-4], ["BR1", "BR2"])
        with self.assertRaises(ValueError):
            kg.analyze_curve([1e-6, 2e-6, 5e-6, 10e-6], k_obs=[1e-4, 2e-4, 3e-4, 4e-4], biorep_ids=["BR1", None, "BR1", "BR2"])
        with self.assertRaises(ValueError):
            kg.analyze_curve([1e-6, 2e-6, 5e-6, 10e-6], occupancies=[0.1, 0.2, 0.4, 0.6], incubation_time=3600.0, biorep_ids=["BR1", "BR2"])

        # Exact Satterthwaite m_0 verification on unbalanced single-concentration groups [1, 1, 12] (N=14, a=3 -> m0 = (14 - 146/14)/2 = 1.7857)
        c_u = np.full(14, 20e-6)
        y_u = np.array([1.0, 2.0] + [10.0 + 0.1 * i for i in range(12)]) * 1e-4
        br_u = ["A", "B"] + ["C"] * 12
        icc_u, _, n_ind_u = kg.estimate_technical_icc(c_u, y_u, br_u)
        self.assertEqual(n_ind_u, 3)
        # Compute exact analytical Satterthwaite ICC:
        gA, gB, gC = y_u[:1], y_u[1:2], y_u[2:]
        gm = np.mean(y_u)
        ssb = 1 * (gA.mean() - gm) ** 2 + 1 * (gB.mean() - gm) ** 2 + 12 * (gC.mean() - gm) ** 2
        ssw = np.sum((gC - gC.mean()) ** 2)
        msb = ssb / 2.0
        msw = ssw / 11.0
        m0 = (14.0 - (1 + 1 + 144) / 14.0) / 2.0
        vb = max(0.0, (msb - msw) / m0)
        expected_icc = vb / (vb + msw)
        self.assertAlmostEqual(icc_u, expected_icc, places=10)

    def test_b04_df2_chi2_scaled_bootstrap_restores_nominal_coverage(self):
        """B-04: Homoscedastic df=2 parametric bootstrap with chi^2_df scaling achieves ~90% coverage (not 78%)."""
        c = np.array([20e-6, 20e-6, 50e-6, 50e-6])
        k_true, K_true = 8.0e-4, 15.0e-6
        y_clean = kg.hyperbolic_rate(c, k_true, K_true)
        sigma = 0.02 * k_true
        rng = np.random.default_rng(2026)
        cov_K = 0
        cov_eff = 0
        n_trials = 80
        for i in range(n_trials):
            y = y_clean + rng.normal(0.0, sigma, size=4)
            fit = kg.fit_nested_models(c, y)
            ident = kg.compute_identifiability(c, y, fit, ci_level=0.90, n_bootstrap=80, seed=7000 + i)
            if ident.bootstrap_KI_ci90 and ident.bootstrap_KI_ci90[0] <= K_true <= ident.bootstrap_KI_ci90[1]:
                cov_K += 1
            if ident.bootstrap_eff_ci90 and ident.bootstrap_eff_ci90[0] <= (k_true / K_true) <= ident.bootstrap_eff_ci90[1]:
                cov_eff += 1
        self.assertGreaterEqual(cov_K / n_trials, 0.85, f"df=2 boot K_I coverage too low: {cov_K}/{n_trials}")
        self.assertGreaterEqual(cov_eff / n_trials, 0.85, f"df=2 boot eff coverage too low: {cov_eff}/{n_trials}")

    def test_cbug04_noiseless_multipoint_supported_with_warning(self):
        """C-BUG-04: Exact noiseless multi-point hyperbolic curves classify SUPPORTED with zero-variance warning."""
        c = np.array([1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4])
        y = kg.hyperbolic_rate(c, 2.5e-3, 2.0e-5)
        rep = kg.analyze_curve(c, k_obs=y, n_bootstrap=0)
        self.assertEqual(rep.status, StatusLabel.INDIVIDUAL_PARAMETERS_SUPPORTED)
        self.assertTrue(rep.identifiability.practical_identifiable)
        self.assertTrue(any("noiseless" in w.lower() for w in rep.identifiability_warnings))

    def test_cbug05_d01_ddrtc_rejects_garbage_curves_and_returns_typed_report(self):
        """C-BUG-05 / D-01: fit_ddrtc_diagonal rejects zero/negative/saturated/decreasing curves and returns DDRTCReport."""
        c = [1e-6, 5e-6, 20e-6, 80e-6]
        t = [60.0, 300.0, 1800.0, 3600.0]

        for occ, expected_status in [
            ([0.0, 0.0, 0.0, 0.0], StatusLabel.NOT_IDENTIFIABLE),
            ([-0.2, -0.1, -0.3, -0.1], StatusLabel.NOT_IDENTIFIABLE),
            ([1.0, 1.0, 1.0, 1.0], StatusLabel.BOUND_ONLY),
            ([0.9, 0.7, 0.4, 0.1], StatusLabel.NOT_IDENTIFIABLE),
        ]:
            out = kg.fit_ddrtc_diagonal(c, t, occ, n_bootstrap=0)
            self.assertIsInstance(out, DDRTCReport)
            self.assertEqual(out.status, expected_status)
            self.assertEqual(out["status"], expected_status.value)
            self.assertFalse(out.composite_efficiency.is_identifiable)
            # Strict JSON must succeed
            json.dumps(out.to_dict(), allow_nan=False)

        with self.assertRaises(ValueError):
            kg.fit_ddrtc_diagonal([np.nan, 5e-6, 20e-6], [60.0, 300.0, 1800.0], [0.1, 0.3, 0.8], n_bootstrap=0)

    def test_cbug06_fixed_point_single_point_prior_capped_at_bound_only(self):
        """C-BUG-06: Fixed-point k_inact prior (log10_sd=0) is capped at BOUND_ONLY (never WEAKLY_IDENTIFIED)."""
        sp = kg.analyze_single_point(
            20e-6, 3600.0, 0.50, kinact_prior_median=5.0e-3, kinact_prior_log10_sd=0.0,
            occupancy_sd=0.025, n_mc=3000, seed=11
        )
        self.assertEqual(sp.status, StatusLabel.BOUND_ONLY)
        self.assertTrue(sp.kinact_prior_summary["is_fixed_point_prior"])

    def test_cbug07_strict_rfc8259_json_across_all_edge_cases(self):
        """C-BUG-07: to_dict() and to_json() strictly satisfy RFC-8259 (allow_nan=False) on all edge cases."""
        cases = [
            kg.analyze_curve([1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4], k_obs=kg.hyperbolic_rate(np.array([1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4]), 2.5e-3, 2e-5), n_bootstrap=0),
            kg.analyze_curve([10e-6, 20e-6, 50e-6, 100e-6], k_obs=[0.0, 0.0, 0.0, 0.0], n_bootstrap=0),
            kg.analyze_curve([20e-6, 20e-6, 20e-6], k_obs=[1e-4, 1.1e-4, 0.9e-4], n_bootstrap=0),
            kg.analyze_curve([20e-6, 50e-6], k_obs=[1e-4, 3e-4], n_bootstrap=0),
            kg.analyze_curve([20e-6, 50e-6], k_obs=[3e-4, 2.5e-4], n_bootstrap=0),
            kg.analyze_single_point(20e-6, 3600.0, 0.0, kinact_prior_median=5e-4, kinact_prior_log10_sd=0.2, n_mc=500),
            kg.analyze_single_point(20e-6, 3600.0, 1.0, kinact_prior_median=5e-4, kinact_prior_log10_sd=0.2, n_mc=500),
            kg.fit_ddrtc_diagonal([1e-6, 5e-6, 20e-6], [60.0, 300.0, 1800.0], [0.0, 0.0, 0.0], n_bootstrap=0),
            kg.fit_ddrtc_diagonal([1e-6, 5e-6, 20e-6], [60.0, 300.0, 1800.0], [1.0, 1.0, 1.0], n_bootstrap=0),
        ]
        for idx, obj in enumerate(cases):
            payload = obj.to_dict(strict_json=True)
            s = json.dumps(payload, allow_nan=False)
            self.assertIsInstance(s, str, f"Case {idx} failed strict JSON")
            self.assertEqual(obj.to_json(), s)

    def test_cbug09_censoring_semantics_and_warnings(self):
        """C-BUG-09: Left-censored occ<=0 gives prob_nonpositive_KI=0.0; right-censored discloses ceiling; curve warns."""
        sp0 = kg.analyze_single_point(20e-6, 3600.0, 0.0, kinact_prior_median=5e-4, kinact_prior_log10_sd=0.2, occupancy_sd=0.0, n_mc=1000)
        self.assertEqual(sp0.prob_nonpositive_KI, 0.0)

        sp1 = kg.analyze_single_point(20e-6, 3600.0, 1.0, kinact_prior_median=5e-4, kinact_prior_log10_sd=0.2, occ_detection_ceiling=0.95, n_mc=1000)
        self.assertIn("0.950", sp1.composite_efficiency.note)
        expected_lb = -math.log(1.0 - 0.95) / (3600.0 * 20e-6)
        self.assertAlmostEqual(sp1.composite_efficiency.bound_value, expected_lb, places=6)

        rep_cens = kg.analyze_curve([5e-6, 15e-6, 50e-6, 150e-6], occupancies=[-2.0, 0.30, 0.70, 1.0], incubation_time=3600.0, n_bootstrap=0)
        joined_w = " ".join(rep_cens.solver_warnings).lower()
        self.assertIn("unphysical", joined_w)
        self.assertIn("right-censored", joined_w)

    def test_cbug10_d02_m01_m02_validation_typing_cmin_and_citation(self):
        """C-BUG-10 / D-02 / M-01 / M-02: Typing hints, 9 input guards, unit validation, c_min bound, CITATION.cff."""
        # typing.get_type_hints works cleanly (Any imported)
        hints = typing.get_type_hints(_collapse_by_biorep)
        self.assertIn("biorep_ids", hints)

        # Defensive argument validation
        with self.assertRaises(ValueError):
            kg.analyze_curve([10e-6, 50e-6], k_obs=[1e-4, 2e-4], noise_sd=-1e-5, n_bootstrap=0)
        with self.assertRaises(ValueError):
            kg.analyze_curve([10e-6, 50e-6], k_obs=[1e-4, 2e-4], noise_cv=-0.1, n_bootstrap=0)
        with self.assertRaises(ValueError):
            kg.analyze_curve([10e-6, 50e-6], k_obs=[1e-4, 2e-4], n_bootstrap=-5)
        with self.assertRaises(ValueError):
            kg.analyze_curve([10e-6, 50e-6], k_obs=[1e-4, 2e-4], alpha_f_test=-0.05, n_bootstrap=0)
        with self.assertRaises(ValueError):
            kg.analyze_curve([10e-6, 50e-6], k_obs=[1e-4, 2e-4], ci_level=1.0, n_bootstrap=0)
        with self.assertRaises(ValueError):
            kg.analyze_curve([10e-6, 50e-6], occupancies=[0.2, 0.4, 0.6], incubation_time=3600.0, n_bootstrap=0)
        with self.assertRaises(ValueError):
            kg.analyze_curve([10e-6, 50e-6], occupancies=[0.2, 0.4], incubation_time=-10.0, n_bootstrap=0)
        with self.assertRaises(ValueError):
            kg.analyze_curve([10e-6, 50e-6], k_obs=[1e-4, 2e-4], conc_unit="  ", n_bootstrap=0)
        with self.assertRaises(ValueError):
            kg.analyze_single_point(20e-6, 3600.0, 0.5, kinact_prior_median=5e-4, occupancy_sd=-0.01)
        with self.assertRaises(ValueError):
            kg.analyze_single_point(20e-6, 3600.0, 0.5, kinact_prior_median=5e-4, n_mc=0)
        with self.assertRaises(ValueError):
            kg.analyze_single_point(20e-6, 3600.0, 0.5, kinact_prior_median=5e-4, ci_level=1.5)

        # M-01: Saturated const_limit lower bound uses c_min (NOT c_max!)
        c_sat = np.array([50e-6, 100e-6, 200e-6, 400e-6])
        rep_sat = kg.analyze_curve(c_sat, k_obs=[1e-3, 1e-3, 1e-3, 1e-3], n_bootstrap=0)
        self.assertEqual(rep_sat.status, StatusLabel.BOUND_ONLY)
        self.assertAlmostEqual(rep_sat.estimates["kinact_over_KI"].bound_value, 1e-3 / 50e-6, places=6)

        # M-02: CITATION.cff Lin et al. (2025) title
        cff = Path(__file__).resolve().parents[1] / "CITATION.cff"
        cff_txt = cff.read_text(encoding="utf-8")
        self.assertIn("COOKIE-Pro: covalent inhibitor binding kinetics profiling on the proteome scale", cff_txt)

    def test_cbug08_benchmark_cli_accepts_out_dir_alias(self):
        """C-BUG-08: benchmarks/run_synthetic_benchmark.py --help lists both --outdir and --out-dir."""
        bench = Path(__file__).resolve().parents[1] / "benchmarks" / "run_synthetic_benchmark.py"
        proc = subprocess.run([sys.executable, "-B", str(bench), "--help"], capture_output=True, text=True, check=True)
        self.assertIn("--outdir", proc.stdout)
        self.assertIn("--out-dir", proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
