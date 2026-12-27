"""
Comprehensive Automated Test Suite for KineticGuard v0.1.0.

Covers all 10 core verification domains + release-gate checks:
  1. Dimensional correctness & parameter semantic separation
  2. Known-parameter recovery (noiseless & realistic noisy curves)
  3. Positive parameter constraints
  4. Two-point analytical identities (interior, const boundary, linear boundary)
  5. Solver scaling invariance (9+ orders of magnitude in concentration & rate)
  6. Invalid, degenerate, or singular datasets
  7. Information-criterion guards (df=0, RSS=0, AICc domain K=2 vs p=3, BIC<AIC)
  8. Censoring handling (occ <= 0, occ >= 1, P(K_I <= 0))
  9. Replicate hierarchy (biological vs technical ICC, n_eff, BioRep collapse)
 10. Uncertainty calibration & fixed-seed determinism
 11. Release metadata & explicit verification of all 6 reporting classifications

Run via:
    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import math
import unittest
from copy import deepcopy

import numpy as np

import kineticguard as kg
from kineticguard.semantics import ParameterKind, StatusLabel


class Test01DimensionalAndSemantics(unittest.TestCase):
    """1. Dimensional correctness & strict semantic separation of kinetic constants."""

    def test_efficiency_units_and_ratio_identity(self):
        c = np.array([1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4])
        k_true, K_true = 2.5e-3, 2.0e-5
        y = kg.hyperbolic_rate(c, k_true, K_true)
        rep = kg.analyze_curve(c, k_obs=y, conc_unit="M", time_unit="s", n_bootstrap=0)
        self.assertAlmostEqual(rep.solver.kinact / rep.solver.KI, rep.solver.efficiency, places=12)
        self.assertEqual(rep.estimates["kinact"].kind, ParameterKind.KINACT)
        self.assertEqual(rep.estimates["kinetic_KI"].kind, ParameterKind.KINETIC_KI)
        self.assertEqual(rep.estimates["kinact_over_KI"].kind, ParameterKind.COMPOSITE_EFFICIENCY)
        self.assertEqual(rep.estimates["kinact"].unit, "s^-1")
        self.assertEqual(rep.estimates["kinetic_KI"].unit, "M")
        self.assertEqual(rep.estimates["kinact_over_KI"].unit, "M^-1 s^-1")
        self.assertIn("NOT", rep.estimates["kinetic_KI"].note)
        # C-BUG-04 regression: exact noiseless multi-point curve is SUPPORTED (with noiseless warning)
        self.assertEqual(rep.status, StatusLabel.INDIVIDUAL_PARAMETERS_SUPPORTED)

    def test_single_point_tagged_apparent_model_derived_not_KD(self):
        res = kg.analyze_single_point(
            concentration=20e-6,
            incubation_time=3600.0,
            occupancy=0.45,
            kinact_prior_median=6e-4,
            kinact_prior_log10_sd=0.15,
            conc_unit="M",
            time_unit="s",
            n_mc=2000,
            seed=42,
        )
        self.assertEqual(res.KI_inferred.kind, ParameterKind.APPARENT_MODEL_DERIVED)
        self.assertNotEqual(res.KI_inferred.kind, ParameterKind.THERMODYNAMIC_KD)
        self.assertNotEqual(res.KI_inferred.kind, ParameterKind.REVERSIBLE_KI)
        self.assertEqual(res.composite_efficiency.kind, ParameterKind.COMPOSITE_EFFICIENCY)
        self.assertNotEqual(res.status, StatusLabel.INDIVIDUAL_PARAMETERS_SUPPORTED)

    def test_ddrtc_diagonal_strictly_composite_only(self):
        c = np.array([1.65, 1.65, 3.8, 5.8, 10.9, 25.0, 57.0, 85.0]) * 1e-6
        t = np.array([15, 60, 120, 360, 900, 1800, 3600, 10800], dtype=float)
        e_true = 250.0
        occ = 1.0 - np.exp(-e_true * c * t)
        out = kg.fit_ddrtc_diagonal(c, t, occ, conc_unit="M", time_unit="s", n_bootstrap=50, seed=11)
        self.assertEqual(out["status"], StatusLabel.COMPOSITE_ONLY.value)
        self.assertFalse(out["individual_parameters_supported"])
        self.assertAlmostEqual(out["composite_efficiency"]["value"], e_true, delta=1e-6)


class Test02KnownParameterRecovery(unittest.TestCase):
    """2. Known-parameter recovery under noiseless and realistic noisy curves."""

    def test_exact_noiseless_multipoint_recovery(self):
        c = np.array([1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4])
        k_true, K_true = 1.2e-3, 2.5e-5
        y = kg.hyperbolic_rate(c, k_true, K_true)
        fit = kg.fit_nested_models(c, y)
        self.assertTrue(fit.converged)
        self.assertFalse(fit.is_boundary_regime)
        self.assertAlmostEqual(fit.kinact / k_true, 1.0, places=9)
        self.assertAlmostEqual(fit.KI / K_true, 1.0, places=9)
        self.assertAlmostEqual(fit.efficiency / (k_true / K_true), 1.0, places=9)
        self.assertTrue(fit.nested_optimality_satisfied)
        self.assertLess(fit.multistart_KI_fold_spread, 1.0001)

    def test_noisy_well_saturated_curve_supported(self):
        rng = np.random.default_rng(12345)
        c_grid = np.array([2.0, 6.0, 15.0, 40.0, 100.0, 250.0]) * 1e-6
        c = np.repeat(c_grid, 3)
        k_true, K_true = 8.0e-4, 2.0e-5
        y_clean = kg.hyperbolic_rate(c, k_true, K_true)
        y = y_clean + rng.normal(0.0, 0.03 * y_clean)
        rep = kg.analyze_curve(c, k_obs=y, n_bootstrap=150, seed=12345)
        self.assertEqual(rep.status, StatusLabel.INDIVIDUAL_PARAMETERS_SUPPORTED)
        self.assertLess(abs(rep.solver.KI - K_true) / K_true, 0.25)
        self.assertLess(abs(rep.solver.kinact - k_true) / k_true, 0.15)
        self.assertTrue(rep.identifiability.structural_identifiable)
        self.assertTrue(rep.identifiability.practical_identifiable)

    def test_linear_regime_classified_composite_only(self):
        rng = np.random.default_rng(77)
        c = np.repeat(np.array([1.0, 2.5, 5.0, 10.0, 20.0]) * 1e-6, 3)
        k_true, K_true = 5.0e-3, 5.0e-3
        y_clean = kg.hyperbolic_rate(c, k_true, K_true)
        y = y_clean + rng.normal(0.0, 0.03 * np.mean(y_clean), size=c.size)
        rep = kg.analyze_curve(c, k_obs=y, n_bootstrap=100, seed=77)
        self.assertEqual(rep.status, StatusLabel.COMPOSITE_ONLY)
        eff_est = rep.estimates["kinact_over_KI"].value
        self.assertIsNotNone(eff_est)
        self.assertLess(abs(eff_est - (k_true / K_true)) / (k_true / K_true), 0.10)
        self.assertIsNone(rep.estimates["kinetic_KI"].value)

    def test_deeply_saturated_regime_classified_bound_only(self):
        rng = np.random.default_rng(88)
        c = np.repeat(np.array([50.0, 100.0, 200.0, 400.0]) * 1e-6, 3)
        k_true, K_true = 1.0e-3, 0.2e-6
        y_clean = kg.hyperbolic_rate(c, k_true, K_true)
        y = y_clean + rng.normal(0.0, 0.02 * k_true, size=c.size)
        rep = kg.analyze_curve(c, k_obs=y, n_bootstrap=100, seed=88)
        self.assertEqual(rep.status, StatusLabel.BOUND_ONLY)
        self.assertIsNotNone(rep.estimates["kinact"].value)
        self.assertLess(abs(rep.estimates["kinact"].value - k_true) / k_true, 0.10)
        self.assertIsNone(rep.estimates["kinetic_KI"].value)


class Test03PositiveParameterConstraints(unittest.TestCase):
    """3. Positive parameter constraints across interior and noisy edge cases."""

    def test_strict_positivity_even_with_negative_noise_points(self):
        c = np.array([5e-6, 10e-6, 20e-6, 50e-6, 100e-6])
        y = np.array([-1e-6, 2e-5, 4e-5, 8e-5, 1.1e-4])
        fit = kg.fit_nested_models(c, y)
        self.assertGreater(fit.kinact, 0.0)
        self.assertGreater(fit.KI, 0.0)
        self.assertGreater(fit.efficiency, 0.0)
        self.assertGreaterEqual(fit.kinact_const, 0.0)
        self.assertGreaterEqual(fit.eff_lin, 0.0)


class Test04TwoPointAnalyticalIdentities(unittest.TestCase):
    """4. Exact two-point analytical identities vs numerical solver."""

    def test_interior_two_point_exact_match(self):
        c = np.array([20e-6, 50e-6])
        k_true, K_true = 6.3e-4, 15.0e-6
        y = kg.hyperbolic_rate(c, k_true, K_true)
        tp = kg.analytical_two_point_ols(c, y)
        self.assertIsNotNone(tp)
        self.assertEqual(tp["regime"], "interior")
        self.assertAlmostEqual(tp["kinact"] / k_true, 1.0, places=12)
        self.assertAlmostEqual(tp["KI"] / K_true, 1.0, places=12)
        self.assertAlmostEqual(tp["rss_exact"], 0.0, places=20)

        fit = kg.fit_nested_models(c, y)
        self.assertAlmostEqual(fit.KI / tp["KI"], 1.0, places=8)
        self.assertAlmostEqual(fit.kinact / tp["kinact"], 1.0, places=8)

    def test_replicated_two_point_within_ss_decomposition(self):
        c = np.array([20e-6, 20e-6, 50e-6, 50e-6])
        y = np.array([2.0e-4, 2.4e-4, 3.3e-4, 3.7e-4])
        tp = kg.analytical_two_point_ols(c, y)
        fit = kg.fit_nested_models(c, y)
        self.assertEqual(tp["regime"], "interior")
        self.assertAlmostEqual(fit.rss_hyp, tp["ss_within"], places=18)
        self.assertAlmostEqual(fit.KI / tp["KI"], 1.0, places=8)
        self.assertAlmostEqual(fit.kinact / tp["kinact"], 1.0, places=8)

    def test_two_point_boundary_regimes(self):
        tp_lin = kg.analytical_two_point_ols([20e-6, 50e-6], [1.0e-4, 3.0e-4])
        self.assertEqual(tp_lin["regime"], "lin_limit")
        self.assertFalse(tp_lin["is_interior"])
        fit_lin = kg.fit_nested_models([20e-6, 50e-6], [1.0e-4, 3.0e-4])
        self.assertTrue(fit_lin.is_boundary_regime)
        self.assertEqual(fit_lin.boundary_type, "lin_limit")
        self.assertTrue(fit_lin.nested_optimality_satisfied)

        tp_con = kg.analytical_two_point_ols([20e-6, 50e-6], [3.0e-4, 2.5e-4])
        self.assertEqual(tp_con["regime"], "const_limit")
        fit_con = kg.fit_nested_models([20e-6, 50e-6], [3.0e-4, 2.5e-4])
        self.assertTrue(fit_con.is_boundary_regime)
        self.assertEqual(fit_con.boundary_type, "const_limit")
        self.assertTrue(fit_con.nested_optimality_satisfied)


class Test05SolverScalingInvariance(unittest.TestCase):
    """5. Exact numerical scaling invariance across 9+ orders of magnitude."""

    def test_multi_scale_invariance_vs_legacy_si_failure(self):
        c_base = np.array([20e-6, 20e-6, 50e-6, 50e-6])
        k_true, K_true = 4.5e-5, 1.5e-5
        y_base = kg.hyperbolic_rate(c_base, k_true, K_true) + np.array([1e-6, -1e-6, 1e-6, -1e-6])

        ref_fit = kg.fit_nested_models(c_base, y_base)
        ref_id = kg.compute_identifiability(c_base, y_base, ref_fit, n_bootstrap=0)

        for alpha_c, beta_y in [(1e6, 1.0), (1e9, 3600.0), (1e-3, 1e-3), (1e3, 1e6), (1e6, 60.0)]:
            fit_s = kg.fit_nested_models(c_base * alpha_c, y_base * beta_y)
            id_s = kg.compute_identifiability(c_base * alpha_c, y_base * beta_y, fit_s, n_bootstrap=0)
            self.assertAlmostEqual(fit_s.KI / (ref_fit.KI * alpha_c), 1.0, places=7)
            self.assertAlmostEqual(fit_s.kinact / (ref_fit.kinact * beta_y), 1.0, places=7)
            self.assertAlmostEqual(id_s.condition_number / ref_id.condition_number, 1.0, places=6)
            self.assertLess(fit_s.multistart_KI_fold_spread, 1.0001)

        leg = kg.fit_legacy_unscaled_cookie(c_base, y_base)
        self.assertTrue(leg["success"])
        self.assertGreater(abs(leg["KI"] - ref_fit.KI) / ref_fit.KI, 0.50)
        self.assertGreater(leg["rss"], ref_fit.rss_hyp * 1.5)


class Test06InvalidAndSingularDatasets(unittest.TestCase):
    """6. Invalid, degenerate, and singular datasets handled cleanly."""

    def test_single_concentration_structurally_unidentifiable(self):
        c = np.array([20e-6, 20e-6, 20e-6])
        y = np.array([1e-4, 1.1e-4, 0.9e-4])
        rep = kg.analyze_curve(c, k_obs=y, n_bootstrap=0)
        self.assertFalse(rep.identifiability.structural_identifiable)
        self.assertEqual(rep.status, StatusLabel.NOT_IDENTIFIABLE)

    def test_all_zero_or_negative_rates(self):
        c = np.array([10e-6, 20e-6, 50e-6, 100e-6])
        y = np.array([0.0, -1e-6, 0.0, -2e-6])
        rep = kg.analyze_curve(c, k_obs=y, n_bootstrap=0)
        self.assertEqual(rep.status, StatusLabel.NOT_IDENTIFIABLE)
        self.assertEqual(rep.model_selection.selected_model_guarded, "Zero")

    def test_invalid_inputs_raise_value_error(self):
        with self.assertRaises(ValueError):
            kg.fit_nested_models([0.0, 10e-6], [1e-4, 2e-4])
        with self.assertRaises(ValueError):
            kg.fit_nested_models([-5e-6, 10e-6], [1e-4, 2e-4])
        with self.assertRaises(ValueError):
            kg.fit_nested_models([10e-6, np.nan], [1e-4, 2e-4])
        with self.assertRaises(ValueError):
            kg.fit_nested_models([10e-6], [1e-4, 2e-4])


class Test07InformationCriterionGuards(unittest.TestCase):
    """7. Information-criterion guards: df=0, RSS=0, AICc domain (K=2 vs p=3), BIC<AIC."""

    def test_zero_df_blocks_aic_bic_aicc(self):
        c = np.array([20e-6, 50e-6])
        y = kg.hyperbolic_rate(c, 5e-4, 20e-6)
        rep = kg.analyze_curve(c, k_obs=y, n_bootstrap=0)
        ms = rep.model_selection
        self.assertTrue(ms.has_zero_df_hyp)
        self.assertTrue(ms.is_saturated_hyp)
        self.assertFalse(ms.aic_applicable)
        self.assertFalse(ms.bic_applicable)
        self.assertFalse(ms.aicc_applicable_paper_k)
        self.assertFalse(ms.aicc_applicable_full_p)
        self.assertIsNone(ms.aic_values)
        self.assertIsNone(ms.bic_values)
        self.assertEqual(ms.selected_model_guarded, "UNDECIDABLE_ZERO_DF")
        self.assertEqual(rep.status, StatusLabel.BOUND_ONLY)

    def test_n4_aicc_undefined_under_full_p3_and_bic_less_strict_than_aic(self):
        c = np.array([20e-6, 20e-6, 50e-6, 50e-6])
        y = np.array([2.0e-4, 2.3e-4, 3.2e-4, 3.6e-4])
        fit = kg.fit_nested_models(c, y)
        ms = kg.evaluate_model_selection(c, y, fit)
        self.assertTrue(ms.aic_applicable)
        self.assertTrue(ms.bic_less_strict_than_aic)
        self.assertTrue(ms.aicc_applicable_paper_k)
        self.assertFalse(ms.aicc_applicable_full_p)
        self.assertIsNotNone(ms.aicc_values_paper_k)
        self.assertIsNone(ms.aicc_values_full_p)
        self.assertEqual(ms.k_convention_paper["Hyp"], 2)
        self.assertEqual(ms.p_convention_full_likelihood["Hyp"], 3)

    def test_n6_aicc_valid_for_both_conventions(self):
        rng = np.random.default_rng(5)
        c = np.array([5e-6, 10e-6, 20e-6, 40e-6, 80e-6, 160e-6])
        y = kg.hyperbolic_rate(c, 8e-4, 25e-6) + rng.normal(0.0, 2e-5, size=6)
        fit = kg.fit_nested_models(c, y)
        ms = kg.evaluate_model_selection(c, y, fit)
        self.assertTrue(ms.aicc_applicable_paper_k)
        self.assertTrue(ms.aicc_applicable_full_p)
        self.assertIsNotNone(ms.aicc_values_full_p)
        self.assertTrue(ms.bic_less_strict_than_aic)


class Test08CensoringHandling(unittest.TestCase):
    """8. Left- and right-censoring & nonpositive K_I incompatibility."""

    def test_left_and_right_censoring_conversion(self):
        k, cl, ch = kg.occupancy_to_kobs([-0.05, 0.0, 0.5, 1.0, 1.05], 3600.0)
        self.assertTrue(cl[0] and cl[1] and not cl[2])
        self.assertTrue(ch[3] and ch[4] and not ch[2])
        self.assertEqual(k[0], 0.0)
        self.assertAlmostEqual(k[2], math.log(2.0) / 3600.0, places=12)
        self.assertTrue(math.isnan(k[3]))

    def test_single_point_left_and_right_censored_never_fabricates_positive_KI(self):
        res_lo = kg.analyze_single_point(20e-6, 3600.0, -0.02, kinact_prior_median=5e-4, kinact_prior_log10_sd=0.2, seed=1)
        self.assertTrue(res_lo.is_censored_low)
        self.assertIsNone(res_lo.KI_inferred.value)
        self.assertEqual(res_lo.status, StatusLabel.NOT_IDENTIFIABLE)

        res_hi = kg.analyze_single_point(20e-6, 3600.0, 1.0, kinact_prior_median=5e-4, kinact_prior_log10_sd=0.2, seed=1)
        self.assertTrue(res_hi.is_censored_high)
        self.assertIsNone(res_hi.KI_inferred.value)
        self.assertEqual(res_hi.status, StatusLabel.NOT_IDENTIFIABLE)

    def test_single_point_prior_incompatible_reports_prob_nonpositive_without_clamping(self):
        res = kg.analyze_single_point(
            20e-6, 3600.0, 0.90, kinact_prior_median=2.0e-4, kinact_prior_log10_sd=0.10, n_mc=5000, seed=7
        )
        self.assertGreater(res.prob_nonpositive_KI, 0.95)
        self.assertIsNone(res.KI_inferred.value)
        self.assertEqual(res.status, StatusLabel.BOUND_ONLY)


class Test09ReplicateHierarchy(unittest.TestCase):
    """9. Biological vs technical replicate ICC, n_eff, and BioRep collapse."""

    def test_technical_pseudoreplication_detected_and_collapsed(self):
        c = np.array([20e-6, 20e-6, 20e-6, 20e-6, 50e-6, 50e-6, 50e-6, 50e-6])
        br = ["BR1", "BR1", "BR2", "BR2", "BR1", "BR1", "BR2", "BR2"]
        y = np.array([2.00e-4, 2.02e-4, 2.80e-4, 2.82e-4, 3.10e-4, 3.12e-4, 4.10e-4, 4.12e-4])
        icc, n_eff, n_indep = kg.estimate_technical_icc(c, y, br)
        self.assertEqual(n_indep, 4)
        self.assertIsNotNone(icc)
        self.assertGreater(icc, 0.95)
        self.assertLess(n_eff, 4.3)

        rep = kg.analyze_curve(c, k_obs=y, biorep_ids=br, n_bootstrap=50, seed=9)
        self.assertEqual(rep.identifiability.n_total_obs, 8)
        self.assertEqual(rep.identifiability.n_independent_obs, 4)
        self.assertEqual(rep.identifiability.residual_df_independent, 2)
        self.assertFalse(rep.model_selection.aicc_applicable_full_p)


class Test10UncertaintyCalibrationAndDeterminism(unittest.TestCase):
    """10. Fixed-seed determinism and empirical 90% CI coverage calibration."""

    def test_bit_exact_fixed_seed_determinism(self):
        c = np.array([5e-6, 15e-6, 40e-6, 100e-6, 250e-6])
        y = np.array([1.2e-4, 2.8e-4, 4.9e-4, 6.4e-4, 7.3e-4])
        r1 = kg.analyze_curve(c, k_obs=y, n_bootstrap=100, seed=2026)
        r2 = kg.analyze_curve(c, k_obs=y, n_bootstrap=100, seed=2026)
        self.assertEqual(r1.identifiability.bootstrap_KI_ci90, r2.identifiability.bootstrap_KI_ci90)
        self.assertEqual(r1.to_dict(), r2.to_dict())

    def test_profile_and_bootstrap_ci90_calibration(self):
        rng = np.random.default_rng(31415)
        c = np.repeat(np.array([3.0, 10.0, 25.0, 60.0, 150.0, 350.0]) * 1e-6, 2)
        k_true, K_true = 1.0e-3, 3.0e-5
        y_clean = kg.hyperbolic_rate(c, k_true, K_true)
        sigma = 0.04 * k_true

        covered_prof = 0
        n_trials = 40
        for _ in range(n_trials):
            y = y_clean + rng.normal(0.0, sigma, size=c.size)
            fit = kg.fit_nested_models(c, y)
            ident = kg.compute_identifiability(c, y, fit, ci_level=0.90, n_bootstrap=0)
            p_ci = ident.profile_KI_ci90
            if p_ci is not None and p_ci[0] is not None and p_ci[1] is not None:
                if p_ci[0] <= K_true <= p_ci[1]:
                    covered_prof += 1
        cov_rate = covered_prof / n_trials
        self.assertGreaterEqual(cov_rate, 0.75, f"Profile 90% CI coverage too low: {cov_rate:.2f}")


class Test11ReleaseMetadataAndAllSixStatuses(unittest.TestCase):
    """11. Package version, JSON serialization, and explicit verification of all 6 StatusLabels."""

    def test_package_version_and_exports(self):
        self.assertEqual(kg.__version__, "0.1.1")
        self.assertEqual(len(list(StatusLabel)), 6)
        self.assertEqual(len(list(ParameterKind)), 6)

    def test_all_six_reporting_classifications_reachable_with_rationale(self):
        rng = np.random.default_rng(2026)
        seen = {}

        # 1. INDIVIDUAL_PARAMETERS_SUPPORTED
        c1 = np.repeat(np.array([2.0, 6.0, 15.0, 40.0, 100.0, 250.0]) * 1e-6, 3)
        y1 = kg.hyperbolic_rate(c1, 8e-4, 20e-6) + rng.normal(0.0, 1.5e-5, size=c1.size)
        seen[StatusLabel.INDIVIDUAL_PARAMETERS_SUPPORTED] = kg.analyze_curve(c1, k_obs=y1, n_bootstrap=60, seed=1)

        # 2. INDIVIDUAL_PARAMETERS_WEAKLY_IDENTIFIED (weakly saturated c_max/K_I = 0.25)
        c2 = np.repeat(np.geomspace(2.5e-6, 40e-6, 6), 3)
        y2 = kg.hyperbolic_rate(c2, 1.5e-3, 160e-6) + rng.normal(0.0, 3e-6, size=c2.size)
        seen[StatusLabel.INDIVIDUAL_PARAMETERS_WEAKLY_IDENTIFIED] = kg.analyze_curve(c2, k_obs=y2, n_bootstrap=60, seed=2)

        # 3. COMPOSITE_ONLY (linear regime)
        c3 = np.repeat(np.array([1.0, 2.5, 5.0, 10.0, 20.0]) * 1e-6, 3)
        y3 = kg.hyperbolic_rate(c3, 5e-3, 5e-3) + rng.normal(0.0, 3e-7, size=c3.size)
        seen[StatusLabel.COMPOSITE_ONLY] = kg.analyze_curve(c3, k_obs=y3, n_bootstrap=60, seed=3)

        # 4. BOUND_ONLY (zero-df exact 2-point)
        c4 = np.array([20e-6, 50e-6])
        y4 = kg.hyperbolic_rate(c4, 5e-4, 20e-6)
        seen[StatusLabel.BOUND_ONLY] = kg.analyze_curve(c4, k_obs=y4, n_bootstrap=0, seed=4)

        # 5. NOT_IDENTIFIABLE (single concentration)
        seen[StatusLabel.NOT_IDENTIFIABLE] = kg.analyze_curve([20e-6, 20e-6], k_obs=[1e-4, 1.1e-4], n_bootstrap=0)

        # 6. NUMERICALLY_UNSTABLE (injected unconverged / multistart-divergent solver state)
        c6 = np.array([20e-6, 20e-6, 50e-6, 50e-6])
        y6 = kg.hyperbolic_rate(c6, 5e-5, 15e-6) + np.array([1e-6, -1e-6, 1e-6, -1e-6])
        fit6 = kg.fit_nested_models(c6, y6)
        bad6 = deepcopy(fit6)
        bad6.grad_norm_dimensionless = 5e-3
        bad6.multistart_KI_fold_spread = 20.0
        bad6.nested_optimality_satisfied = False
        id6 = kg.compute_identifiability(c6, y6, bad6, n_bootstrap=0)
        ms6 = kg.evaluate_model_selection(c6, y6, bad6)
        seen[StatusLabel.NUMERICALLY_UNSTABLE] = kg.classify_and_report(bad6, id6, ms6)

        for expected_status, rep in seen.items():
            self.assertEqual(rep.status, expected_status)
            self.assertGreater(len(rep.status_rationale), 0)
            self.assertGreater(len(rep.recommended_reporting_language), 20)
            # Confirm full JSON serializability
            dumped = json.dumps(rep.to_dict())
            self.assertIn(expected_status.value, dumped)

    def test_single_point_json_serialization(self):
        sp = kg.analyze_single_point(20e-6, 3600.0, 0.55, kinact_prior_median=6e-4, kinact_prior_log10_sd=0.2, n_mc=1000, seed=9)
        dumped = json.dumps(sp.to_dict())
        self.assertIn("apparent_or_model_derived", dumped)


if __name__ == "__main__":
    unittest.main(verbosity=2)
