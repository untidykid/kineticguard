"""
Phase 10 Verification Suite B — Profile-Likelihood Coverage (kinact, K_I, eff),
Zero-Width Rejection, Boundary Stability, and Invalid-Data Handling.

Explicitly tests Critical Objection B-01 and Major Objections B-04, B-06, C-02,
C-04, C-05, C-06, C-09, C-10 on KineticGuard v0.1.1.
"""
from __future__ import annotations

import json
import math
import unittest

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import f as f_dist

import kineticguard as kg
from kineticguard.semantics import DDRTCReport, StatusLabel


class TestP10ProfileCoverageAndEdgeCases(unittest.TestCase):
    """Profile-likelihood calibration (homoscedastic & heteroscedastic) + boundary/invalid guards."""

    def test_profile_coverage_homoscedastic_and_heteroscedastic_separately(self):
        """Verify separate 90% CI coverage for kinact, K_I, and composite eff with 0 zero-width intervals."""
        c = np.repeat(np.array([2.0, 6.0, 15.0, 40.0, 100.0, 250.0]) * 1e-6, 3)
        k_true, K_true = 1.0e-3, 2.0e-5
        eff_true = k_true / K_true
        y_clean = kg.hyperbolic_rate(c, k_true, K_true)

        # 1. Homoscedastic noise at CV=1% and CV=4% -> ~90% nominal coverage for kinact, K_I, and eff
        for cv in (0.01, 0.04):
            rng = np.random.default_rng(10200 + int(cv * 1000))
            cov_k = cov_K = cov_eff = zero_w_k = zero_w_K = 0
            n_trials = 50
            for i in range(n_trials):
                y = y_clean + rng.normal(0.0, cv * k_true, size=c.size)
                fit = kg.fit_nested_models(c, y)
                ident = kg.compute_identifiability(c, y, fit, ci_level=0.90, n_bootstrap=40, seed=3000 + i)
                kci = ident.profile_kinact_ci90
                Kci = ident.profile_KI_ci90
                eci = ident.bootstrap_eff_ci90
                self.assertIsNotNone(kci)
                self.assertIsNotNone(Kci)
                if (kci[1] - kci[0]) / max(fit.kinact, 1e-30) < 1e-6:
                    zero_w_k += 1
                if (Kci[1] - Kci[0]) / max(fit.KI, 1e-30) < 1e-6:
                    zero_w_K += 1
                if kci[0] <= k_true <= kci[1]:
                    cov_k += 1
                if Kci[0] <= K_true <= Kci[1]:
                    cov_K += 1
                if eci and eci[0] <= eff_true <= eci[1]:
                    cov_eff += 1
            self.assertEqual(zero_w_k, 0, f"Zero-width k_inact CI at homoscedastic CV={cv}")
            self.assertEqual(zero_w_K, 0, f"Zero-width K_I CI at homoscedastic CV={cv}")
            self.assertGreaterEqual(cov_k / n_trials, 0.80, f"Homoscedastic k_inact cov={cov_k}/{n_trials}")
            self.assertGreaterEqual(cov_K / n_trials, 0.80, f"Homoscedastic K_I cov={cov_K}/{n_trials}")
            self.assertGreaterEqual(cov_eff / n_trials, 0.78, f"Homoscedastic eff cov={cov_eff}/{n_trials}")

        # 2. Heteroscedastic multiplicative noise (CV=4% of y_clean): 0 zero-width intervals,
        #    confirming known modest OLS under-coverage stays well above v0.1.0 collapse (0%-50%).
        rng_h = np.random.default_rng(10304)
        cov_kh = cov_Kh = zero_wh = 0
        for _ in range(40):
            y = y_clean + rng_h.normal(0.0, 0.04 * y_clean)
            fit = kg.fit_nested_models(c, y)
            ident = kg.compute_identifiability(c, y, fit, ci_level=0.90, n_bootstrap=0)
            kci = ident.profile_kinact_ci90
            Kci = ident.profile_KI_ci90
            if (kci[1] - kci[0]) / max(fit.kinact, 1e-30) < 1e-6:
                zero_wh += 1
            if kci[0] <= k_true <= kci[1]:
                cov_kh += 1
            if Kci[0] <= K_true <= Kci[1]:
                cov_Kh += 1
        self.assertEqual(zero_wh, 0)
        self.assertGreaterEqual(cov_kh / 40, 0.65)
        self.assertGreaterEqual(cov_Kh / 40, 0.75)

    def test_profile_kinact_endpoints_match_exact_unconstrained_f_profile(self):
        """Cross-platform CI regression: uniform coarse K_I grid + non-degenerate bracket matches exact F-profile (<1e-8)."""
        c = np.repeat(np.array([2.0, 6.0, 15.0, 40.0, 100.0, 250.0]) * 1e-6, 3)
        k_true, K_true = 1.0e-3, 2.0e-5
        y_clean = kg.hyperbolic_rate(c, k_true, K_true)
        rng = np.random.default_rng(10210)
        f_crit = float(f_dist.ppf(0.90, 1, c.size - 2))
        max_rel_err = 0.0
        for _ in range(15):
            y = y_clean + rng.normal(0.0, 0.01 * k_true, size=c.size)
            fit = kg.fit_nested_models(c, y)
            ident = kg.compute_identifiability(c, y, fit, ci_level=0.90, n_bootstrap=0)
            kci = ident.profile_kinact_ci90
            self.assertIsNotNone(kci)
            rss_thr = min(fit.rss_hyp, fit.rss_const, fit.rss_lin) * (1.0 + f_crit / float(c.size - 2))

            def _exact_rss(kv: float) -> float:
                res = minimize_scalar(
                    lambda lK: float(np.sum((kv * c / (math.exp(lK) + c) - y) ** 2)),
                    bounds=(math.log(1e-10), math.log(1e-1)),
                    method="bounded",
                    options={"xatol": 1e-13},
                )
                return float(res.fun)

            lo_ex = math.exp(brentq(lambda lk: _exact_rss(math.exp(lk)) - rss_thr, math.log(fit.kinact * 0.5), math.log(fit.kinact), xtol=1e-12))
            hi_ex = math.exp(brentq(lambda lk: _exact_rss(math.exp(lk)) - rss_thr, math.log(fit.kinact), math.log(fit.kinact * 2.0), xtol=1e-12))
            max_rel_err = max(max_rel_err, abs(kci[0] - lo_ex) / lo_ex, abs(kci[1] - hi_ex) / hi_ex)
        self.assertLess(max_rel_err, 1e-8, f"Profile k_inact endpoint drift={max_rel_err:.3e}")

    def test_mgmt_single_biorep_strictly_bound_only(self):
        """A-01 / B-02 regression: single-BioRep n=4 technical injections collapse to df_indep=0 -> BOUND_ONLY."""
        # Exact MGMT Cys145 CL113 4-injection k_obs (BR2 T1/T2 only; CR50 = 1.894 / 1.905)
        c = np.array([20e-6, 20e-6, 50e-6, 50e-6])
        occ = np.array([1.0 - 1.0 / 1.499, 1.0 - 1.0 / 1.503, 1.0 - 1.0 / 1.894, 1.0 - 1.0 / 1.905])
        rep = kg.analyze_curve(
            c,
            occupancies=occ,
            incubation_time=3600.0,
            biorep_ids=["BR2", "BR2", "BR2", "BR2"],
            n_bootstrap=0,
        )
        self.assertEqual(rep.identifiability.n_total_obs, 4)
        self.assertEqual(rep.identifiability.n_independent_obs, 2)
        self.assertEqual(rep.identifiability.residual_df_independent, 0)
        self.assertEqual(rep.status, StatusLabel.BOUND_ONLY)
        self.assertFalse(rep.estimates["kinetic_KI"].is_identifiable)
        json.dumps(rep.to_dict(strict_json=True), allow_nan=False)

    def test_boundary_invalid_and_ddrtc_guards(self):
        """Confirm comprehensive boundary stability and defensive error handling."""
        c = np.array([1e-6, 5e-6, 20e-6, 100e-6])
        self.assertEqual(kg.analyze_curve(c, k_obs=[5e-4] * 4, n_bootstrap=0).status, StatusLabel.BOUND_ONLY)
        self.assertEqual(kg.analyze_curve(c, k_obs=10.0 * c, n_bootstrap=0).status, StatusLabel.COMPOSITE_ONLY)
        self.assertEqual(kg.analyze_curve(c, k_obs=[0.0] * 4, n_bootstrap=0).status, StatusLabel.NOT_IDENTIFIABLE)

        # dDRTC invalid/garbage checks
        t = [60.0, 300.0, 1800.0, 3600.0]
        dd_neg = kg.fit_ddrtc_diagonal(c, t, [-0.1, -0.2, -0.05, -0.3], n_bootstrap=0)
        self.assertIsInstance(dd_neg, DDRTCReport)
        self.assertEqual(dd_neg.status, StatusLabel.NOT_IDENTIFIABLE)
        self.assertFalse(dd_neg.composite_efficiency.is_identifiable)
        with self.assertRaises(ValueError):
            kg.fit_ddrtc_diagonal(c, t, [0.1, float("inf"), 0.5, 0.8], n_bootstrap=0)
        with self.assertRaises(ValueError):
            kg.analyze_curve(c, k_obs=[1e-4, 2e-4, 3e-4, 4e-4], time_unit="", n_bootstrap=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
