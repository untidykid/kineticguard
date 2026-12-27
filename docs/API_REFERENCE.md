# KineticGuard v0.1.1 — API Reference

All public symbols are re-exported from the top-level `kineticguard` namespace.

> **Unit Consistency Rule (No Automatic Conversion):** `conc_unit` and `time_unit` are validated non-empty metadata labels only (e.g., `"M"`, `"uM"`, `"nM"`, `"s"`, `"min"`, `"h"`). `KineticGuard` performs **zero automatic unit conversion**; callers must supply `concentrations`, `k_obs` / `incubation_time`, and `kinact_prior_*` in mutually consistent units. Because the solver and concentration clustering are strictly scale-invariant across 24+ orders of magnitude (`fM` to `M`), consistent unit scaling leaves all ratios, statuses, and diagnostics invariant.

---

## 1. High-Level Pipeline Functions

### `kineticguard.analyze_curve(...) -> KineticGuardReport`
Executes the full four-stage curve audit (Module A scaled multistart solver → Module B structural/practical identifiability → Module C guarded model selection & replicate hierarchy → Module E deterministic 6-status reporting).

```python
analyze_curve(
    concentrations: Sequence[float],
    k_obs: Optional[Sequence[float]] = None,
    occupancies: Optional[Sequence[float]] = None,
    incubation_time: Optional[float | Sequence[float]] = None,
    biorep_ids: Optional[Sequence[Any]] = None,
    conc_unit: str = "M",
    time_unit: str = "s",
    noise_sd: Optional[float] = None,
    noise_cv: Optional[float] = None,
    alpha_f_test: float = 0.05,
    ci_level: float = 0.90,
    n_bootstrap: int = 200,
    seed: int = 20261225,
    metadata: Optional[Dict[str, Any]] = None,
) -> KineticGuardReport
```

- Supply either `k_obs` directly, or `(occupancies, incubation_time)` (handling left/right censoring automatically via `occupancy_to_kobs`).
- Supply `biorep_ids` whenever multiple technical injections belong to the same biological replicate so `KineticGuard` computes technical-vs-biological `ICC`, Kish $n_{\mathrm{eff}}$, and collapses to independent biological cells before evaluating `df`, profile CIs, and $F$-tests.

### `kineticguard.analyze_single_point(...) -> SparseInversionResult`
Convenience wrapper for `invert_single_point(...)`. Inverts a single `(concentration, incubation_time, occupancy)` observation conditioned on an explicit $k_{\mathrm{inact}}$ prior distribution (`kinact_prior_samples` OR `(kinact_prior_median, kinact_prior_log10_sd)`).

- Always tags inferred $K_I$ as `ParameterKind.APPARENT_MODEL_DERIVED` (never `KINETIC_KI`, `THERMODYNAMIC_KD`, or `REVERSIBLE_KI`).
- Always tracks `prob_nonpositive_KI` ($P(K_I \le 0)$) and **never** clamps negative $K_I$ draws to arbitrary positive values.
- Never assigns `StatusLabel.INDIVIDUAL_PARAMETERS_SUPPORTED` from a single concentration.

### `kineticguard.fit_ddrtc_diagonal(...) -> DDRTCReport`
Fits composite covalent efficiency $k_{\mathrm{inact}}/K_I$ from a 1D diagonal Dose-Response Time-Course (`dDRTC`) exposure curve $\mathrm{occ}(c_i, t_i) = 1 - \exp(-e_{\mathrm{comp}}\, c_i t_i)$ using dimensionless log-exposure TRF optimization and fixed-seed pairs bootstrap. Returns a typed `DDRTCReport` dataclass (also supporting dict-compatible indexing and `.to_dict()` / `.to_json()`). Enforces `StatusLabel.COMPOSITE_ONLY` on valid increasing curves (`individual_parameters_supported = False`) and downgrades zero/negative/saturated/decreasing/$R^2 \le 0$/bound-clamped profiles to `NOT_IDENTIFIABLE` or `BOUND_ONLY` (`is_identifiable = False`). Note that sparse pairs-bootstrap CIs measure sampling precision only and do not capture saturation-induced curvature bias when $[I]$ approaches $K_I$.

---

## 2. Core Modular Functions

| Module | Function | Purpose |
| :--- | :--- | :--- |
| `solver` | `hyperbolic_rate(c, kinact, KI)` | Evaluate $k_{\mathrm{obs}}(c) = k_{\mathrm{inact}} c / (K_I + c)$. |
| `solver` | `occupancy_to_kobs(occupancy, incubation_time, eps_upper=1e-12)` | Convert occupancy to $k_{\mathrm{obs}} = -\ln(1-\mathrm{occ})/t$ with explicit left (`occ <= 0`) and right (`occ >= 1 - eps`) censoring masks. |
| `solver` | `analytical_two_point_ols(c, y)` | Exact closed-form global OLS solution for two-concentration designs (interior, `const_limit`, `lin_limit`, `zero_limit`). |
| `solver` | `fit_nested_models(c, y, ...)` | Scale-invariant dimensionless log-TRF multistart solver across `Hyp`, `Const`, `Lin`, and `Zero` with exact analytical Jacobians and nested-optimality check. |
| `solver` | `fit_legacy_unscaled_cookie(c, y, ...)` | Diagnostic comparator reproducing unscaled SI `scipy.optimize.curve_fit(gtol=1e-8)` termination sensitivity (never used as primary estimator). |
| `identifiability` | `compute_identifiability(c, y, solver_result, ...)` | Structural vs. practical identifiability, log-Jacobian rank & $\kappa(J)$, log-parameter correlation, `brentq`-refined 1D profile likelihood intervals, CRLB RSEs, and seeded bootstrap. |
| `model_selection` | `estimate_technical_icc(c, y, biorep_ids)` | Within-concentration nested one-way random-effects ANOVA returning `(icc, n_effective, n_independent)`. |
| `model_selection` | `evaluate_model_selection(c, y, solver_result, ...)` | Guarded `AIC`/`BIC`/`AICc` (`K = 2` vs. `p = 3`), `df = 0` & zero-`RSS` guards, `BIC < AIC` inversion warning ($n \le 6$), and classical nested $F$-test. |
| `reporting` | `classify_and_report(solver, ident, ms, ...)` | Deterministic 6-status classification ladder with rule-by-rule rationale, ranking confidence, warnings, and recommended reporting language. |

---

## 3. Semantic Enums & Data Structures (`kineticguard.semantics`)

- **`ParameterKind`:** `KINACT`, `KINETIC_KI`, `THERMODYNAMIC_KD`, `REVERSIBLE_KI`, `COMPOSITE_EFFICIENCY`, `APPARENT_MODEL_DERIVED`.
- **`StatusLabel`:** `INDIVIDUAL_PARAMETERS_SUPPORTED`, `INDIVIDUAL_PARAMETERS_WEAKLY_IDENTIFIED`, `COMPOSITE_ONLY`, `BOUND_ONLY`, `NOT_IDENTIFIABLE`, `NUMERICALLY_UNSTABLE`.
- **`RankingConfidence`:** `HIGH`, `MODERATE`, `LOW`, `UNRELIABLE`.
- All result objects (`KineticGuardReport`, `SparseInversionResult`, `DDRTCReport`, `SolverResult`, `IdentifiabilityDiagnostics`, `ModelSelectionGuardResult`, `ParameterEstimate`) implement `.to_dict(strict_json=True)` returning **strict RFC-8259 JSON-compliant** native Python dictionaries (`NaN`/`Infinity` sanitized to `None`), and top-level reports implement `.to_json(indent=...)` verified with `json.dumps(..., allow_nan=False)`.
