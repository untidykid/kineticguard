# Scientific Scope, Evidence Boundaries, and Limitations

## 1. Mechanistic Parameter Semantics
`KineticGuard` enforces strict separation between biochemical kinetic parameters:

- **`kinact` ($k_{\mathrm{inact}}$):** Composite target–compound–assay maximum rate of covalent bond formation (`time^-1`).
- **`kinetic_KI` ($K_I = (k_{\mathrm{off}} + k_{\mathrm{inact}})/k_{\mathrm{on}}$):** Steady-state concentration for half-maximal inactivation rate (`conc`). Equals thermodynamic $K_D$ *only* when $k_{\mathrm{inact}} \ll k_{\mathrm{off}}$.
- **`thermodynamic_KD` ($K_D$) & `reversible_Ki` ($K_i$):** Noncovalent equilibrium binding / reversible competitive constants; **never** inferred directly from irreversible progress curves without independent evidence of rapid equilibrium.
- **`composite_kinact_over_KI` ($k_{\mathrm{inact}}/K_I$):** Second-order covalent inactivation efficiency (`conc^-1 time^-1`), reliably identified in unsaturated linear regimes ($[I] \ll K_I$).
- **`apparent_or_model_derived`:** Conditional parameter estimates inferred from sparse single-point observations using an external $k_{\mathrm{inact}}$ prior.

---

## 2. Five Strictly Separated Evidence Types
All empirical and methodological claims associated with `KineticGuard v0.1.0` distinguish five evidence categories:

- **A. Synthetic ground-truth validation:** Controlled 12-scenario simulations (`benchmarks/run_synthetic_benchmark.py`, `seed = 20261225`) with known $(k_{\mathrm{inact}}, K_I)$ ground truth.
- **B. Retrospective `COOKIE-Pro` reanalysis:** Reanalysis of the pinned public 16-fragment native HeLa lysate two-point dataset (`10.1038/s41467-025-63491-2`, `commit 4b8bfe35`, Zenodo `10.5281/zenodo.16778314`, `272,005` pairs, `5,664` published `Hyp`).
- **C. Published `dDRTC` comparison:** Verified empirical summary statistics extracted directly from the open-access full text of Jeon et al. (2025) (`10.1038/s41467-025-66924-0`, `PMC12714714`).
- **D. In-silico reproduction of published `dDRTC` schedules:** Simulations of `fit_ddrtc_diagonal` versus full `8×8` DRTC across exact published `Table 1` `Series 1` and `Series 2` dose-time schedules.
- **E. Independent experimental validation:** Prospective wet-lab kinetic experiments specifically generated to test `KineticGuard` predictions (**NONE** claimed in `v0.1.0`).

Categories A–D are never presented as E.

---

## 3. Explicit Limitations and Prohibited Overclaims
1. **Numerical termination sensitivity, not universal software invalidity:** Reanalysis of `COOKIE-Pro` documents numerical termination sensitivity under raw SI-unit scaling and default `gtol = 1e-8` stopping conditions in `scipy.optimize.curve_fit`. It does **not** claim that all published `COOKIE-Pro` measurements are incorrect or that the underlying MS/TMT dataset is experimentally invalid.
2. **Conditional two-point validity:** Two-point curves are **not** universally invalid. High-occupancy (`CR50 >= 2`), replicated, properly scaled profiles show reproducible $K_I$ and $k_{\mathrm{inact}}$ estimates, whereas low-occupancy (`CR50 < 2`) and zero-df (`n = 2`) profiles do not.
3. **No proteome-wide generalization from 16 fragments:** Empirical chemoproteomic validation derives from 16 scout fragments in native HeLa lysate (`20/50 µM`, `1 h`) and must not be extrapolated to proteome-wide or cross-warhead generalization.
4. **External `dDRTC` compound-level Source Data access limitation:** Because `41467_2025_66924_MOESM4_ESM.xlsx` (CC BY-NC-ND 4.0) was unavailable through sanctioned non-CAPTCHA endpoints during release auditing, independent compound-level re-fitting of all 12 `dDRTC` curves remains an open external-validation step once the file is obtained directly from the publisher.
