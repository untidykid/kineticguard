# KineticGuard v0.1.1 Release Notes

**Proposed Git Tag:** `v0.1.1`  
**Release Date (Draft):** `2026-12-27`  
**License:** MIT License (original source code; zero third-party datasets bundled)

## Highlights
`KineticGuard v0.1.1` is a pure-Python (`>= 3.10`), CPU-only toolkit (`numpy >= 1.24`, `scipy >= 1.11` only) for assessing practical identifiability, numerical stability, finite-sample model selection, replicate hierarchy, and uncertainty-aware sparse inversion in irreversible covalent-inhibitor kinetics.

## Key Fixes & Improvements Since v0.1.0
- **Continuous `k_inact` Profile Likelihood (`B-01`):** Replaced coarse fixed-grid inner profiling with continuous `minimize_scalar(xatol=1e-10)` anchored at the MLE plus `brentq(xtol=1e-10)` root refinement, eliminating zero-width `k_inact` profile-CI collapse (`0/950` zero-width across dedicated coverage stress tests and `0` across all 12 synthetic scenarios).
- **15-Decade SI Scale Invariance (`B-03` / `C-01`):** Replaced absolute `1e-9` molar floors and `round(ci, 15)` with scale-invariant relative clustering (`max_rel_drift = 2.44e-9` across `M`, `uM`, `nM`, `pM`, and `fM`).
- **Small-`df` Bootstrap Calibration (`B-04`):** Added $\chi^2_{\mathrm{df}}$-scaled empirical variance propagation for parametric bootstrap and separated 2-sided profile, 1-sided-inclusive profile, `k_inact` profile, and bootstrap-fallback metrics in the synthetic benchmark.
- **Unified Biological-Replicate Likelihood & Satterthwaite $m_0$ (`B-06` / `C-03`):** Enforced strict `biorep_ids` validation, unified BioRep-collapsed fitting across Modules A–E, and implemented exact Snedecor–Cochran / Satterthwaite effective cluster size $m_0$ in `estimate_technical_icc`.
- **Boundary-Closure, Noiseless, & `dDRTC` QC Guards (`C-02`, `C-04`, `C-05`, `C-06`, `C-09`):** Fixed false `NUMERICALLY_UNSTABLE` on exact/low-noise constant and linear curves, handled exact noiseless multi-point curves cleanly with explicit zero-variance warnings, introduced typed dict-compatible `DDRTCReport` with invalid-curve rejection, capped zero-variance fixed single-point priors at `BOUND_ONLY`, fixed `occ <= 0` `prob_nonpositive_KI = 0.0`, and tallied actual `S11`/`S12` statuses in the benchmark.
- **Strict RFC-8259 JSON & Packaging Hygiene (`C-07`, `C-08`, `C-10`–`C-13`):** Sanitized non-finite floats to `None` in `.to_dict(strict_json=True)` and `.to_json()`, supported both `--outdir` and `--out-dir` in the benchmark CLI, fixed `reporting.py` saturated `c_min` lower bound, corrected `CITATION.cff`, and added a `3-OS x 3-Python` GitHub Actions workflow (`.github/workflows/ci.yml`).

## Verification Summary
- Verified PEP-517 wheel (`.whl`) and source distribution (`.tar.gz`) installation, isolated import, metadata, `45/45` unit/regression tests, and `3/3` examples in clean disposable virtual environments.
- Cross-platform GitHub Actions CI workflow is configured in `.github/workflows/ci.yml` (`ubuntu-latest`, `macos-latest`, `windows-latest` across Python `3.10`, `3.11`, and `3.12`).
