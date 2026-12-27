# KineticGuard

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

**KineticGuard (`v0.1.1`)** is a lightweight, CPU-only Python toolkit for assessing numerical stability, structural versus practical identifiability, finite-sample model selection, biological-vs-technical replicate hierarchy, and uncertainty-aware sparse inversion in irreversible covalent-inhibitor kinetics.

> **Central Scientific Question:** *Under what experimental conditions can sparse covalent occupancy measurements support reliable estimates of individual kinetic parameters ($k_{\mathrm{inact}}$ and kinetic $K_I$), and when should only composite efficiency ($k_{\mathrm{inact}}/K_I$), bounds, or uncertainty intervals be reported?*

---

## Why KineticGuard?

Sparse covalent kinetic profiling (e.g., two-concentration chemoproteomic profiling, single-point occupancy screens, and diagonal dose-response time-course assays) faces four recurring statistical and numerical hazards:

1. **Numerical termination sensitivity under unscaled SI units:** Standard nonlinear least-squares solvers evaluated in raw SI units ($[I] \sim 10^{-5}\ \mathrm{M}$, $k_{\mathrm{obs}} \sim 10^{-5}\ \mathrm{s}^{-1}$) with default `gtol = 1e-8` can terminate prematurely on small unscaled gradients before reaching the global optimum, creating initialization-dependent parameter clustering and nested-model violations ($\mathrm{RSS}_{\mathrm{Hyp}} > \min(\mathrm{RSS}_{\mathrm{Const}}, \mathrm{RSS}_{\mathrm{Lin}})$). `KineticGuard` enforces dimensionless log-parameterization, exact analytical Jacobians, deterministic multistart verification, and closed-form two-point OLS checks.
2. **Conflation of structural and practical identifiability:** Two distinct concentrations algebraically define a two-parameter hyperbola in the noiseless interior (`df = 0`), but practical identifiability under measurement noise depends sharply on saturation coverage, curvature, and biological replication.
3. **Invalid finite-sample information criteria & pseudo-replication:** Computing `AIC`/`BIC` on zero-df (`n = 2`) exact fits relies on arbitrary numerical floors (`eps = 1e-18`); `BIC` penalizes extra parameters *less* strictly than `AIC` for $n \le 6$; full-likelihood `AICc` ($p = 3$ including $\sigma^2$) is mathematically undefined for $n \le 4$; and pooling technical injections inflates nominal `df`.
4. **Mechanistic parameter conflation & invalid single-point clamping:** Kinetic $K_I = (k_{\mathrm{off}} + k_{\mathrm{inact}})/k_{\mathrm{on}}$ is not generally interchangeable with thermodynamic $K_D$ or reversible $K_i$, and single-point occupancy inversion using an external $k_{\mathrm{inact}}$ prior can yield nonpositive $K_I$ values that must be reported as incompatibility probabilities (`P(K_I <= 0)`) rather than clamped to positive floors.

---

## Minimal Installation

`KineticGuard` depends **only** on `numpy` and `scipy` (no GPU, no deep learning, no heavy runtime stack):

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install .
```

Optional extra for empirical tabular workflows: `pip install ".[empirical]"` (`pandas>=2.0`). See [docs/INSTALLATION.md](docs/INSTALLATION.md) for offline and editable installation details.

---

## Quick Start

```python
import numpy as np
import kineticguard as kg

# 1. Multi-point or sparse curve audit (scale-invariant across fM/pM/nM/uM/M and s^-1/min^-1)
c = np.repeat(np.array([2.0, 6.0, 15.0, 40.0, 100.0, 250.0]) * 1e-6, 2)
y = kg.hyperbolic_rate(c, 8.0e-4, 2.0e-5) + np.random.default_rng(42).normal(0, 1.5e-5, c.size)
report = kg.analyze_curve(c, k_obs=y, conc_unit="M", time_unit="s", seed=20261225)
print(report.status.value)
print(report.recommended_reporting_language)

# 2. Single-point occupancy inversion with explicit k_inact prior uncertainty
sp = kg.analyze_single_point(
    concentration=20e-6,
    incubation_time=3600.0,
    occupancy=0.60,
    kinact_prior_median=6.3e-4,
    kinact_prior_log10_sd=0.20,
    occupancy_sd=0.04,
    seed=20261225,
)
print(sp.status.value, "P(K_I <= 0):", f"{sp.prob_nonpositive_KI:.3f}")

# 3. Diagonal dDRTC composite efficiency fit (strictly COMPOSITE_ONLY)
t_s = np.array([15, 60, 120, 360, 900, 1800, 3600, 10800], dtype=float)
c_M = np.array([1.65, 1.65, 3.8, 5.8, 10.9, 25.0, 57.0, 85.0]) * 1e-6
occ = 1.0 - np.exp(-250.0 * c_M * t_s)
dd = kg.fit_ddrtc_diagonal(c_M, t_s, occ, conc_unit="M", time_unit="s", seed=20261225)
print(dd["status"], dd["composite_efficiency"]["value"])
```

---

## Six Canonical Reporting Classifications

Every analysis returns an explicit `StatusLabel` accompanied by a rule-by-rule `status_rationale`, `RankingConfidence`, warnings, and ready-to-quote reporting text:

- `INDIVIDUAL_PARAMETERS_SUPPORTED` — Numerically stable interior fit with nested $F$-test curvature support ($p < 0.05$), two-sided bounded profile likelihood CIs for both $K_I$ and $k_{\mathrm{inact}}$, bounded Jacobian conditioning ($\kappa \le 30$), and acceptable precision.
- `INDIVIDUAL_PARAMETERS_WEAKLY_IDENTIFIED` — Stable interior fit with elevated collinearity, wide uncertainty, weak saturation, or prior-conditioned single-point inversion; rank primarily on composite $k_{\mathrm{inact}}/K_I$.
- `COMPOSITE_ONLY` — Unsaturated linear regime (or 1D diagonal `dDRTC` curve); report only composite $k_{\mathrm{inact}}/K_I$ and a lower bound on kinetic $K_I$.
- `BOUND_ONLY` — Plateau-saturated regime ($K_I \to 0^+$), zero-df saturated interpolation (`n = 2`), one-sided profile likelihood, or prior-incompatible single-point inversion; report asymptotic $k_{\mathrm{inact}}$ or conservative bounds only.
- `NOT_IDENTIFIABLE` — Structurally unidentifiable design (`< 2` distinct concentrations), zero-signal data, left/right censoring, or doubly unbounded profile likelihood.
- `NUMERICALLY_UNSTABLE` — Non-convergence, violated nested-model optimality, non-stationary dimensionless gradient, or initialization-dependent multistart divergence.

---

## Verification, Examples, and Benchmarks

```bash
# Run all deterministic automated unit & regression tests (~30-45 s on CPU)
python -m unittest discover -s tests -v

# Run standalone examples
python examples/01_multipoint_and_sparse_demo.py
python examples/02_legacy_si_solver_vs_kineticguard.py
python examples/03_ddrtc_and_replicate_hierarchy.py

# Run the 12-scenario synthetic ground-truth benchmark (CPU-only, fixed seed, ~5-7 min)
python benchmarks/run_synthetic_benchmark.py --outdir ./benchmark_out
```

---

## Repository Layout

- `kineticguard/` — Core package (`semantics`, `solver`, `identifiability`, `model_selection`, `sparse_inversion`, `reporting`, `pipeline`).
- `tests/` — Automated `unittest` suite covering all 10 verification domains, multi-scale invariance, and all 6 reporting statuses.
- `examples/` — Three offline runnable scripts.
- `benchmarks/` — Reproducible 12-scenario synthetic benchmark and empirical reproduction instructions.
- `docs/` — [API Reference](docs/API_REFERENCE.md), [Installation Guide](docs/INSTALLATION.md), and [Scientific Scope & Limitations](docs/SCIENTIFIC_SCOPE_AND_LIMITATIONS.md).
- `data/manifest.csv` — Upstream provenance, checksums, and third-party license registry (no third-party datasets redistributed).

---

## Licensing & Citation

Original code is released under the **MIT License** ([LICENSE](LICENSE)). Third-party benchmark datasets (`COOKIE-Pro`, `dDRTC`, `ChEMBL 36`) are **not redistributed** in this repository; see [LICENSE](LICENSE) and [data/manifest.csv](data/manifest.csv). Citation metadata is provided in [CITATION.cff](CITATION.cff).
