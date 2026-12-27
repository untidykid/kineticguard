# KineticGuard Benchmarks

## 1. Offline 12-Scenario Synthetic Ground-Truth Benchmark (Included)

Runs completely offline using ONLY `numpy`, `scipy`, and `kineticguard` (fixed seed `20261225`, CPU-only, ~4 minutes):

```bash
python benchmarks/run_synthetic_benchmark.py --outdir ./benchmark_out
```

Generates:
- `01_synthetic_benchmark_summary.csv`
- `01_synthetic_benchmark_details.json`

covering all 12 controlled scenarios: strongly saturated (`S01`), weakly saturated (`S02`), linear low-concentration (`S03`), high-noise (`S04`), biological replicate variation (`S05`), technical replicate pseudo-replication (`S06`), two-point exact interpolation (`S07`), two-point noisy observations (`S08`), poorly scaled SI-unit fitting (`S09`), multimodal/multistart optimization stress (`S10`), correct vs. misspecified single-point $k_{\mathrm{inact}}$ priors (`S11`), and target-dependent $k_{\mathrm{inact}}$ heterogeneity (`S12`).

---

## 2. Empirical Upstream Benchmarks (External Data Not Redistributed)

Per third-party licensing policies ([../LICENSE](../LICENSE) and [../data/manifest.csv](../data/manifest.csv)), third-party experimental datasets are **not** redistributed inside this repository:

- **`COOKIE-Pro` (`10.1038/s41467-025-63491-2`, Zenodo `10.5281/zenodo.16778314`, GitHub `Hanfeng-Lin/COOKIE_scripts` commit `4b8bfe35`):** Obtain the 8 `PeptideGroups.txt` inputs and `Two-point_COOKIE.ipynb` directly from the official Zenodo/GitHub deposit, install `pip install ".[empirical]"`, and evaluate fitted `(c, k_obs)` series through `kineticguard.analyze_curve(...)` and `kineticguard.fit_nested_models(...)`.
- **`dDRTC` (`10.1038/s41467-025-66924-0`, `PMC12714714`, CC BY-NC-ND 4.0):** Obtain `41467_2025_66924_MOESM4_ESM.xlsx` directly from *Nature Communications* / PMC under its CC BY-NC-ND 4.0 terms and pass diagonal `(c, t, occupancy)` vectors to `kineticguard.fit_ddrtc_diagonal(...)` and full checkerboard rows to `kineticguard.analyze_curve(...)`.
