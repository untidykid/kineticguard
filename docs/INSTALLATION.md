# Installation Guide — KineticGuard v0.1.1

`KineticGuard` is a pure-Python, CPU-only scientific package with minimal dependencies (`numpy>=1.24`, `scipy>=1.11`). No GPU, deep-learning runtime, or proprietary software is required.

---

## 1. Standard Clean Virtual Environment Installation

### Linux / macOS
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install .
```

### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install .
```

### Using `uv`
```bash
uv venv --python 3.11 .venv
uv pip install --python .venv .
```

---

## 2. Editable Development Install & Optional Extras

- Editable install: `pip install -e .`
- Empirical tabular data workflows (adds `pandas>=2.0`): `pip install ".[empirical]"`
- Offline / air-gapped install (when `setuptools`, `numpy`, and `scipy` are already present in the environment):
  ```bash
  pip install --no-build-isolation --no-deps .
  ```

---

## 3. Post-Installation Verification

```bash
python -c "import kineticguard as kg; print(kg.__version__)"
python -m unittest discover -s tests -v
python examples/01_multipoint_and_sparse_demo.py
python examples/02_legacy_si_solver_vs_kineticguard.py
python examples/03_ddrtc_and_replicate_hierarchy.py
```

All `46` automated unit/regression tests and all `3` worked examples run offline on CPU in roughly `45–95` seconds depending on OS and Python version (core 27 tests ~14 s; full `v0.1.1` 46-test suite ~45–95 s).

---

## 4. Platform Compatibility Notes

- **Cross-Platform GitHub Actions CI (`9/9` Passed):** Verified on `ubuntu-latest`, `macos-latest`, and `windows-latest` across Python `3.10`, `3.11`, and `3.12` (`.github/workflows/ci.yml`; run `https://github.com/untidykid/kineticguard/actions/runs/52153626625` on commit `ff8f5a1d265e4e7d38bbaca660cbc6bb3a80b45d`, installing strictly `numpy` and `scipy`; `46/46` tests, `3/3` examples, and synthetic benchmark CLI smoke test passing on every job).
- **Local Clean-Environment Distribution Checks:** Verified from rebuilt PEP-517 wheel and sdist artifacts on Windows 11 x86_64 (`CPython 3.11.15` with `numpy 2.4.6` / `scipy 1.17.1`, and `CPython 3.13.5` with `numpy 2.5.5` / `scipy 1.18.1`).
- Designed for Python `>=3.10` on Linux, macOS, and Windows (pure Python + standard NumPy/SciPy APIs, zero OS-specific C extensions).
- All stochastic routines (`compute_identifiability`, `invert_single_point`, `fit_ddrtc_diagonal`) accept explicit integer `seed` arguments for deterministic cross-platform reproducibility.
