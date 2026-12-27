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

All automated unit/regression tests and all 3 examples run offline on CPU in under ~60 seconds total (core 27 tests ~14 s; full v0.1.1 regression suite ~35–50 s).

---

## 4. Platform Compatibility Notes

- Verified locally on Python `3.11.15` (Windows 11 x86_64, CPU-only) with `numpy 2.4.6` and `scipy 1.17.1`.
- Designed for Python `>=3.10` on Windows, Linux, and macOS (pure Python + standard NumPy/SciPy APIs, zero OS-specific extensions). A GitHub Actions CI matrix (`.github/workflows/ci.yml`) is configured for Ubuntu, macOS, and Windows across Python `3.10`, `3.11`, and `3.12` (pending execution on external CI runners).
- All stochastic routines (`compute_identifiability`, `invert_single_point`, `fit_ddrtc_diagonal`) accept explicit integer `seed` arguments for deterministic cross-platform reproducibility.
