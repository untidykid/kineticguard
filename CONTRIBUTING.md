# Contributing to KineticGuard

Thank you for your interest in contributing to **KineticGuard**!

## Core Scientific & Engineering Principles
1. **Strict Semantic Separation:** Never conflate `kinetic_KI`, `thermodynamic_KD`, `reversible_Ki`, `composite_kinact_over_KI`, and `apparent_or_model_derived`.
2. **Zero Heavy Dependencies:** Core runtime dependencies must remain strictly `numpy` and `scipy` (pure Python >= 3.10, CPU-only).
3. **Scale Invariance & Strict JSON:** All solvers and clustering routines must use scale-invariant relative tolerances (tested from `1 M` to `1 fM`), and all report `.to_dict(strict_json=True)` / `.to_json()` outputs must pass RFC-8259 JSON parsing (`allow_nan=False`).
4. **No Third-Party Data Bundling:** Never commit third-party copyrighted datasets (`COOKIE-Pro`, `dDRTC`, `ChEMBL`) into the repository; cite official DOIs/URLs in `data/manifest.csv`.

## Local Development Workflow
```bash
git clone <REPOSITORY_URL_PLACEHOLDER>
cd kineticguard
python -m venv .venv
# Activate .venv, then:
python -m pip install -e .
python -B -m unittest discover -s tests -v
python -B examples/01_multipoint_and_sparse_demo.py
python -B examples/02_legacy_si_solver_vs_kineticguard.py
python -B examples/03_ddrtc_and_replicate_hierarchy.py
```

## Pull Request Checklist
- [ ] All existing and newly added unit/regression tests pass (`python -B -m unittest discover -s tests -v`).
- [ ] Deterministic seeds are used in stochastic tests (`bootstrap` / Monte Carlo).
- [ ] No private local paths, credentials, or third-party data files are introduced.
- [ ] `CHANGELOG.md` and `docs/API_REFERENCE.md` are updated when public APIs change.
