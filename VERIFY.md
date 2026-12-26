# Independent Verification Guide (`VERIFY.md`)

Any reviewer can reproduce all formal proofs, unit/property tests, code hygiene checks, CPU/GPU benchmarks, and external CFD comparisons locally without Docker or proprietary datasets.

---

## 1. Prerequisites

- **Rust** stable toolchain (`rustc`, `cargo`, `clippy`)
- **Python** `3.11+` (`uv` recommended, or standard `venv` + `pip`)
- **C++20 compiler** (`clang++` or `g++`) for syntax verification of the preCICE / Catalyst2 adapters
- *(Optional)* **CUDA / ROCm / XPU / MPS GPU** with PyTorch (`>= 2.3`) and Triton (`>= 3.0` on CUDA/ROCm)

---

## 2. Full Local Verification Gate (`< 45 s` on CPU)

Run from the repository root:

```bash
# 1. Rust static lint (0 warnings) & release test suite (16 oracles + C-ABI)
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release

# 2. C++20 co-simulation adapter syntax verification
clang++ -std=c++20 -fsyntax-only -I crates/rt-turb-cabi/include \
  cpp/precice_adapter.cpp cpp/catalyst2_adapter.cpp

# 3. Build release PyO3 extension & run Python lint + strict mypy
uv run maturin develop --release
.venv/bin/ruff check .
.venv/bin/mypy python benchmarks tests run.py

# 4. Full pytest suite (code hygiene, O1-O10, SymPy/Z3, 24-case property invariants, external CFD)
.venv/bin/pytest -v
```

### Expected Pass Criteria
- `cargo clippy`: **0 warnings**.
- `cargo test --workspace --release`: **16 passed, 0 failed** (1 C-ABI lifecycle/null-guard test + 15 core/optimization oracles).
- `clang++ -std=c++20 -fsyntax-only`: **exit 0**.
- `ruff check .`: **All checks passed!**.
- `mypy`: **Success: no issues found**.
- `pytest -v`: **21 passed, 1 skipped** when `torch` is not installed (`22 passed` with PyTorch GPU).
  - `tests/test_code_hygiene.py` enforces strict modularity line budgets (`<= 150L` across all `crates/`, `python/`, `cpp/`, `benchmarks/`, `run.py`; average `<= 135.0L`; `tests/ <= 180L`), language budgets (`Rust 50–78%`, `Python 18–45%`, `C++ 2–12%`, `0% TS`), zero stubs (`TODO`/`FIXME`/`unimplemented!`), and zero dead `let _ =` discards in `macro_step.rs`.

---

## 3. Formal Proofs, External CFD & Benchmarks (1-Command CLI)

```bash
# Formal SymPy + Z3 proofs and native Oracles O1-O10
python3 run.py --verify

# Full benchmark suite (Tier 1-5 + external NASA TGV & CBC-1971; ~3.4 s on M3 Pro CPU)
python3 run.py

# Higher-resolution external published CFD benchmarks (32^3 on CPU or 64^3 on GPU)
python3 run.py --external --n 32

# Zero-leakage 8-parameter physical closure calibration + Shuffle Canary + SHA-256 checkpoint
python3 run.py --calibrate

# Same-GPU parity (16^3/32^3) + 64^3/128^3 Triton vs Fourier cuFFT RK4 (CUDA/ROCm/MPS/XPU)
python3 run.py --gpu
```

---

## 4. SHA-256 Checkpoint Integrity Check

Verify that `configs/calibrated_closure.json` has not been tampered with:

```bash
.venv/bin/python -c "
from pathlib import Path
from rt_turb_ns.closure_params import load_calibrated_closure
p, meta = load_calibrated_closure(Path('configs/calibrated_closure.json'))
print('SHA-256 VERIFIED:', meta['sha256'][:16], '| no_gain=', meta['no_gain'], '| canary_degraded=', meta['shuffle_canary']['canary_degraded'])
"
```

---

## 5. Reference Data & Reproducibility Provenance

- **NASA HiOCFD C3.3 / Van Rees et al. (2011) $512^3$ DNS TGV ($Re=1600, t\in[0,20]$):** 41 checkpoints + exact peak (`t=8.97, eps=0.0128575282`) embedded verbatim in `python/rt_turb_ns/benchmarks/ref_tgv_re1600.py`.
- **Comte-Bellot & Corrsin (1971) Wind-Tunnel Spectra (Table 3):** 20 experimental rows (`t*=42, 98, 171`) embedded verbatim in `python/rt_turb_ns/benchmarks/ref_cbc_1971.py`.
- **Tracked Raw JSON Artifacts:** `benchmarks/results/cpu_m3_pro_full_bench.json` (live Apple M3 Pro CPU) and `benchmarks/results/gpu_l4_verified_summary.json` (live Google Colab NVIDIA L4 GPU).
- **1-Click Colab L4 Notebook:** `notebooks/colab_l4_bench.ipynb`.
