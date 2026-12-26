# RT-TURB-NS

[![CI](https://github.com/grizlizora/rt-turb-ns/actions/workflows/ci.yml/badge.svg)](https://github.com/grizlizora/rt-turb-ns/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/grizlizora/rt-turb-ns?logo=github&logoColor=white)](https://github.com/grizlizora/rt-turb-ns/releases)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/grizlizora/rt-turb-ns/blob/main/notebooks/colab_l4_bench.ipynb)
[![L4 128^3 Mixed](https://img.shields.io/badge/L4_128%5E3_Mixed-76.5_FPS_(4.90x_vs_cuFFT)-2ea44f?logo=nvidia&logoColor=white)](docs/BENCHMARKS.md)
[![Rust](https://img.shields.io/badge/Rust-core-orange?logo=rust&logoColor=white)](crates/rt-turb-core)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](python/rt_turb_ns)
[![C++20](https://img.shields.io/badge/C%2B%2B20-preCICE_%7C_Catalyst2-00599C?logo=cplusplus&logoColor=white)](cpp)
[![Triton](https://img.shields.io/badge/Triton-CUDA-76B900?logo=nvidia&logoColor=white)](python/rt_turb_ns/triton_dec_kernels.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**RT-TURB-NS** is a real-time, structure-preserving 3D incompressible Navier–Stokes turbulence solver built in Rust, Python, Triton/PyTorch, and C++20. It combines Symanzik $O(h^4)$ Discrete Exterior Calculus (DEC) staggered operators, skew-symmetric Lamb–Cayley advection, FSAL Strang splitting, and delta-form mixed-precision Helmholtz projection to reach `76.5 FPS` at `128^3` (`4.30e-19` divergence) on a single NVIDIA L4 GPU and `129 FPS` at `32^3` (`105.5 B/DOF`) on an Apple M3 Pro CPU. It is built for CFD engineers, HPC developers, and physics-ML researchers who need reproducible, zero-Docker, conservation-verified 3D flow simulation with Python, Rust, C-ABI, DLPack, preCICE, and Catalyst2 interfaces.

![RT-TURB-NS Real-Data Hero Visual](docs/assets/rt-turb-ns-tgv.gif)

---

## Documentation Index

| Document | Purpose |
|---|---|
| [VERIFY.md](VERIFY.md) | 1-command local verification gate (`clippy`, `cargo test`, C++20, `ruff`, `mypy`, `pytest`, SHA-256) |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | Full Apple M3 Pro CPU, NVIDIA L4 vs same-GPU `cuFFT`, NASA HiOCFD TGV, CBC-1971 & SymPy/Z3 tables |
| [docs/INTEGRATION.md](docs/INTEGRATION.md) | Python API/CLI, DLPack zero-copy bridge, Rust crate, C-ABI, C++20 preCICE & Catalyst2, VTK/Zarr |
| [docs/FAQ.md](docs/FAQ.md) | Technical Q&A on accuracy, `mixed` precision, calibration `no_gain`, multi-vendor GPUs & limits |
| [llms.txt](llms.txt) | Concise machine-readable summary for AI assistants and search crawlers |
| [notebooks/colab_l4_bench.ipynb](notebooks/colab_l4_bench.ipynb) | 1-cell Google Colab NVIDIA L4 reproducibility notebook |
| [CITATION.cff](CITATION.cff) / [codemeta.json](codemeta.json) / [.zenodo.json](.zenodo.json) | Citation, Schema.org metadata & Zenodo archiving |

---

## Architecture

```text
  Initial Field / STL Obstacle / DLPack / Zarr v3
                        │
  [1] DEC O(h^4) Staggered Grid + Pullback Hodge (star1, star2)
  [2] FSAL Strang Viscous CN + Branchless Chaos Band Filter
  [3] Skew-Symmetric Beltrami-Lamb Midpoint Cayley + ASPC + AA(3)
  [4] Spectral R2C / Geometric Semi-Coarsening AMG Projection (div_inf <= 1e-16)
  [5] Sparse-LTS i128 Reflux + Brinkman IB Obstacles + 8-Param Physical Closure
                        │
  Rust CPU (PyO3)  |  Triton/PyTorch GPU (FP64/Mixed/FP32)  |  C-ABI & C++20 (preCICE/Catalyst2)
```

---

## Quick Start (Zero Docker)

```bash
python3 run.py              # Auto-build Rust release core + full benchmark suite (~3.4 s on M3 Pro)
python3 run.py --quick      # Fast smoke (Tier 1 + Tier 5 8^3..32^3)
python3 run.py --gpu        # Same-GPU parity (16^3/32^3) + 64^3/128^3 Triton vs Fourier cuFFT RK4
python3 run.py --external   # Published NASA HiOCFD TGV Re=1600 & CBC-1971 wind-tunnel benchmarks
python3 run.py --calibrate  # Zero-leakage 8-param closure calibration + Shuffle Canary + SHA-256
python3 run.py --verify     # Oracles O1-O10 + SymPy & Z3 formal proofs
```

---

## Verified Highlights

Full tables and raw JSON artifacts live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md) (`benchmarks/results/cpu_m3_pro_full_bench.json`, `benchmarks/results/gpu_l4_verified_summary.json`).

| Benchmark / Hardware | RT-TURB-NS Verified Result | Baseline / Reference | Notes |
|---|---|---|---|
| **NVIDIA L4 `64^3` FP32** | **`1,440.8 FPS`** (`0.69 ms`), `47.4 MB`, `div=4.54e-08` | Same-GPU `cuFFT` RK4: `283.5 FPS` (`3.53 ms`) | **5.08x faster**, 192x tighter `div` |
| **NVIDIA L4 `64^3` Mixed** | **`942.9 FPS`** (`1.06 ms`), `55.5 MB`, **`div=1.55e-18`** | Same-GPU `cuFFT` FP64: `264.6 FPS` (`3.78 ms`) | **3.56x faster**, 12,800x tighter `div` |
| **NVIDIA L4 `128^3` Mixed** | **`76.5 FPS`** (`13.08 ms`), `467.1 MB`, **`div=4.30e-19`** | `cuFFT` FP64 `15.6 FPS` / FP32 `64.4 FPS` | **4.90x vs FP64**, **1.19x vs FP32** |
| **NVIDIA L4 `128^3` FP32** | **`103.2 FPS`** (`9.69 ms`), `402.1 MB`, `div=1.16e-08` | Same-GPU `cuFFT` RK4: `64.4 FPS` (`15.54 ms`) | **1.60x faster**, 1,620x tighter `div` |
| **Apple M3 Pro CPU `32^3`** | **`129.0 FPS`** (`7.75 ms`), STL `124.5 FPS`, **`105.5 B/DOF`** | CPU NumPy FFT STL: `14.48 ms`, `221.5 B/DOF` | **2.10x less RAM**, `div=6.98e-17` |
| **CBC-1971 Wind Tunnel (`32^3`)** | **`log10(t*=171) = 0.1543`** (uncalibrated zero-shot) | Smagorinsky LES ($C_s=0.16$): `0.1896` | **19% lower blind error** (`zero_posthoc_offset`) |
| **NASA HiOCFD TGV (`32^3`, $t\in[0,20]$)** | **`Ek_L2 = 0.1673`** (`eps_L2 = 0.5756`) | $512^3$ spectral DNS ref; Smag `0.1483` | Converges from `0.2537` at `16^3` |
| **Formal & Property Proofs** | SymPy (`d1*d0=0`, `d2*d1=0`, Hodge $\kappa$) + Z3 (`UNSAT`) | 16 Rust oracles + 24 randomized property cases | 0 `NaN`/`Inf`, $E(t+\Delta t)\le E(t)$ |

---

## Verification Status Matrix

| Target / Subsystem | Status | Evidence |
|---|---|---|
| Apple M3 Pro CPU (`Darwin / arm64`) | **Live Hardware Verified** | [benchmarks/results/cpu_m3_pro_full_bench.json](benchmarks/results/cpu_m3_pro_full_bench.json), `pytest` 21/21 |
| Google Colab NVIDIA L4 (`Linux / x86_64 / CUDA`) | **Live Hardware Verified** | [benchmarks/results/gpu_l4_verified_summary.json](benchmarks/results/gpu_l4_verified_summary.json) |
| External CFD (`NASA HiOCFD TGV`, `CBC-1971`) | **Live Hardware Verified** | `python3 run.py --external`, [configs/calibrated_closure.json](configs/calibrated_closure.json) |
| C-ABI (`librt_turb`) & C++20 (`preCICE`, `Catalyst2`) | **ABI & Syntax Verified** | `cargo test -p rt-turb-cabi`, `clang++ -std=c++20 -fsyntax-only` |
| Linux `x86_64` / `ARM64`, macOS `ARM64`, Windows `x86_64` | **CI Verified** | [.github/workflows/ci.yml](.github/workflows/ci.yml) |

---

## Scope & Honest Limitations

- **Not a $4096^3$ supercomputer DNS replacement:** Designed for interactive/real-time $32^3$–$128^3$ structure-preserving LES/Spectral-DEC. Coarse-grid TGV (`16^3`/`32^3`) cannot resolve full $Re=1600$ Kolmogorov scales.
- **Immersed-boundary obstacles, not body-fitted unstructured RANS/LES:** STL obstacles use Cartesian Brinkman penalization, suitable for rapid prototyping and FSI coupling rather than aircraft certification.
- **Explicit synthetic offline controls:** Tier 2 (`synthetic_k41_hit_control`) and Tier 3 (`synthetic 8^3 control`) run lightweight `8^3` smoke controls when external JHTDB/STL files are not mounted and are explicitly tagged as such.
- **Mixed/FP32 accuracy tradeoff:** `gpu-triton-mixed` keeps machine-exact FP64 divergence (`4.30e-19`), while 3-step velocity $L^2$ parity vs FP64 is `~2e-6` (vs `~5e-8` in pure `fp64`).
- **Honest `no_gain = True` on `16^3` cross-flow calibration:** Training 8 closure parameters on CBC-1971 (`t*=42->98`) cuts blind CBC `t*=171` error by **2.76x** (`0.2632 -> 0.0953`), but static `c_eddy = 0.28` over-damps ultra-coarse `16^3` transitional TGV (`0.2537 -> 0.3744`). The zero-leakage gate records `no_gain = True` in [configs/calibrated_closure.json](configs/calibrated_closure.json) and defaults automatically to the uncalibrated closure.

---

## Design Inspirations & Mathematical Lineage

RT-TURB-NS builds on structure-preserving geometric discretization: Hirani & Desbrun's Discrete Exterior Calculus (DEC), Symanzik $O(h^4)$ staggered curl/lifting operators, midpoint Cayley–Lamb energy/helicity-preserving integration, Anderson Acceleration AA(3), semi-coarsening geometric AMG for stretched wall grids, and exact `i128` multirate refluxing.

## References & Primary Literature

- W. M. van Rees, A. Leonard, D. I. Pullin, P. Koumoutsakos (2011), *"A comparison of vortex and pseudo-spectral methods for the simulation of periodic vortical flows at high Reynolds numbers,"* *J. Comput. Phys.* 230(8), 2794–2805 (NASA HiOCFD C3.3 $512^3$ DNS).
- G. Comte-Bellot & S. Corrsin (1971), *"Simple Eulerian time correlation of full- and narrow-band velocity signals in grid-generated, 'isotropic' turbulence,"* *J. Fluid Mech.* 48(2), 273–337 (Table 3 wind-tunnel spectra).
- A. N. Hirani (2003), *Discrete Exterior Calculus*, Caltech PhD Thesis.
- preCICE coupling library (`precice.org`) and ParaView Catalyst 2 in-situ visualization specification.

## License & Citation

Released under the [MIT License](LICENSE). If you use `rt-turb-ns` in research or benchmarks, please cite [CITATION.cff](CITATION.cff).
