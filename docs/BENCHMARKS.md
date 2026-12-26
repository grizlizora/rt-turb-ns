# RT-TURB-NS Verified Benchmarks (`docs/BENCHMARKS.md`)

All metrics below are raw, unadjusted measurements (`zero_posthoc_offset = True`) backed by tracked JSON artifacts in [benchmarks/results/](../benchmarks/results/) and [configs/calibrated_closure.json](../configs/calibrated_closure.json).

---

## 1. NVIDIA L4 GPU: `RT-TURB-NS` vs Same-GPU Fourier `cuFFT` RK4 (1:1)

- **Hardware:** Google Colab `Linux / x86_64 / NVIDIA L4 (22.0 GB, 300 GB/s) / triton-cuda`
- **Raw Artifact:** [benchmarks/results/gpu_l4_verified_summary.json](../benchmarks/results/gpu_l4_verified_summary.json)
- **Baseline:** 3D RK4 + 2/3-dealiased pseudospectral Navier–Stokes integrated directly in Fourier space (12 batched 3D FFT calls/step) on the **exact same L4 GPU** ([gpu_cufft_baseline.py](../python/rt_turb_ns/benchmarks/gpu_cufft_baseline.py)).

| Grid | Precision | RT-TURB-NS FPS (`ms/step`) | RT VRAM | RT `div_inf` | Same-GPU `cuFFT` RK4 FPS (`ms/step`) | `cuFFT` VRAM | `cuFFT` `div_inf` | Speedup vs `cuFFT` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `64^3` | `fp32` | **`1,440.8`** (`0.69 ms`) | `47.4 MB` | `4.54e-08` | `283.5` (`3.53 ms`) | `40.1 MB` | `8.74e-06` | **5.08x** |
| `64^3` | `mixed` | **`942.9`** (`1.06 ms`) | `55.5 MB` | **`1.55e-18`** | `264.6` (`fp64`) / `283.5` (`fp32`) | `77.9` / `40.1 MB` | `1.98e-14` / `8.74e-06` | **3.56x vs FP64 / 3.33x vs FP32** |
| `64^3` | `fp64` | `177.1` (`5.65 ms`) | `73.5 MB` | `7.83e-17` | `264.6` (`3.78 ms`) | `77.9 MB` | `1.98e-14` | `0.67x` (253x tighter `div`, `-4.4 MB`) |
| `128^3` | `fp32` | **`103.2`** (`9.69 ms`) | `402.1 MB` | `1.16e-08` | `64.4` (`15.54 ms`) | `309.2 MB` | `1.88e-05` | **1.60x** |
| `128^3` | `mixed` | **`76.5`** (`13.08 ms`) | `467.1 MB` | **`4.30e-19`** | `15.6` (`fp64`) / `64.4` (`fp32`) | `616.5` / `309.2 MB` | `2.92e-14` / `1.88e-05` | **4.90x vs FP64 / 1.19x vs FP32** |
| `128^3` | `fp64` | **`16.4`** (`60.83 ms`) | `634.3 MB` | `1.65e-17` | `15.6` (`64.06 ms`) | `616.5 MB` | `2.92e-14` | **1.05x** (1,770x tighter `div`) |

### GPU vs Rust CPU FP64 Parity (L4)
| Grid | Engine | `L2_step1` | `L2_3step` | `div_inf` | `dE/E` |
|---:|---|---:|---:|---:|---:|
| `16^3` | `gpu-triton-fp64` | `1.90e-12` | `1.01e-05` | `2.49e-16` | `2.01e-05` |
| `32^3` | `gpu-triton-fp64` | `6.20e-12` | `4.95e-08` | `9.86e-17` | `9.77e-08` |
| `32^3` | `gpu-triton-mixed` | `8.29e-07` | `2.03e-06` | **`5.78e-18`** | `3.80e-06` |
| `32^3` | `gpu-triton-fp32` | `8.17e-07` | `2.02e-06` | `7.97e-08` | `3.58e-06` |

---

## 2. Apple M3 Pro CPU (`Darwin / arm64 / rust-cpu-fp64`)

- **Command:** `python3 run.py` (`3.37 s` total wall-clock)
- **Raw Artifact:** [benchmarks/results/cpu_m3_pro_full_bench.json](../benchmarks/results/cpu_m3_pro_full_bench.json)

| Regime | Grid | RT-TURB-NS | CPU Baseline | Accuracy / Memory |
|---|---:|---|---|---|
| **Tier 1 TGV** | `8^3` | `4,369.1 FPS` | 3D Pseudospectral | `L2 = 0.00428`, `div = 1.47e-15` |
| **Tier 1 ABC Beltrami** | `8^3` | Exact skew-symmetric | Analytical | `dE/E = 7.01e-15`, `dH/H = 1.53e-14` |
| **Tier 5A Periodic TGV** | `8^3` | **`4,554.1 FPS`** (`0.220 ms`) | NumPy FFT `0.508 ms` | `L2 = 0.002811`, `div = 1.02e-15` |
| **Tier 5A Periodic TGV** | `16^3` | `589.1 FPS` (`1.697 ms`) | NumPy FFT `0.973 ms` | `L2 = 0.000236`, `div = 3.89e-16` |
| **Tier 5A Periodic TGV** | `32^3` | **`129.0 FPS`** (`7.754 ms`) | NumPy FFT `4.159 ms` | `L2 = 0.000157`, `div = 6.98e-17` |
| **Tier 5B Aniso Wall AMG ($A=100$)** | `16^3` | setup `0.020 ms`, solve **`0.558 ms`** (`5 it`) | Jacobi-CG `10.913 ms` (`399 it`) | **19.6x faster** |
| **Tier 5C STL Obstacle Wake** | `32^3` | **`124.5 FPS`** (`8.035 ms`) | NumPy FFT `14.475 ms` | **`105.53 B/DOF`** vs FFT `221.54 B/DOF` (**2.10x less RAM**) |

---

## 3. External Published CFD Benchmarks (`zero_posthoc_offset = True`)

### A. NASA HiOCFD C3.3 / Van Rees et al. (2011) 3D TGV ($Re=1600, t \in [0, 20]$ vs $512^3$ DNS)
| Grid | RT-TURB-NS `Ek_L2` | RT-TURB-NS `eps_L2` | Smagorinsky ($C_s=0.16$) `Ek_L2` | Under-resolved DNS ($C_s=0$) `Ek_L2` |
|---:|---:|---:|---:|---:|
| `16^3` (CPU) | `0.2537` | **`0.5524`** (vs Smag `0.7661`) | `0.2417` | `0.4532` |
| `32^3` (L4) | **`0.1673`** | `0.5756` | `0.1483` | `0.1279` |

### B. Comte-Bellot & Corrsin (1971) Wind-Tunnel Decaying Grid Turbulence ($t^* = 42 \to 98 \to \text{blind } 171$)
| Grid | RT-TURB-NS `log10(t98 / blind t171)` | Smagorinsky ($C_s=0.16$) `log10(t98 / blind t171)` | Notes |
|---:|---|---|---|
| `16^3` (CPU, default) | `0.2104 / 0.2632` | `0.1539 / 0.2207` | Uncalibrated default |
| `16^3` (CPU, calibrated) | **`0.0451 / 0.0953`** | `0.1539 / 0.2207` | **2.76x** lower blind error; Shuffle Canary `degraded = True` (`0.1886`) |
| `32^3` (L4, default) | `0.1627 /` **`0.1543`** | `0.1606 / 0.1896` | **Uncalibrated RT beats Smagorinsky by 19% zero-shot** |

### C. Zero-Leakage Calibration Honest Outcome ([configs/calibrated_closure.json](../configs/calibrated_closure.json))
- Trained **only** on CBC-1971 `t*=42 -> 98` (`16^3`, 8 physical parameters, SHA-256 verified).
- **Shuffle Canary:** Reversed/scaled target degrades `train_loss` (`0.0458 -> 1.6164`) and blind `t*=171` (`0.0953 -> 0.1886`, `canary_degraded = True`).
- **Leave-One-Flow-Out NASA TGV (`16^3`):** Static `c_eddy = 0.28` over-damps ultra-coarse `16^3` TGV transition (`Ek_L2`: `0.2537 -> 0.3744`), so the gate sets **`no_gain = True`** and keeps the default closure automatically.

---

## 4. Formal Proofs & Property-Based Invariants

- **SymPy (`python/rt_turb_ns/symbolic_proofs.py`):** Exact `d1 * d0 == 0` and `d2 * d1 == 0` on periodic 3D DEC complex, exact `P12 == 1/8`, Hodge condition numbers $\kappa(\star_1) = 9$, $\kappa(\star_2) = 3$, FRG Ward $\alpha(1) = 1$, $\alpha(1/3) = 1/2$.
- **Z3 SMT (`UNSAT`):** Lyapunov passivity ($\tau^{-1} < 2\omega_b \implies \dot{V} < 0$) and BDNK causality ($\alpha \ge 4/3 \implies 1/(3\alpha) \le 1/4$).
- **Property Suite (`tests/test_property_invariants.py`):** 24 deterministic randomized cases across $Re \in [50, 10^5]$, $\Delta t \in [0.002, 0.03]$, anisotropic $[L_x, L_y, L_z] \in [0.5\pi, 4\pi]^3$ verifying `0 NaN/Inf`, `div_inf < 1e-13`, $E(t+\Delta t) \le E(t) + 10^{-12}$, and TGV `16^3` spatial convergence (`< 0.2x` `8^3` error).
