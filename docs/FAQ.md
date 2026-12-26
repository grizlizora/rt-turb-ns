# Frequently Asked Questions (`docs/FAQ.md`)

### 1. How does `rt-turb-ns` differ from OpenFOAM, Dedalus, JAX-CFD, or a PyTorch `cuFFT` solver?
OpenFOAM targets unstructured body-fitted finite-volume RANS/LES for industrial CAD; Dedalus and JAX-CFD target general spectral PDEs or differentiable ML-CFD. `rt-turb-ns` focuses specifically on **real-time, structure-preserving 3D incompressible flow** using Symanzik $O(h^4)$ DEC staggered operators, exact discrete divergence (`div_inf <= 1e-16` in FP64 / `4.30e-19` in `mixed`), and fused Triton + `CUDAGraph` kernels that run **5.08x faster** than a same-GPU Fourier `cuFFT` RK4 solver at `64^3` FP32 (`1,440.8` vs `283.5 FPS`) and **4.90x faster** than `cuFFT` FP64 at `128^3` (`76.5` vs `15.6 FPS`).

### 2. How does `gpu-triton-mixed` achieve `4.30e-19` divergence at `76.5 FPS` on `128^3`?
NVIDIA L4 (Ada Lovelace) has a 1:64 FP64-to-FP32 ALU ratio (`0.47` vs `30.3 TFLOPS`). In `mixed` mode (`python/rt_turb_ns/gpu_mixed_ops.py`), the persistent velocity state `u` is stored in FP64 while the inner FSAL Strang viscous and Lamb–Cayley Picard iterations execute in fast FP32, followed by a fused delta update (`_delta_add_f32_to_f64`) and **one scalar FP64 Helmholtz projection** (`_sub_d0`). This unlocks L4's FP32 bandwidth (`300 GB/s`) while preserving machine-exact FP64 incompressibility.

### 3. Why does `configs/calibrated_closure.json` report `no_gain = True`?
Our zero-leakage calibration (`python3 run.py --calibrate`) trains 8 physical closure parameters **strictly** on Comte-Bellot & Corrsin (1971) `t* = 42 -> 98` and evaluates blind on `t* = 171` and Leave-One-Flow-Out NASA HiOCFD TGV ($Re=1600, t \in [0, 20]$). While calibrated `c_eddy = 0.28` cuts blind CBC-1971 error by **2.76x** (`0.2632 -> 0.0953`), it over-damps ultra-coarse `16^3` transitional TGV (`0.2537 -> 0.3744`). Rather than cherry-picking or hiding this, the gate sets `no_gain = True` and keeps the uncalibrated default closure (which already beats classic Smagorinsky LES by 19% zero-shot on `32^3` CBC-1971: `0.1543` vs `0.1896`).

### 4. Which operating systems, CPUs, and GPUs are supported?
`rt-turb-ns` runs natively with zero Docker on **Linux (`x86_64`, `ARM64`)**, **macOS (`Apple Silicon ARM64`)**, and **Windows (`x86_64`)** via `python3 run.py` (`./start.sh`, `.\start.ps1`). Multi-vendor GPU routing (`gpu_device.py`) supports **NVIDIA CUDA** (Triton + `CUDAGraph`), **AMD ROCm** (gfx9 FP64 Triton + RDNA FP32-safe PyTorch/Parseval), **Intel XPU**, **Apple MPS**, **DirectML**, and **Rust CPU FP64** fallback.

### 5. What is the fastest way to reproduce the NVIDIA L4 benchmarks?
Open [notebooks/colab_l4_bench.ipynb](../notebooks/colab_l4_bench.ipynb) in Google Colab with an L4 GPU runtime and run its single cell, or run `python3 run.py --gpu` on any CUDA machine. On a laptop CPU (no GPU required), `python3 run.py` completes the full CPU + external benchmark suite in `~3.4 s`.

### 6. How are STL obstacles and FSI coupling handled?
Binary and ASCII STL meshes are ingested natively in Rust (`stl_ingest.rs`) and applied via immersed-boundary Brinkman penalization with exact `obstacle_force` reporting and zero-copy VTK/Zarr export. For external fluid–structure interaction and in-situ visualization, C++20 adapters for **preCICE** (`cpp/precice_adapter.cpp`) and **ParaView Catalyst 2** (`cpp/catalyst2_adapter.cpp`) link directly against `librt_turb`.

### 7. Is `rt-turb-ns` a replacement for $4096^3$ supercomputer DNS or production aircraft RANS?
No. `rt-turb-ns` is designed for real-time/interactive $32^3$–$128^3$ structure-preserving LES/Spectral-DEC on single workstations and cloud GPUs. Full Kolmogorov-scale DNS at high $Re_\lambda$ or body-fitted unstructured boundary-layer certification still requires cluster-scale DNS or body-fitted CFD suites.
