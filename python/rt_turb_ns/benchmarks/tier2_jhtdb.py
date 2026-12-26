"""Tier 2 Real Supercomputer DNS Benchmarks: JHTDB cutouts (honestly tagged when synthetic fallback)."""

from __future__ import annotations

import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np

from rt_turb_ns import _core
from rt_turb_ns.benchmarks.baselines import (
    high_k_alias_energy_ratio,
    isotropic_energy_spectrum,
    lift_f2_staggered,
    readout_f2_inv,
    relative_l2_error,
    run_3d_tgv_pseudospectral,
    spectrum_log_error,
)
from rt_turb_ns.contracts import RunLog, write_atomic_log
from rt_turb_ns.gpu_kernels import SuperLeafBackend


def load_jhtdb_cutout_or_control(cutout_path: Path | None, n: int = 8, seed: int = 777) -> tuple[np.ndarray, str, str]:
    """Load real JHTDB NPY/Zarr cutout if present; otherwise explicitly label synthetic control."""
    if cutout_path is not None and cutout_path.exists():
        if cutout_path.suffix == ".npy":
            return np.asarray(np.load(cutout_path), dtype=np.float64), f"file:{cutout_path.name}", "real_jhtdb_file"
        if cutout_path.is_dir():
            for chunk_p in (cutout_path / "c" / "0" / "0" / "0" / "0", cutout_path / "c" / "0" / "0" / "0"):
                if chunk_p.exists():
                    raw = np.fromfile(chunk_p, dtype="<f8")
                    return raw.reshape(3, n, n, n), f"zarr:{cutout_path.name}", "real_jhtdb_zarr"
    rng = np.random.default_rng(seed)
    f1 = np.fft.fftfreq(n, d=1.0 / n)
    kx, ky, kz = np.meshgrid(f1, f1, f1, indexing="ij")
    kmag = np.sqrt(kx * kx + ky * ky + kz * kz)
    resolved = (kmag > 0.0) & (np.abs(kx) < n / 2.0) & (np.abs(ky) < n / 2.0) & (np.abs(kz) < n / 2.0)
    kmag_safe = np.where(resolved, kmag, 1.0)
    amp = np.where(resolved, kmag_safe ** (-11.0 / 6.0), 0.0)
    raw_phys = rng.standard_normal((3, n, n, n))
    u_hat = np.fft.fftn(raw_phys, axes=(1, 2, 3)) * amp
    kdotu = (kx * u_hat[0] + ky * u_hat[1] + kz * u_hat[2]) / np.where(kmag > 0.0, kmag**2, 1.0)
    u_hat[0] -= kx * kdotu
    u_hat[1] -= ky * kdotu
    u_hat[2] -= kz * kdotu
    return np.fft.ifftn(u_hat, axes=(1, 2, 3)).real, "synthetic_k41_hit_control", "synthetic_offline_control"


def run_tier2_jhtdb(cutout_path: Path | None = None, device: str = "auto", log_path: Path | None = None) -> dict[str, Any]:
    """Evaluate RT-TURB-NS on 8^3 unseen Re=4330 vs 3D pseudospectral ref & K41 spectrum."""
    _ = SuperLeafBackend(device)
    n_grid, re_val, steps, dt = 8, 4330.0, 4, 0.02
    h = 2.0 * np.pi / n_grid
    u_k41, source, dataset_mode = load_jhtdb_cutout_or_control(cutout_path, n=n_grid, seed=777)
    _, es_k41 = isotropic_energy_spectrum(u_k41)

    tracemalloc.start()
    t0 = time.perf_counter()
    solver = _core.RtTurbSolver(n_grid, n_grid, n_grid, re_val, 777)
    solver.set_velocity_field(lift_f2_staggered(u_k41, include_sinc=True).ravel().tolist())
    reports = [dict(solver.step_macro(dt)) for _ in range(steps)]
    wall = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    u_sol = readout_f2_inv(np.asarray(solver, dtype=np.float64) / h, include_sinc=True)
    ref_3d = run_3d_tgv_pseudospectral(n_grid, re_val, steps, dt, smagorinsky_cs=0.0, u0=u_k41)
    ks_sol, es_sol = isotropic_energy_spectrum(u_sol)
    l2_err = relative_l2_error(ref_3d.u_phys, u_sol)
    spec_err = spectrum_log_error(ref_3d.spectrum_e, es_sol)
    alias_ratio = high_k_alias_energy_ratio(es_sol, n_grid)

    if log_path is not None:
        write_atomic_log(
            RunLog(
                suite="tier2_jhtdb", case=source, solver="rt_turb_ns_dec_cayley",
                grid=(n_grid, n_grid, n_grid), reynolds=re_val, dt=dt, dtype="float64", seed=777,
                device=str(getattr(solver, "device", "cpu")), wall_clock_s=wall, step_ms=(wall / steps) * 1000.0,
                fps=steps / max(wall, 1e-9), peak_mem_mb=peak / 1048576.0,
                l2_error=l2_err, spectrum_error=spec_err, div_inf=float(reports[-1]["div_inf"]),
                enstrophy_drift=abs(float(reports[-1]["enstrophy"]) - float(reports[0]["enstrophy"])),
                rollout_steps=steps,
                baseline_comparison={"dataset_mode": dataset_mode, "spec_vs_k41": round(spectrum_log_error(es_k41, es_sol), 4)},
            ),
            log_path,
        )

    return {
        "suite": "tier2_jhtdb",
        "source": source,
        "dataset_mode": dataset_mode,
        "grid": [n_grid, n_grid, n_grid],
        "reynolds": re_val,
        "wall_clock_s": round(wall, 4),
        "peak_mem_mb": round(peak / 1048576.0, 4),
        "div_inf": reports[-1]["div_inf"],
        "l2_error_vs_3d_ref": round(l2_err, 6),
        "spectrum_log_err_vs_3d_ref": round(spec_err, 6),
        "high_k_alias_energy_ratio": round(alias_ratio, 6),
        "spectrum_k": ks_sol,
    }
