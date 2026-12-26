"""Tier 5 Asymptotic Scaling & Crossover Benchmark (Regimes 5A/5B/5C across 8^3 -> 16^3 -> 32^3
and 64^3 with `--full`), with clean per-n VRAM hygiene, warmup, & zero tracemalloc GPU drag."""

from __future__ import annotations

import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np

from rt_turb_ns import _core
from rt_turb_ns import gpu_device as gd
from rt_turb_ns.benchmarks.baselines import (
    build_aabb_mask_3d,
    readout_f2_inv,
    relative_l2_error,
    run_3d_tgv_pseudospectral,
)
from rt_turb_ns.benchmarks.tier3_aero import build_ahmed_body_stl_bytes
from rt_turb_ns.benchmarks.tier5_metrics import (
    _build_collocated_vertex_mask,
    adaptive_knee_horizon,
    blue_tau_separable,
    run_regime_5a_periodic_tgv,
    scaling_exponent_alpha,
)
from rt_turb_ns.contracts import RunLog, write_atomic_log
from rt_turb_ns.gpu_kernels import SuperLeafBackend
from rt_turb_ns.gpu_solver import create_solver

__all__ = [
    "adaptive_knee_horizon", "blue_tau_separable", "run_tier5_scaling_crossover", "scaling_exponent_alpha",
]


def run_tier5_scaling_crossover(
    ns: list[int] | None = None, device: str = "auto", log_path: Path | None = None,
    full: bool = False, force_fp32: bool = False, precision: str = "auto",
) -> dict[str, Any]:
    t_all = time.perf_counter()
    backend = SuperLeafBackend(device)
    resolved = backend.device
    grid_ns = ns or ([8, 16, 32, 64] if full else [8, 16, 32])
    steps, dt, re_val = 4, 0.02, 1600.0

    reg_5a, rt_ms_a, ref_ms_a, last_spec_err, last_z_drift, last_dev = run_regime_5a_periodic_tgv(
        grid_ns, re_val, steps, dt, device, resolved, force_fp32, precision=precision,
    )

    amg_cap = 32 if full else 16
    amg_ns = [n for n in grid_ns if n <= amg_cap] or [8, 12]
    reg_5b = [dict(_core.benchmark_aniso_wall_amg_vs_cg(n)) for n in amg_ns]

    _, bmin_f, bmax_f = _core.inspect_stl(build_ahmed_body_stl_bytes())
    bmin, bmax = [float(v) for v in bmin_f], [float(v) for v in bmax_f]
    reg_5c: list[dict[str, Any]] = []
    rt_ms_c, ref_ms_c, rt_mem_c, ref_mem_c, rt_gibbs, ref_gibbs = [], [], [], [], [], []
    for n in grid_ns:
        gd.release_and_reset_vram(resolved)
        h = 2.0 * np.pi / n
        solver = create_solver(n, 10_000.0, seed=105, device=device, force_fp32=force_fp32, precision=precision)
        s_dev = str(getattr(solver, "device", "cpu"))
        obs_edges = solver.set_obstacle_aabb(bmin, bmax)
        if hasattr(solver, "reset_tgv"):
            solver.step_macro(dt)
            gd.sync_device(s_dev)
            solver.reset_tgv()
            solver.set_obstacle_aabb(bmin, bmax)
            gd.reset_peak_vram_for(s_dev)
        gd.sync_device(s_dev)
        t0 = time.perf_counter()
        reps = [dict(solver.step_macro(dt)) for _ in range(steps)]
        gd.sync_device(s_dev)
        wall_rt = time.perf_counter() - t0
        peak_vram_bytes = int(solver.peak_vram_mb() * 1048576.0)
        rust_bytes = int(solver.rust_heap_bytes())
        raw_u = solver.sync_to_cpu() if hasattr(solver, "sync_to_cpu") else np.asarray(solver, dtype=np.float64)
        tracemalloc.start()
        _ = dict(solver.step_macro(dt))
        _, peak_rt = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        del solver
        gd.release_and_reset_vram(resolved)
        u_rt = readout_f2_inv(raw_u / h, include_sinc=False)
        mask_staggered = build_aabb_mask_3d(n, bmin, bmax)
        mask_vertex = _build_collocated_vertex_mask(n, bmin, bmax)
        u_rms0 = float(np.sqrt(2.0 * float(reps[0]["energy"]) / (2.0 * np.pi) ** 3))
        eta = dt / max(float(np.log1p(u_rms0 * h * 10_000.0)), 1e-6)
        ref = run_3d_tgv_pseudospectral(n, 10_000.0, steps, dt, obstacle_mask=mask_staggered, brinkman_eta=eta)
        ms_rt = (wall_rt / steps) * 1000.0
        active_dofs = max(3 * (n**3) - obs_edges, 1)
        b_rt = (rust_bytes + int(peak_rt) + peak_vram_bytes) / active_dofs
        b_ref = (ref.peak_mem_mb * 1048576.0) / max(3 * (n**3), 1)
        g_rt = float(np.sqrt(np.mean(u_rt[mask_vertex] ** 2))) if np.any(mask_vertex) else 0.0
        g_ref = float(np.sqrt(np.mean(ref.u_phys[mask_vertex] ** 2))) if np.any(mask_vertex) else 0.0
        rt_ms_c.append(ms_rt); ref_ms_c.append(ref.step_ms)
        rt_mem_c.append(b_rt); ref_mem_c.append(b_ref)
        rt_gibbs.append(g_rt); ref_gibbs.append(g_ref)
        reg_5c.append({
            "n": n, "obstacle_edges": obs_edges, "rt_step_ms": round(ms_rt, 3), "rt_fps": round(1000.0 / max(ms_rt, 1e-9), 2),
            "fft_step_ms": round(ref.step_ms, 3), "l2_err": round(relative_l2_error(ref.u_phys, u_rt), 6),
            "bytes_per_active_dof_rt": round(b_rt, 2), "bytes_per_dof_fft": round(b_ref, 2),
            "solid_gibbs_rms_rt": round(g_rt, 5), "solid_gibbs_rms_fft": round(g_ref, 5),
        })

    crossovers = {
        "N_star_time_5a": adaptive_knee_horizon(grid_ns, rt_ms_a, ref_ms_a),
        "N_star_time_5c": adaptive_knee_horizon(grid_ns, rt_ms_c, ref_ms_c),
        "N_star_mem_5c": adaptive_knee_horizon(grid_ns, rt_mem_c, ref_mem_c),
        "N_star_accuracy_5c": adaptive_knee_horizon(grid_ns, rt_gibbs, ref_gibbs),
        "tau_separable_5a": blue_tau_separable(rt_ms_a), "tau_separable_5c": blue_tau_separable(rt_ms_c),
        "scaling_exponent_5a": scaling_exponent_alpha(grid_ns, rt_ms_a), "scaling_exponent_5c": scaling_exponent_alpha(grid_ns, rt_ms_c),
    }
    total_s = time.perf_counter() - t_all
    if log_path is not None:
        write_atomic_log(
            RunLog(
                suite="tier5_scaling_crossover", case=f"n_{grid_ns[0]}_to_{grid_ns[-1]}",
                solver="rt_turb_ns_dec_cayley", grid=(grid_ns[-1], grid_ns[-1], grid_ns[-1]),
                reynolds=re_val, dt=dt, dtype="float32" if force_fp32 else "float64", seed=42, device=last_dev,
                wall_clock_s=total_s, step_ms=rt_ms_a[-1], fps=1000.0 / max(rt_ms_a[-1], 1e-9),
                peak_mem_mb=max(rt_mem_c) * (grid_ns[-1] ** 3) * 3 / 1048576.0,
                l2_error=float(reg_5a[-1]["l2_err"]), spectrum_error=last_spec_err,
                div_inf=float(reg_5a[-1]["div_inf"]), enstrophy_drift=last_z_drift, rollout_steps=steps,
                baseline_comparison=crossovers,
            ),
            log_path,
        )
    return {
        "suite": "tier5_scaling_crossover", "full_mode": full, "total_wall_clock_s": round(total_s, 4),
        "backend": backend.info().__dict__, "regime_5a_periodic_tgv": reg_5a,
        "regime_5b_aniso_wall_a100": reg_5b, "regime_5c_stl_obstacle_wake": reg_5c, "crossovers": crossovers,
    }
