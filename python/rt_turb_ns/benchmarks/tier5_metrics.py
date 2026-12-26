"""Tier 5 crossover metrics, collocated vertex AABB mask, and Regime 5A Periodic TGV runner."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from rt_turb_ns import gpu_device as gd
from rt_turb_ns.benchmarks.baselines import (
    isotropic_energy_spectrum,
    readout_f2_inv,
    relative_l2_error,
    run_3d_tgv_pseudospectral,
    spectrum_log_error,
)
from rt_turb_ns.gpu_solver import create_solver


def _build_collocated_vertex_mask(n: int, bmin: list[float], bmax: list[float]) -> np.ndarray:
    """Collocated vertex AABB mask at `(x_i, y_j, z_k)` with `in_dom` parity matching `baselines.py`."""
    lx = 2.0 * np.pi
    h = lx / n
    span = [abs(bmax[a] - bmin[a]) for a in range(3)]
    max_span = max(span)
    if max_span <= 1e-12:
        return np.zeros((3, n, n, n), dtype=np.bool_)
    if all(0.0 <= bmin[a] and bmax[a] <= lx and span[a] >= h for a in range(3)):
        lo, hi = bmin, bmax
    else:
        sc = 0.42 * lx / max_span
        half = [max(0.5 * span[a] * sc, 0.6 * h) for a in range(3)]
        lo, hi = [0.5 * lx - half[a] for a in range(3)], [0.5 * lx + half[a] for a in range(3)]
    c = np.arange(n, dtype=np.float64) * h
    inside = (
        ((c >= lo[0]) & (c <= hi[0]))[:, None, None]
        & ((c >= lo[1]) & (c <= hi[1]))[None, :, None]
        & ((c >= lo[2]) & (c <= hi[2]))[None, None, :]
    )
    return np.broadcast_to(inside, (3, n, n, n)).copy()


def adaptive_knee_horizon(ns: list[int], rt_vals: list[float], ref_vals: list[float]) -> float | None:
    if len(ns) < 2:
        return None
    for i in range(len(ns) - 1):
        d0, d1 = rt_vals[i] - ref_vals[i], rt_vals[i + 1] - ref_vals[i + 1]
        if d0 <= 0.0:
            return float(ns[i])
        if d0 * d1 <= 0.0 and abs(d1 - d0) > 1e-18:
            t = abs(d0) / abs(d1 - d0)
            return round(float(ns[i] * ((ns[i + 1] / ns[i]) ** t)), 2)
    slope_rt = math.log(max(rt_vals[-1], 1e-12) / max(rt_vals[0], 1e-12)) / math.log(ns[-1] / ns[0])
    slope_ref = math.log(max(ref_vals[-1], 1e-12) / max(ref_vals[0], 1e-12)) / math.log(ns[-1] / ns[0])
    if slope_rt < slope_ref - 1e-6:
        log_n = math.log(ns[0]) + math.log(max(rt_vals[0], 1e-12) / max(ref_vals[0], 1e-12)) / (slope_ref - slope_rt)
        return round(math.exp(min(log_n, math.log(4096.0))), 2)
    return None


def blue_tau_separable(vals: list[float]) -> float:
    n = len(vals)
    if n <= 1:
        return 0.0
    scale = max((abs(v) for v in vals), default=0.0)
    if scale <= 1e-30:
        return 0.0
    xs = [abs(v) / scale for v in vals]
    l2 = math.sqrt(sum(v * v for v in xs))
    return 0.0 if l2 <= 1e-30 else round(min(max(1.0 - sum(xs) / (math.sqrt(n) * l2), 0.0), 1.0), 6)


def scaling_exponent_alpha(ns: list[int], costs: list[float]) -> float:
    if len(ns) < 2 or costs[0] <= 0.0 or costs[-1] <= 0.0:
        return 1.0
    return round(math.log(costs[-1] / costs[0]) / math.log((ns[-1] ** 3) / (ns[0] ** 3)), 4)


def run_regime_5a_periodic_tgv(
    grid_ns: list[int], re_val: float, steps: int, dt: float,
    device: str, resolved: str, force_fp32: bool, precision: str = "auto",
) -> tuple[list[dict[str, Any]], list[float], list[float], float, float, str]:
    reg_5a: list[dict[str, Any]] = []
    rt_ms_a, ref_ms_a = [], []
    last_spec_err, last_z_drift, last_dev = 0.0, 0.0, "cpu"
    for n in grid_ns:
        gd.release_and_reset_vram(resolved)
        h = 2.0 * np.pi / n
        solver = create_solver(n, re_val, seed=42, device=device, force_fp32=force_fp32, precision=precision)
        s_dev = str(getattr(solver, "device", "cpu"))
        if hasattr(solver, "reset_tgv"):
            for _ in range(4):
                solver.step_macro(dt)
            gd.sync_device(s_dev)
            solver.reset_tgv()
            gd.reset_peak_vram_for(s_dev)
        gd.sync_device(s_dev)
        t0 = time.perf_counter()
        reps = [dict(solver.step_macro(dt)) for _ in range(steps)]
        gd.sync_device(s_dev)
        wall_rt = time.perf_counter() - t0
        raw_u = solver.sync_to_cpu() if hasattr(solver, "sync_to_cpu") else np.asarray(solver, dtype=np.float64)
        engine_tag = str(solver.solver_engine)
        del solver
        gd.release_and_reset_vram(resolved)
        u_rt = readout_f2_inv(raw_u / h, include_sinc=False)
        ref = run_3d_tgv_pseudospectral(n, re_val, steps, dt, smagorinsky_cs=0.0)
        ms_rt = (wall_rt / steps) * 1000.0
        rt_ms_a.append(ms_rt); ref_ms_a.append(ref.step_ms)
        last_spec_err = spectrum_log_error(ref.spectrum_e, isotropic_energy_spectrum(u_rt)[1])
        last_z_drift = abs(float(reps[-1]["enstrophy"]) - float(reps[0]["enstrophy"]))
        last_dev = s_dev
        reg_5a.append({
            "n": n, "dofs": 3 * (n**3), "rt_step_ms": round(ms_rt, 3), "rt_fps": round(1000.0 / max(ms_rt, 1e-9), 2),
            "fft_step_ms": round(ref.step_ms, 3), "l2_err": round(relative_l2_error(ref.u_phys, u_rt), 6),
            "div_inf": reps[-1]["div_inf"], "solver_engine": engine_tag,
        })
    return reg_5a, rt_ms_a, ref_ms_a, last_spec_err, last_z_drift, last_dev
