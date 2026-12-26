"""External Benchmark #2: Comte-Bellot & Corrsin (1971) Wind-Tunnel Decaying Isotropic
Turbulence (`t*=42 -> t*=98 -> blind t*=171`, `zero_posthoc_offset = True`)."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from numpy.typing import NDArray

from rt_turb_ns.benchmarks.baselines import isotropic_energy_spectrum, lift_f2_staggered, readout_f2_inv
from rt_turb_ns.benchmarks.ext_tgv_bench import build_rfft_grids, rk4_3d_ps_step
from rt_turb_ns.benchmarks.ref_cbc_1971 import (
    CBC_DT_12_SIM,
    CBC_DT_23_SIM,
    CBC_RE_SIM,
    CBC_REF_CITATION,
    cbc_sim_spectrum,
    synthesize_cbc_t42_field,
)
from rt_turb_ns.closure_params import ClosureParams, apply_closure_params
from rt_turb_ns.gpu_solver import create_solver


def cbc_station_metrics(
    u_phys: NDArray[np.float64], n: int, station: int, e_target_override: NDArray[np.float64] | None = None,
) -> tuple[float, float]:
    ks, es = isotropic_energy_spectrum(u_phys)
    k_arr, e_arr = np.asarray(ks, dtype=np.float64), np.asarray(es, dtype=np.float64)
    mask = (k_arr >= 2.0) & (k_arr <= max(3.0, float(n // 3)))
    e_num = np.maximum(e_arr[mask], 1e-30)
    e_exp = np.maximum(cbc_sim_spectrum(k_arr[mask], station) if e_target_override is None else e_target_override, 1e-30)
    log10_rmse = float(np.sqrt(np.mean((np.log10(e_num) - np.log10(e_exp)) ** 2)))
    ek_num, ek_exp = float(np.sum(e_arr[mask])), float(np.sum(e_exp))
    return log10_rmse, abs(ek_num - ek_exp) / max(ek_exp, 1e-30)


def _set_u_phys(solver: Any, u_stag: NDArray[np.float64]) -> None:
    if hasattr(solver, "flush_fsal"):
        solver.set_velocity_field(u_stag)
    else:
        solver.set_velocity_field(np.ascontiguousarray(u_stag, dtype=np.float64).ravel().tolist())


def _read_u_phys(solver: Any, h: float) -> NDArray[np.float64]:
    raw = solver.sync_to_cpu() if hasattr(solver, "sync_to_cpu") else np.asarray(solver, dtype=np.float64)
    return readout_f2_inv(raw / h, include_sinc=False)


def rollout_rt_cbc_t98(
    u0: NDArray[np.float64], n: int, n12: int, device: str, precision: str,
    seed: int, closure_params: ClosureParams | list[float] | None,
) -> tuple[Any, NDArray[np.float64]]:
    """Run CBC-1971 `t*=42 -> t*=98` training segment only; returns `(solver, u98_phys)`."""
    h, dt12 = math.tau / n, CBC_DT_12_SIM / n12
    solver = create_solver(n, CBC_RE_SIM, seed=seed, device=device, precision=precision)
    apply_closure_params(solver, closure_params)
    _set_u_phys(solver, lift_f2_staggered(u0, include_sinc=False))
    is_gpu = hasattr(solver, "flush_fsal")
    for st in range(n12):
        solver.step_macro(dt12, flush=(st + 1 == n12)) if is_gpu else solver.step_macro(dt12)
    return solver, _read_u_phys(solver, h)


def _rollout_rt_cbc(
    u0: NDArray[np.float64], n: int, n12: int, n23: int, device: str, precision: str,
    seed: int, closure_params: ClosureParams | list[float] | None,
) -> tuple[dict[str, Any], str]:
    h, dt23 = math.tau / n, CBC_DT_23_SIM / n23
    t0 = time.perf_counter()
    solver, u98 = rollout_rt_cbc_t98(u0, n, n12, device, precision, seed, closure_params)
    r98, e98 = cbc_station_metrics(u98, n, 98)
    is_gpu = hasattr(solver, "flush_fsal")
    for st in range(n23):
        solver.step_macro(dt23, flush=(st + 1 == n23)) if is_gpu else solver.step_macro(dt23)
    u171 = _read_u_phys(solver, h)
    r171, e171 = cbc_station_metrics(u171, n, 171)
    return {
        "spec_log10_rmse_t98": round(r98, 6), "spec_log10_rmse_t171": round(r171, 6),
        "resolved_ek_rel_err_t98": round(e98, 6), "resolved_ek_rel_err_t171": round(e171, 6),
        "wall_clock_s": round(time.perf_counter() - t0, 4), "zero_posthoc_offset": True,
    }, str(solver.solver_engine)


def _rollout_ps_cbc(u0: NDArray[np.float64], n: int, n12: int, n23: int, smag_cs: float) -> dict[str, Any]:
    h, nu = math.tau / n, 1.0 / CBC_RE_SIM
    dt12, dt23 = CBC_DT_12_SIM / n12, CBC_DT_23_SIM / n23
    kx, ky, kz, k2, k2_inv, dealias = build_rfft_grids(n)
    u = u0.copy()
    t0 = time.perf_counter()
    for _ in range(n12):
        u = rk4_3d_ps_step(u, dt12, nu, kx, ky, kz, k2, k2_inv, dealias, smag_cs, h)
    r98, e98 = cbc_station_metrics(u, n, 98)
    for _ in range(n23):
        u = rk4_3d_ps_step(u, dt23, nu, kx, ky, kz, k2, k2_inv, dealias, smag_cs, h)
    r171, e171 = cbc_station_metrics(u, n, 171)
    return {
        "spec_log10_rmse_t98": round(r98, 6), "spec_log10_rmse_t171": round(r171, 6),
        "resolved_ek_rel_err_t98": round(e98, 6), "resolved_ek_rel_err_t171": round(e171, 6),
        "wall_clock_s": round(time.perf_counter() - t0, 4), "zero_posthoc_offset": True,
    }


def run_ext_cbc_1971(
    n: int = 32, device: str = "auto", precision: str = "auto", seed: int = 42,
    closure_params: ClosureParams | list[float] | None = None,
    n_steps_12: int = 71, n_steps_23: int = 93, eval_baselines: bool = True,
) -> dict[str, Any]:
    """1:1 CBC-1971 wind-tunnel decaying turbulence benchmark (`zero_posthoc_offset = True`)."""
    u0 = synthesize_cbc_t42_field(n, seed=seed)
    rt_m, eng = _rollout_rt_cbc(u0, n, n_steps_12, n_steps_23, device, precision, seed, closure_params)
    out: dict[str, Any] = {
        "benchmark": "ext_cbc_1971_wind_tunnel", "citation": CBC_REF_CITATION,
        "n": n, "re_sim": round(CBC_RE_SIM, 4), "seed": seed,
        "k_band": [2, max(3, n // 3)], "solver_engine": eng, "zero_posthoc_offset": True,
        "rt_turb_ns": rt_m,
    }
    if eval_baselines:
        out["smagorinsky_les_cs016"] = _rollout_ps_cbc(u0, n, n_steps_12, n_steps_23, smag_cs=0.16)
        out["underresolved_dns_cs0"] = _rollout_ps_cbc(u0, n, n_steps_12, n_steps_23, smag_cs=0.0)
    return out
