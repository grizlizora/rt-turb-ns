"""External Benchmark #1: 3D Taylor-Green Vortex Re=1600 (`t in [0, 20]`) vs Published
NASA HiOCFD C3.3 / Van Rees (2011) 512^3 Spectral DNS (`zero_posthoc_offset = True`)."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from numpy.typing import NDArray

from rt_turb_ns.benchmarks.ref_tgv_re1600 import (
    TGV_RE1600_512_PEAK,
    TGV_REF_CITATION,
    interp_tgv_ref,
)
from rt_turb_ns.closure_params import ClosureParams, apply_closure_params
from rt_turb_ns.gpu_solver import create_solver


def build_rfft_grids(n: int) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    kf = np.fft.fftfreq(n, d=1.0 / n)
    kr = np.fft.rfftfreq(n, d=1.0 / n)
    kx, ky, kz = np.meshgrid(kf, kf, kr, indexing="ij")
    k2 = kx * kx + ky * ky + kz * kz
    k2_inv = np.where(k2 > 0.0, 1.0 / np.where(k2 > 0.0, k2, 1.0), 0.0)
    dealias = (np.abs(kx) <= n / 3.0) & (np.abs(ky) <= n / 3.0) & (np.abs(kz) <= n / 3.0)
    return kx, ky, kz, k2, k2_inv, dealias


def rk4_3d_ps_step(
    u: NDArray[np.float64], dt: float, nu: float,
    kx: NDArray[np.float64], ky: NDArray[np.float64], kz: NDArray[np.float64],
    k2: NDArray[np.float64], k2_inv: NDArray[np.float64], dealias: NDArray[np.bool_],
    smag_cs: float, h: float,
) -> NDArray[np.float64]:
    """2/3-dealiased 3D RK4 pseudospectral Navier-Stokes / Smagorinsky LES step."""
    n = u.shape[1]
    s3 = (n, n, n)

    def _rhs(uh: NDArray[np.complex128]) -> NDArray[np.complex128]:
        uhd = uh * dealias
        ud = np.fft.irfftn(uhd, s=s3, axes=(1, 2, 3))
        wx = np.fft.irfftn(1j * (ky * uhd[2] - kz * uhd[1]), s=s3, axes=(0, 1, 2))
        wy = np.fft.irfftn(1j * (kz * uhd[0] - kx * uhd[2]), s=s3, axes=(0, 1, 2))
        wz = np.fft.irfftn(1j * (kx * uhd[1] - ky * uhd[0]), s=s3, axes=(0, 1, 2))
        nl = np.stack([ud[1] * wz - ud[2] * wy, ud[2] * wx - ud[0] * wz, ud[0] * wy - ud[1] * wx], axis=0)
        nh = np.fft.rfftn(nl, axes=(1, 2, 3)) * dealias
        kdot = (kx * nh[0] + ky * nh[1] + kz * nh[2]) * k2_inv
        nh[0] -= kx * kdot; nh[1] -= ky * kdot; nh[2] -= kz * kdot
        nu_e = nu + ((smag_cs * h) ** 2 * float(np.sqrt(np.mean(wx * wx + wy * wy + wz * wz))) if smag_cs > 0.0 else 0.0)
        return np.asarray(nh - nu_e * k2 * uh, dtype=np.complex128)

    uh0 = np.fft.rfftn(u, axes=(1, 2, 3))
    k1 = _rhs(uh0)
    k2r = _rhs(uh0 + 0.5 * dt * k1)
    k3 = _rhs(uh0 + 0.5 * dt * k2r)
    k4 = _rhs(uh0 + dt * k3)
    return np.asarray(np.fft.irfftn(uh0 + (dt / 6.0) * (k1 + 2.0 * k2r + 2.0 * k3 + k4), s=s3, axes=(1, 2, 3)), dtype=np.float64)


def _tgv_metrics(times: list[float], eks: list[float], wall_s: float) -> dict[str, Any]:
    t_arr, ek_arr = np.asarray(times, dtype=np.float64), np.asarray(eks, dtype=np.float64)
    eps_arr = -np.gradient(ek_arr, t_arr)
    ek_ref, eps_ref, _ = interp_tgv_ref(t_arr)
    ek_l2 = float(np.linalg.norm(ek_arr - ek_ref) / max(float(np.linalg.norm(ek_ref)), 1e-18))
    eps_l2 = float(np.linalg.norm(eps_arr - eps_ref) / max(float(np.linalg.norm(eps_ref)), 1e-18))
    pk_i = int(np.argmax(eps_arr))
    t_pk, eps_pk = float(t_arr[pk_i]), float(eps_arr[pk_i])
    return {
        "ek_rel_l2": round(ek_l2, 6), "eps_rel_l2": round(eps_l2, 6),
        "eps_peak": round(eps_pk, 6), "eps_peak_rel_err": round(abs(eps_pk - TGV_RE1600_512_PEAK[2]) / TGV_RE1600_512_PEAK[2], 6),
        "t_peak": round(t_pk, 3), "t_peak_abs_err": round(abs(t_pk - TGV_RE1600_512_PEAK[0]), 4),
        "ek_final": round(float(ek_arr[-1]), 6), "wall_clock_s": round(wall_s, 4), "zero_posthoc_offset": True,
    }


def _rollout_ps_tgv(n: int, reynolds: float, dt: float, steps: int, stride: int, smag_cs: float) -> tuple[list[float], list[float], float]:
    h, nu = math.tau / n, 1.0 / reynolds
    c = np.arange(n, dtype=np.float64) * h
    x, y, z = np.meshgrid(c, c, c, indexing="ij")
    u = np.stack([np.sin(x) * np.cos(y) * np.cos(z), -np.cos(x) * np.sin(y) * np.cos(z), np.zeros_like(x)], axis=0)
    kx, ky, kz, k2, k2_inv, dealias = build_rfft_grids(n)
    times, eks = [0.0], [float(0.5 * np.mean(np.sum(u * u, axis=0)))]
    t0 = time.perf_counter()
    for st in range(1, steps + 1):
        u = rk4_3d_ps_step(u, dt, nu, kx, ky, kz, k2, k2_inv, dealias, smag_cs, h)
        if st % stride == 0 or st == steps:
            times.append(st * dt); eks.append(float(0.5 * np.mean(np.sum(u * u, axis=0))))
    return times, eks, time.perf_counter() - t0


def _rollout_rt_tgv(
    n: int, reynolds: float, dt: float, steps: int, stride: int,
    device: str, precision: str, closure_params: ClosureParams | list[float] | None,
) -> tuple[list[float], list[float], float, str]:
    solver = create_solver(n, reynolds, seed=42, device=device, precision=precision)
    apply_closure_params(solver, closure_params)
    vol, is_gpu = math.tau**3, hasattr(solver, "flush_fsal")
    times, eks = [0.0], [0.125]
    t0 = time.perf_counter()
    for st in range(1, steps + 1):
        sample = (st % stride == 0) or (st == steps)
        rep = dict(solver.step_macro(dt, flush=True)) if (is_gpu and sample) else dict(solver.step_macro(dt))
        if sample:
            times.append(st * dt); eks.append(float(rep["energy"]) / vol)
    return times, eks, time.perf_counter() - t0, str(solver.solver_engine)


def run_ext_tgv_re1600(
    n: int = 32, dt: float = 0.05, device: str = "auto", precision: str = "auto",
    closure_params: ClosureParams | list[float] | None = None, t_end: float = 20.0,
    eval_baselines: bool = True,
) -> dict[str, Any]:
    """1:1 TGV Re=1600 benchmark against NASA HiOCFD 512^3 DNS (`zero_posthoc_offset = True`)."""
    steps = max(2, round(t_end / dt))
    stride = max(1, round(0.5 / dt))
    t_rt, e_rt, w_rt, eng = _rollout_rt_tgv(n, 1600.0, dt, steps, stride, device, precision, closure_params)
    out: dict[str, Any] = {
        "benchmark": "ext_tgv_re1600_nasa_hiocfd_512dns", "citation": TGV_REF_CITATION,
        "n": n, "dt": dt, "t_end": t_end, "steps": steps, "solver_engine": eng, "zero_posthoc_offset": True,
        "ref_peak": {"t": TGV_RE1600_512_PEAK[0], "eps": TGV_RE1600_512_PEAK[2], "ek": TGV_RE1600_512_PEAK[1]},
        "rt_turb_ns": _tgv_metrics(t_rt, e_rt, w_rt),
    }
    if eval_baselines:
        t_sm, e_sm, w_sm = _rollout_ps_tgv(n, 1600.0, dt, steps, stride, smag_cs=0.16)
        t_u, e_u, w_u = _rollout_ps_tgv(n, 1600.0, dt, steps, stride, smag_cs=0.0)
        out["smagorinsky_les_cs016"] = _tgv_metrics(t_sm, e_sm, w_sm)
        out["underresolved_dns_cs0"] = _tgv_metrics(t_u, e_u, w_u)
    return out
