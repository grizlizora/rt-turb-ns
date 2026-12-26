"""GPU Spectral-DEC helper ops: FRG calibration, spectral tables, TGV init, AABB mask,
zero-sync Cayley step (`torch.lerp`, hoisted `mu_u`), & 1-block packed diagnostics."""

from __future__ import annotations

import math
from typing import Any

from rt_turb_ns import gpu_kernels as gk
from rt_turb_ns.spectral_diag_ops import spectral_frg_diagnostics
from rt_turb_ns.triton_diag_kernels import launch_frg_diag_reduce
from rt_turb_ns.triton_mixed_diag import launch_mixed_diag_reduce
from rt_turb_ns.triton_step_fusion import triton_diag_pack12


def frg_kolmogorov_h_eff(h_res: float, chi_ep3: float, re_delta: float, rd_0: float = 1.0) -> float:
    h_inf = max((1.0 / 3.0) * (1.0 - min(max(chi_ep3, 0.0), 0.9) ** 2), 0.05)
    return min(max(h_inf + (min(max(h_res, 0.05), 1.0) - h_inf) * (1.0 + max(re_delta, 0.0) / max(rd_0, 0.1)) ** (-0.25), 0.05), 1.0)


def frg_ward_alpha(h_loc: float) -> float:
    h = min(max(h_loc, 0.05), 1.0)
    return (2.0 * h) / (1.0 + h)


def landau_cusp_gate(alpha: float, turb_intensity: float, c_spin: float = 1.0) -> float:
    x4 = (max(1.0 - alpha, 0.0) * max(turb_intensity, 0.0)) ** 4
    return x4 / (x4 + max(c_spin, 0.05) / 729.0)


def build_spectral_tables(n: int, h: float, star1: float, torch_device: Any, dtype: Any) -> tuple[Any, Any, Any]:
    import torch
    with torch.no_grad():
        kf, kh = torch.arange(n, device=torch_device, dtype=dtype), torch.arange(n // 2 + 1, device=torch_device, dtype=dtype)
        sx, sz = 4.0 * torch.sin(math.pi * kf / n).pow(2), 4.0 * torch.sin(math.pi * kh / n).pow(2)
        s3 = sx[:, None, None] + sx[None, :, None] + sz[None, None, :]
        l0 = star1 * s3
        lam0_inv = torch.where(l0 > 1e-30, 1.0 / l0.clamp(min=1e-30), torch.zeros_like(l0))
        lam0_inv[0, 0, 0] = 0.0
        lc = s3 / (h * h)
        ki, kk = torch.minimum(kf, n - kf), torch.minimum(kh, n - kh)
        return lam0_inv, lc + (h * h / 12.0) * lc * lc, (ki[:, None, None] ** 2 + ki[None,:, None] ** 2 + kk[None, None,:] ** 2) > (max(2, n // 4) + 0.5) ** 2


def init_tgv_field(n: int, h: float, torch_device: Any, dtype: Any, project_fn: Any) -> Any:
    import torch
    c = torch.arange(n, device=torch_device, dtype=dtype) * h
    ch, u = c + 0.5 * h, torch.zeros((3, n, n, n), device=torch_device, dtype=dtype)
    u[0] = torch.sin(ch)[:, None, None] * torch.cos(c)[None, :, None] * torch.cos(c)[None, None, :] * h
    u[1] = -torch.cos(c)[:, None, None] * torch.sin(ch)[None, :, None] * torch.cos(c)[None, None, :] * h
    return project_fn(u)


def build_gpu_aabb_mask(n: int, h: float, bmin: list[float], bmax: list[float], torch_device: Any, dtype: Any) -> Any:
    import torch
    lx, span = math.tau, [abs(bmax[a] - bmin[a]) for a in range(3)]
    max_span = max(span)
    if max_span <= 1e-12:
        return torch.zeros((3, n, n, n), device=torch_device, dtype=torch.bool)
    if all(0.0 <= bmin[a] and bmax[a] <= lx and span[a] >= h for a in range(3)):
        lo, hi = bmin, bmax
    else:
        sc = 0.42 * lx / max_span
        half = [max(0.5 * span[a] * sc, 0.6 * h) for a in range(3)]
        lo, hi = [0.5 * lx - half[a] for a in range(3)], [0.5 * lx + half[a] for a in range(3)]
    c = torch.arange(n, device=torch_device, dtype=dtype) * h
    ch = c + 0.5 * h
    mx0, my0, mz0 = (c >= lo[0]) & (c <= hi[0]), (c >= lo[1]) & (c <= hi[1]), (c >= lo[2]) & (c <= hi[2])
    mxh, myh, mzh = (ch >= lo[0]) & (ch <= hi[0]), (ch >= lo[1]) & (ch <= hi[1]), (ch >= lo[2]) & (ch <= hi[2])
    return torch.stack([mxh[:, None, None] & my0[None, :, None] & mz0[None, None, :], mx0[:, None, None] & myh[None, :, None] & mz0[None, None, :], mx0[:, None, None] & my0[None, :, None] & mzh[None, None, :]], dim=0)


def cayley_aspc_step(solver: Any, u: Any, dt: float, gate: float, k_picard: int = 3) -> tuple[Any, Any]:
    """Zero-alloc, zero-sync 4-slot midpoint Cayley (`torch.lerp`, hoisted `mu_u`, `params_gpu`)."""
    import torch

    ws = solver.ws
    ws.aa_reset()
    ws.aspc_predict_into(u, ws.s0)
    g_eff = float(math.tanh(max(gate, 0.0)))
    use_tri = solver.use_triton and u.is_cuda
    if use_tri:
        torch.mean(u, dim=(1, 2, 3), out=ws.mu3)
    for it in range(max(int(k_picard), 1)):
        torch.lerp(u, ws.s0, 0.5, out=ws.s1)
        if use_tri:
            gk.gpu_k_curl_sym4(ws.s1, True, p=ws.s2, out=ws.s3)
            mu_arg = None if (it == 0 and solver.obstacle_mask is not None) else ws.mu3
            out_l, mo = gk.triton_l4_lamb_and_adj(ws.s1, ws.s3, solver.h, solver.star1, g_eff, gv=ws.s2, out=ws.s1, mu=mu_arg, mo_out=ws.mo3, params_gpu=ws.params_gpu, g_idx=1)
            gk.gpu_b1_m1(out_l, solver.star1, True, rhs=ws.rhs)
            buf = ws.fft_buf_view()
            torch.fft.rfftn(ws.rhs, dim=(-3, -2, -1), out=buf); buf.mul_(solver.lam0_inv)
            torch.fft.irfftn(buf, s=(solver.n, solver.n, solver.n), dim=(-3, -2, -1), out=ws.rhs)
            gk.triton_sub_d0_cand_res(out_l, ws.rhs, u, ws.s0, mo, dt, cand=ws.s2, res=ws.s3, params_gpu=ws.params_gpu, dt_idx=0)
        else:
            gk.gpu_k_curl_sym4(ws.s1, False, p=ws.s2, out=ws.s3)
            lamb = gk.gpu_lift4_beltrami_lamb(ws.s1, ws.s3, solver.h, solver.star1, gate, False)
            proj_l = solver._project_div_free(lamb)
            ws.s2.copy_(u).add_(proj_l, alpha=dt)
            torch.sub(ws.s2, ws.s0, out=ws.s3)
        if it + 1 == k_picard:
            ws.s0.copy_(ws.s2)
            torch.amax(ws.s3.abs(), out=ws.res_inf)
            break
        gk.aa3_cramer_ws_gpu(ws.s2, ws.s3, ws, use_tri, ws.s0)
    ws.aspc_push(ws.s0)
    return ws.s0, ws.res_inf


def compute_diag_scalars(solver: Any, u: Any, u_hat: Any = None) -> tuple[Any, Any, Any, Any, Any, Any, Any, Any]:
    if solver.use_triton and u.is_cuda:
        out12 = run_triton_diag_into_out12(solver, solver.ws.zero3, solver.ws.res_inf)
        return out12[0], out12[1], out12[2], out12[3], out12[4], out12[5], out12[6], out12[10]
    uh = u_hat if u_hat is not None else solver._rfftn(u)
    return spectral_frg_diagnostics(u, uh, solver.h, solver.star1, solver.star2, solver.diag_tables)


def run_triton_diag_into_out12(solver: Any, force_vec: Any, res_inf: Any) -> Any:
    ws = solver.ws
    is_mix = solver.precision == "mixed" and solver.has_fp64
    if is_mix:
        launch_mixed_diag_reduce(solver.u, ws.s0, solver.star1, ws.diag_sum, ws.diag_max, ws.diag_e64, ws.diag_max64)
    else:
        launch_frg_diag_reduce(solver.u, solver.star1, ws.diag_sum, ws.diag_max)
    return triton_diag_pack12(ws, force_vec, res_inf, solver.h, solver.star1, solver.star2, is_mixed=is_mix)


def finalize_frg_from_host12(solver: Any, dt: float, re_delta: float, s: list[float]) -> dict[str, Any]:
    solver._last_inv, solver._last_u_max = (s[0], s[1], s[2]), s[10] / solver.h
    solver.picard_gov.update(s[11] / max(s[10], 1.0))
    h_res = 1.0 if (s[4] <= 1e-30 or s[5] <= 1e-30) else min(max(0.5 * math.log(s[5] / s[4]) / math.log(2.0), 0.05), 1.0)
    a_tgt = frg_ward_alpha(frg_kolmogorov_h_eff(h_res, 0.0, re_delta, rd_0=solver._cp.rd_0))
    om_b = 1.0 / (math.sqrt(3.0) * max(dt, 1e-9))
    blend = -math.expm1(-2.0 * om_b * math.tanh(max(math.sqrt(max(2.0 * s[2] / solver.vol, 0.0)), 1e-4) / (2.0 * om_b)) * dt)
    solver.alpha, solver._frg_init = (a_tgt if not solver._frg_init else solver.alpha + blend * (a_tgt - solver.alpha)), True
    turb_i = min(max(math.sqrt(abs(s[6]) / (s[0] / solver.vol + 1e-12)), 0.0), 2.0)
    solver.g_cusp, solver.g_casc = landau_cusp_gate(solver.alpha, turb_i, c_spin=solver._cp.c_spin), landau_cusp_gate(frg_ward_alpha(h_res), turb_i, c_spin=solver._cp.c_spin)
    return {"step": solver.step_idx, "dt": dt, "energy": s[0], "helicity": s[1], "enstrophy": s[2], "div_inf": s[3], "alpha": solver.alpha, "g_cusp": solver.g_cusp, "obstacle_force": [s[7], s[8], s[9]], "solver_engine": solver.solver_engine, "dtype": solver.dtype_label}


def frg_step_diagnostics(solver: Any, dt: float, re_delta: float, force_vec: Any, res_inf: Any, u_hat: Any = None) -> dict[str, Any]:
    import torch

    if solver.use_triton and solver.u.is_cuda:
        return finalize_frg_from_host12(solver, dt, re_delta, run_triton_diag_into_out12(solver, force_vec, res_inf).to("cpu").tolist())
    e, h_v, z, div_inf, d1s, d2s, l_tr, u_inf = compute_diag_scalars(solver, solver.u, u_hat=u_hat)
    acc = torch.float64 if solver.has_fp64 else torch.float32
    vals = [t.to(acc) for t in (e, h_v, z, div_inf, d1s, d2s, l_tr, force_vec[0], force_vec[1], force_vec[2], u_inf, res_inf)]
    return finalize_frg_from_host12(solver, dt, re_delta, torch.stack(vals).to("cpu", dtype=torch.float64).tolist())
