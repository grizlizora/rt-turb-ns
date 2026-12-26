"""Zero-Alloc FP64 Helmholtz Projection, Standard FSAL, & Mixed-Precision FSAL Steps."""

from __future__ import annotations

import math
from typing import Any

from rt_turb_ns import gpu_chaos_governor as gcg
from rt_turb_ns import gpu_kernels as gk
from rt_turb_ns.gpu_dec_ops import _kbn_add
from rt_turb_ns.triton_dec_kernels import triton_delta_add_f32_to_f64
from rt_turb_ns.triton_spectral_kernels import project_div_free_ws, viscous_cn_inplace

__all__ = [
    "_apply_mixed_delta", "build_lam0_inv_64", "flush_fsal_mixed", "project_div_free_fp64",
    "project_div_free_ws", "step_mixed_defect_correction", "step_standard_fsal", "viscous_cn_inplace",
]


def build_lam0_inv_64(n: int, star1: float, device: Any) -> Any:
    import torch

    with torch.no_grad():
        kf, kh = torch.arange(n, device=device, dtype=torch.float64), torch.arange(n // 2 + 1, device=device, dtype=torch.float64)
        sx, sz = 4.0 * torch.sin(math.pi * kf / n).pow(2), 4.0 * torch.sin(math.pi * kh / n).pow(2)
        l0 = star1 * (sx[:, None, None] + sx[None, :, None] + sz[None, None, :])
        inv = torch.where(l0 > 1e-30, 1.0 / l0.clamp(min=1e-30), torch.zeros_like(l0))
        inv[0, 0, 0] = 0.0
        return inv


def project_div_free_fp64(solver: Any, u64: Any) -> Any:
    """Zero-alloc 1-scalar FP64 Helmholtz projection (`ws.rhs64_view` + `ws.fft64_buf_view`)."""
    import torch

    ws = solver.ws
    if ws.can_out_fft and solver.n >= 4:
        rhs64 = gk.gpu_b1_m1(u64, solver.star1, solver.use_triton, rhs=ws.rhs64_view())
        buf64 = ws.fft64_buf_view()
        torch.fft.rfftn(rhs64, dim=(-3, -2, -1), out=buf64); buf64.mul_(solver.lam0_inv_64)
        phi64 = torch.fft.irfftn(buf64, s=(solver.n, solver.n, solver.n), dim=(-3, -2, -1), out=rhs64)
    else:
        rhs64 = gk.gpu_b1_m1(u64, solver.star1, solver.use_triton)
        phi64 = torch.fft.irfftn(torch.fft.rfftn(rhs64, dim=(-3, -2, -1)) * solver.lam0_inv_64, s=(solver.n, solver.n, solver.n), dim=(-3, -2, -1))
    if solver.use_triton and u64.is_cuda:
        return gk.triton_sub_d0(u64, phi64, out=u64)
    u64[0].sub_(torch.roll(phi64, -1, dims=0) - phi64)
    u64[1].sub_(torch.roll(phi64, -1, dims=1) - phi64)
    u64[2].sub_(torch.roll(phi64, -1, dims=2) - phi64)
    return u64


def _apply_mixed_delta(solver: Any, u_new32: Any) -> None:
    import torch

    if solver.has_fp64:
        if solver.use_triton and solver.u.is_cuda:
            triton_delta_add_f32_to_f64(solver.u, u_new32)
        else:
            solver.u.add_((u_new32 - solver.u.to(torch.float32)).to(torch.float64))
    else:
        solver.u, solver._u_lo = _kbn_add(solver.u, u_new32 - solver.u, solver._u_lo)


def flush_fsal_mixed(solver: Any) -> None:
    """Apply deferred FSAL trailing half-viscous + chaos filter cleanly for `mixed` mode."""
    import torch

    if solver._pending_visc is None:
        return
    with torch.no_grad():
        dt_p, nu_p = solver._pending_visc
        solver.ws.u_work.copy_(solver.u)
        viscous_cn_inplace(solver, solver.ws.u_work, [0.5 * dt_p * nu_p], atten=solver._pending_chaos_atten)
        _apply_mixed_delta(solver, solver.ws.u_work)
        if solver.has_fp64:
            project_div_free_fp64(solver, solver.u)
        else:
            solver.u.copy_(solver._project_div_free(solver.u))
            if solver._u_lo is not None:
                solver._u_lo.zero_()
        solver._pending_visc, solver._pending_chaos_atten = None, None
        solver.ws.chaos_atten.zero_()


def step_standard_fsal(solver: Any, dt: float, nu_tot: float, live_gate: float, k_pic: int, re_delta: float, flush: bool, cayley_fn: Any, diag_fn: Any) -> dict[str, Any]:
    import torch

    ws, force_vec = solver.ws, solver.ws.zero3
    if solver.obstacle_mask is None:
        pairs = ([0.5 * solver._pending_visc[0] * solver._pending_visc[1]] if solver._pending_visc is not None else []) + [0.5 * dt * nu_tot]
        viscous_cn_inplace(solver, solver.u, pairs, atten=solver._pending_chaos_atten, from_params=(solver.use_triton and solver.u.is_cuda), has_h1=True)
        u_cay, res_inf = cayley_fn(solver, solver.u, dt, live_gate, k_pic)
        atten = gcg.compute_chaos_atten_gpu(u_cay, solver.u, ws.prev_du, ws.s1_f32_view(), has_fp64=solver.has_fp64, ws=ws, c_chaos=solver._cp.c_chaos, max_atten=solver._cp.max_atten)
        solver.u.copy_(u_cay); solver._pending_visc, solver._pending_chaos_atten = (dt, nu_tot), atten
        if flush:
            solver.flush_fsal()
    else:
        solver.flush_fsal(); viscous_cn_inplace(solver, solver.u, [0.5 * dt * nu_tot])
        u_cay, res_inf = cayley_fn(solver, solver.u, dt, live_gate, k_pic)
        atten = gcg.compute_chaos_atten_gpu(u_cay, solver.u, ws.prev_du, ws.s1_f32_view(), has_fp64=solver.has_fp64, ws=ws, c_chaos=solver._cp.c_chaos, max_atten=solver._cp.max_atten)
        viscous_cn_inplace(solver, u_cay, [0.5 * dt * nu_tot], atten=atten)
        eta = dt / max(math.log1p(re_delta), 1e-6)
        u_damped = torch.where(solver.obstacle_mask, u_cay * math.exp(-dt / max(eta, 1e-6)), u_cay)
        force_vec = solver.star1 * (u_cay - u_damped).sum(dim=(1, 2, 3)) / dt
        solver.u.copy_(solver._project_div_free(u_damped))
    solver.step_idx += 1
    return dict(diag_fn(solver, dt, re_delta, force_vec, res_inf))


def step_mixed_defect_correction(solver: Any, dt: float, nu_tot: float, live_gate: float, k_picard: int, re_delta: float, flush: bool, cayley_fn: Any, diag_fn: Any) -> dict[str, Any]:
    """Exact FSAL mixed-precision defect correction with zero-clone delta & zero-alloc FP64 proj."""
    import torch

    ws, force_vec = solver.ws, solver.ws.zero3
    if solver.obstacle_mask is None:
        ws.u_work.copy_(solver.u)
        pairs = ([0.5 * solver._pending_visc[0] * solver._pending_visc[1]] if solver._pending_visc is not None else []) + [0.5 * dt * nu_tot]
        viscous_cn_inplace(solver, ws.u_work, pairs, atten=solver._pending_chaos_atten, from_params=(solver.use_triton and solver.u.is_cuda), has_h1=True)
        u_cay_32, res_inf = cayley_fn(solver, ws.u_work, dt, live_gate, k_picard)
        atten = gcg.compute_chaos_atten_gpu(u_cay_32, ws.u_work, ws.prev_du, ws.s1_f32_view(), has_fp64=solver.has_fp64, ws=ws, c_chaos=solver._cp.c_chaos, max_atten=solver._cp.max_atten)
        _apply_mixed_delta(solver, u_cay_32)
        if solver.has_fp64:
            project_div_free_fp64(solver, solver.u)
        else:
            solver.u.copy_(solver._project_div_free(solver.u))
            if solver._u_lo is not None: solver._u_lo.zero_()
        solver._pending_visc, solver._pending_chaos_atten = (dt, nu_tot), atten
        if flush:
            flush_fsal_mixed(solver)
    else:
        flush_fsal_mixed(solver); ws.u_work.copy_(solver.u)
        viscous_cn_inplace(solver, ws.u_work, [0.5 * dt * nu_tot])
        u_cay_32, res_inf = cayley_fn(solver, ws.u_work, dt, live_gate, k_picard)
        atten = gcg.compute_chaos_atten_gpu(u_cay_32, ws.u_work, ws.prev_du, ws.s1_f32_view(), has_fp64=solver.has_fp64, ws=ws, c_chaos=solver._cp.c_chaos, max_atten=solver._cp.max_atten)
        viscous_cn_inplace(solver, u_cay_32, [0.5 * dt * nu_tot], atten=atten)
        _apply_mixed_delta(solver, u_cay_32)
        eta = dt / max(math.log1p(re_delta), 1e-6)
        u_damped = torch.where(solver.obstacle_mask, solver.u * math.exp(-dt / max(eta, 1e-6)), solver.u)
        force_vec = solver.star1 * (solver.u - u_damped).sum(dim=(1, 2, 3)) / dt
        solver.u.copy_(u_damped)
        if solver.has_fp64:
            project_div_free_fp64(solver, solver.u)
        else:
            solver.u.copy_(solver._project_div_free(solver.u))
            if solver._u_lo is not None: solver._u_lo.zero_()
    solver.step_idx += 1
    return dict(diag_fn(solver, dt, re_delta, force_vec, res_inf, u_hat=None))
