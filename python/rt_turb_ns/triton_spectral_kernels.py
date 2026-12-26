"""Fused In-Place Spectral Crank-Nicolson + Chaos Filter Triton Kernel (`N_COMP in {1, 3}`)
and `viscous_cn_inplace` / `project_div_free_ws` helpers (batched-3 FFT for `N <= 64`, 0 allocs)."""

from __future__ import annotations

import functools
from typing import Any

from rt_turb_ns import gpu_kernels as gk


@functools.lru_cache(maxsize=1)
def get_cn_spectral_kernel() -> Any:
    """Compile and cache fused complex spectral CN + high-k chaos attenuation multiplier."""
    import triton
    import triton.language as tl

    @triton.jit # type: ignore[untyped-decorator]
    def _cn_spectral_mul( # type: ignore[no-untyped-def]
        buf_p, lam_p, mask_p, atten_p, params_p, p0_idx, p1_idx, M,
        N_COMP: tl.constexpr, HAS_H1: tl.constexpr, HAS_ATTEN: tl.constexpr, BK: tl.constexpr,
    ):
        dt = buf_p.dtype.element_ty
        idx = tl.program_id(0) * BK + tl.arange(0, BK)
        m = idx < M
        one = tl.full([], 1.0, dt)
        lam = tl.load(lam_p + idx, mask=m, other=0.0)
        h0 = tl.load(params_p + p0_idx).to(dt)
        t0 = h0 * lam
        fac = (one - t0) / (one + t0)
        if HAS_H1:
            h1 = tl.load(params_p + p1_idx).to(dt)
            t1 = h1 * lam
            fac = fac * ((one - t1) / (one + t1))
        if HAS_ATTEN:
            att = tl.load(atten_p).to(dt)
            hk = tl.load(mask_p + idx, mask=m, other=0) != 0
            fac = fac * tl.where(hk, one - att, one)
        for c in tl.static_range(N_COMP):
            off = c * 2 * M + 2 * idx
            re = tl.load(buf_p + off, mask=m, other=0.0)
            im = tl.load(buf_p + off + 1, mask=m, other=0.0)
            tl.store(buf_p + off, re * fac, mask=m)
            tl.store(buf_p + off + 1, im * fac, mask=m)

    return _cn_spectral_mul


def triton_cn_spectral_mul(
    buf: Any, lam_c4: Any, high_k_mask: Any, atten: Any, params_gpu: Any,
    p0_idx: int, p1_idx: int, n_comp: int = 1, has_h1: bool = False,
) -> None:
    """Scale complex `buf` (`(n,n,n//2+1)` or `(3,n,n,n//2+1)`) in-place with 0 temp allocs."""
    import torch
    import triton

    buf_r = torch.view_as_real(buf).reshape(-1)
    m_size = int(lam_c4.numel())
    has_att = atten is not None
    att_ptr = atten if has_att else params_gpu
    get_cn_spectral_kernel()[(triton.cdiv(m_size, 256),)](
        buf_r, lam_c4.reshape(-1), high_k_mask.reshape(-1), att_ptr, params_gpu,
        int(p0_idx), int(p1_idx), m_size,
        N_COMP=int(n_comp), HAS_H1=bool(has_h1), HAS_ATTEN=bool(has_att), BK=256,
    )


def viscous_cn_inplace(
    solver: Any, u: Any, dt_nu_pairs: list[float], atten: Any = None, from_params: bool = False, has_h1: bool = False,
) -> None:
    """Fused in-place spectral CN + chaos filter (batched-3 FFT for `N <= 64`, 1-comp for `N > 64`)."""
    import torch

    ws = solver.ws
    if (not from_params) and (not any(x > 0.0 for x in dt_nu_pairs)) and atten is None:
        return
    if ws.can_out_fft and solver.use_triton and u.is_cuda:
        if not from_params:
            ws.params_cpu[2] = 0.5 * dt_nu_pairs[0] if len(dt_nu_pairs) >= 1 else 0.0
            ws.params_cpu[3] = 0.5 * dt_nu_pairs[1] if len(dt_nu_pairs) >= 2 else 0.0
            ws.params_gpu[2:4].copy_(ws.params_cpu[2:4], non_blocking=True)
            has_h1 = len(dt_nu_pairs) >= 2
        if solver.n <= 64 and u.data_ptr() not in (ws.s1.data_ptr(), ws.s2.data_ptr()):
            buf3 = ws.fft_buf3_view()
            torch.fft.rfftn(u, dim=(-3, -2, -1), out=buf3)
            triton_cn_spectral_mul(buf3, solver.lam_c4, solver._high_k_mask, atten, ws.params_gpu, 2, 3, n_comp=3, has_h1=has_h1)
            torch.fft.irfftn(buf3, s=(solver.n, solver.n, solver.n), dim=(-3, -2, -1), out=u)
            return
        buf = ws.fft_buf_view()
        for a in range(3):
            torch.fft.rfftn(u[a], dim=(-3, -2, -1), out=buf)
            triton_cn_spectral_mul(buf, solver.lam_c4, solver._high_k_mask, atten, ws.params_gpu, 2, 3, n_comp=1, has_h1=has_h1)
            torch.fft.irfftn(buf, s=(solver.n, solver.n, solver.n), dim=(-3, -2, -1), out=u[a])
        return
    mult = torch.ones_like(solver.lam_c4)
    for dt_nu in dt_nu_pairs:
        if dt_nu > 0.0:
            half = 0.5 * dt_nu * solver.lam_c4
            mult.mul_((1.0 - half) / (1.0 + half))
    if atten is not None:
        mult.mul_(torch.where(solver._high_k_mask, 1.0 - atten.to(solver.dtype), 1.0))
    if ws.can_out_fft:
        buf = ws.fft_buf_view()
        for a in range(3):
            torch.fft.rfftn(u[a], dim=(-3, -2, -1), out=buf); buf.mul_(mult)
            torch.fft.irfftn(buf, s=(solver.n, solver.n, solver.n), dim=(-3, -2, -1), out=u[a])
    else:
        for a in range(3):
            u[a].copy_(solver._irfftn(solver._rfftn(u[a]) * mult))


def project_div_free_ws(solver: Any, u: Any) -> Any:
    """Zero-alloc workspace Helmholtz projection for `GpuSpectralDecSolver`."""
    import torch

    rhs = gk.gpu_b1_m1(u, solver.star1, solver.use_triton, rhs=solver.ws.rhs)
    if solver.ws.can_out_fft:
        buf = solver.ws.fft_buf_view()
        torch.fft.rfftn(rhs, dim=(-3, -2, -1), out=buf); buf.mul_(solver.lam0_inv)
        phi = torch.fft.irfftn(buf, s=(solver.n, solver.n, solver.n), dim=(-3, -2, -1), out=solver.ws.rhs)
    else:
        phi = solver._irfftn(solver._rfftn(rhs) * solver.lam0_inv)
    return gk.triton_sub_d0(u, phi) if (solver.use_triton and u.is_cuda) else u - torch.stack([torch.roll(phi, -1, dims=0) - phi, torch.roll(phi, -1, dims=1) - phi, torch.roll(phi, -1, dims=2) - phi], dim=0)
