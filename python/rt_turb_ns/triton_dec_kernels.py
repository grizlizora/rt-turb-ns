"""Cached 2D/1D Triton DEC Kernel Launcher with `params_gpu` & Workspace Slots."""

from __future__ import annotations

import functools
from typing import Any

from rt_turb_ns.triton_curl_kernels import get_curl_kernels
from rt_turb_ns.triton_lamb_kernels import get_lamb_kernels


def _grid_and_bk(nx: int, ny: int, nz: int) -> tuple[tuple[int, int], int]:
    import triton

    bk = min(max(int(triton.next_power_of_2(nz)), 16), 64)
    return (nx * ny, triton.cdiv(nz, bk)), bk


@functools.lru_cache(maxsize=1)
def get_triton_dec_kernels() -> tuple[Any, Any, Any, Any, Any, Any, Any, Any, Any]:
    """Compile and cache all 9 fused 2D/1D DEC Triton kernels once per process."""
    d1_p12, sym4 = get_curl_kernels()
    l4_lamb, l4t, b1m1, sub_d0_cr, sub_d0, aa3_comb, delta_add = get_lamb_kernels()
    return d1_p12, sym4, l4_lamb, l4t, b1m1, sub_d0_cr, sub_d0, aa3_comb, delta_add


def triton_k_curl_sym4(
    u: Any, return_d1: bool = False, p: Any = None, out: Any = None, w: Any = None,
) -> Any:
    import torch

    k_dp, k_s4, _, _, _, _, _, _, _ = get_triton_dec_kernels()
    nx, ny, nz = int(u.shape[1]), int(u.shape[2]), int(u.shape[3])
    grid, bk = _grid_and_bk(nx, ny, nz)
    p_buf = p if p is not None else torch.empty_like(u)
    o_buf = out if out is not None else torch.empty_like(u)
    w_buf = (w if w is not None else torch.empty_like(u)) if return_d1 else p_buf
    k_dp[grid](u.contiguous(), p_buf, w_buf, nx, ny, nz, WRITE_W=return_d1, BK=bk)
    k_s4[grid](p_buf, o_buf, nx, ny, nz, BK=bk)
    return (o_buf, w_buf) if return_d1 else o_buf


def triton_l4_lamb_and_adj(
    u: Any, ku: Any, h: float, star1: float, g_eff: float,
    gv: Any = None, out: Any = None, mu: Any = None, mo_out: Any = None,
    params_gpu: Any = None, g_idx: int = 1,
) -> tuple[Any, Any]:
    import torch

    _, _, k_l4, k_l4t, _, _, _, _, _ = get_triton_dec_kernels()
    nx, ny, nz = int(u.shape[1]), int(u.shape[2]), int(u.shape[3])
    grid, bk = _grid_and_bk(nx, ny, nz)
    mu_buf = mu if mu is not None else u.mean(dim=(1, 2, 3)).contiguous()
    p_gpu = params_gpu if params_gpu is not None else torch.tensor([float(g_eff)], dtype=torch.float64, device=u.device)
    gi = int(g_idx) if params_gpu is not None else 0
    gv_buf = gv if gv is not None else torch.empty_like(u)
    o_buf = out if out is not None else torch.empty_like(u)
    k_l4[grid](u.contiguous(), ku.contiguous(), gv_buf, mu_buf, p_gpu, gi, 1.0 / h, 1.0 / (h * star1), 1e-30, nx, ny, nz, BK=bk)
    k_l4t[grid](gv_buf, o_buf, 0.0625 * h, nx, ny, nz, BK=bk)
    mo = torch.mean(o_buf, dim=(1, 2, 3), out=mo_out) if mo_out is not None else o_buf.mean(dim=(1, 2, 3)).contiguous()
    return o_buf, mo


def triton_b1_m1(u: Any, star1: float, rhs: Any = None) -> Any:
    import torch

    _, _, _, _, k_b1, _, _, _, _ = get_triton_dec_kernels()
    nx, ny, nz = int(u.shape[1]), int(u.shape[2]), int(u.shape[3])
    grid, bk = _grid_and_bk(nx, ny, nz)
    r_buf = rhs if rhs is not None else torch.empty((nx, ny, nz), dtype=u.dtype, device=u.device)
    k_b1[grid](u.contiguous(), r_buf, float(star1), float(star1), float(star1), nx, ny, nz, BK=bk)
    return r_buf


def triton_sub_d0_cand_res(
    out: Any, phi: Any, u: Any, u_next: Any, mean_out: Any, dt: float,
    cand: Any = None, res: Any = None, params_gpu: Any = None, dt_idx: int = 0,
) -> tuple[Any, Any]:
    import torch

    _, _, _, _, _, k_sub, _, _, _ = get_triton_dec_kernels()
    nx, ny, nz = int(u.shape[1]), int(u.shape[2]), int(u.shape[3])
    grid, bk = _grid_and_bk(nx, ny, nz)
    p_gpu = params_gpu if params_gpu is not None else torch.tensor([float(dt)], dtype=torch.float64, device=u.device)
    di = int(dt_idx) if params_gpu is not None else 0
    c_buf = cand if cand is not None else torch.empty_like(u)
    r_buf = res if res is not None else torch.empty_like(u)
    k_sub[grid](out.contiguous(), phi.contiguous(), u.contiguous(), u_next.contiguous(), c_buf, r_buf, mean_out.contiguous(), p_gpu, di, nx, ny, nz, BK=bk)
    return c_buf, r_buf


def triton_sub_d0(u: Any, phi: Any, out: Any = None) -> Any:
    import torch

    _, _, _, _, _, _, k_sd0, _, _ = get_triton_dec_kernels()
    nx, ny, nz = int(u.shape[1]), int(u.shape[2]), int(u.shape[3])
    grid, bk = _grid_and_bk(nx, ny, nz)
    o_buf = out if out is not None else torch.empty_like(u)
    k_sd0[grid](u.contiguous(), phi.contiguous(), o_buf, nx, ny, nz, BK=bk)
    return o_buf


def triton_aa3_combine(cand: Any, g_list: list[Any], w4: Any, out: Any) -> Any:
    import triton

    _, _, _, _, _, _, _, k_aa3, _ = get_triton_dec_kernels()
    n_elem = int(cand.numel())
    g0 = g_list[0] if len(g_list) >= 1 else cand
    g1 = g_list[1] if len(g_list) >= 2 else cand
    g2 = g_list[2] if len(g_list) >= 3 else cand
    k_aa3[(triton.cdiv(n_elem, 256),)](cand.contiguous(), g0.contiguous(), g1.contiguous(), g2.contiguous(), w4.contiguous(), out, n_elem, BK=256)
    return out


def triton_delta_add_f32_to_f64(u64: Any, u_cay32: Any) -> Any:
    """Zero-clone delta update `u64 += (u_cay32 - u64.to(f32)).to(f64)` in 1 pass."""
    import triton

    _, _, _, _, _, _, _, _, k_da = get_triton_dec_kernels()
    n_elem = int(u64.numel())
    k_da[(triton.cdiv(n_elem, 256),)](u64, u_cay32.contiguous(), n_elem, BK=256)
    return u64
