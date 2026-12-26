"""Vectorized PyTorch + KBN DEC stencil operations (re-exporting Cramer AA(3) accelerators)."""

from __future__ import annotations

from typing import Any

import numpy as np

from rt_turb_ns.gpu_chaos_governor import aa3_cramer_gpu, aa3_cramer_ws_gpu
from rt_turb_ns.triton_dec_kernels import (
    triton_b1_m1,
    triton_k_curl_sym4,
    triton_l4_lamb_and_adj,
)

__all__ = [
    "_kbn_add", "aa3_cramer_gpu", "aa3_cramer_ws_gpu", "avg2h_gpu",
    "gpu_b1_m1", "gpu_d1", "gpu_k_curl_sym4", "gpu_lift4_beltrami_lamb",
]


def _kbn_add(s: Any, d: Any, c: Any) -> tuple[Any, Any]:
    import torch

    t = s + d
    return t, c + torch.where(s.abs() >= d.abs(), (s - t) + d, (d - t) + s)


def _kbn_cross_axis0(w: Any, u: Any) -> Any:
    import torch

    z0 = torch.zeros_like(u[0])
    s0, c0 = _kbn_add(w[1] * u[2], -(w[2] * u[1]), z0)
    s1, c1 = _kbn_add(w[2] * u[0], -(w[0] * u[2]), z0)
    s2, c2 = _kbn_add(w[0] * u[1], -(w[1] * u[0]), z0)
    return torch.stack([s0 + c0, s1 + c1, s2 + c2], dim=0)


def avg2h_gpu(t: Any) -> Any:
    import torch

    a = 0.125 * (t + torch.roll(t, -1, dims=1))
    a = a + torch.roll(a, -1, dims=2)
    return a + torch.roll(a, -1, dims=3)


def gpu_d1(u: Any) -> Any:
    import torch

    return torch.stack([
        u[1] + torch.roll(u[2], -1, dims=1) - torch.roll(u[1], -1, dims=2) - u[2],
        u[2] + torch.roll(u[0], -1, dims=2) - torch.roll(u[2], -1, dims=0) - u[0],
        u[0] + torch.roll(u[1], -1, dims=0) - torch.roll(u[0], -1, dims=1) - u[1],
    ], dim=0)


def gpu_b1_m1(u: Any, star1: float, use_triton: bool = False, rhs: Any = None) -> Any:
    import torch

    if use_triton and u.is_cuda:
        return triton_b1_m1(u, star1, rhs=rhs)
    val = star1 * ((torch.roll(u[0], 1, dims=0) - u[0]) + (torch.roll(u[1], 1, dims=1) - u[1]) + (torch.roll(u[2], 1, dims=2) - u[2]))
    if rhs is not None:
        rhs.copy_(val)
        return rhs
    return val


def gpu_k_curl_sym4(u: Any, use_triton: bool = False, return_d1: bool = False, p: Any = None, out: Any = None) -> Any:
    import torch

    if use_triton and u.is_cuda:
        return triton_k_curl_sym4(u, return_d1=return_d1, p=p, out=out)
    f = gpu_d1(u)
    p_buf = p if p is not None else torch.empty_like(f)
    for a in range(3):
        t = f[a]
        for ax in (2, 1, 0):
            t = t + torch.roll(t, -1 if ax == a else 1, dims=ax)
        p_buf[a] = 0.125 * t
    nb = torch.roll(p_buf, 1, dims=1) + torch.roll(p_buf, -1, dims=1) + torch.roll(p_buf, 1, dims=2) + torch.roll(p_buf, -1, dims=2) + torch.roll(p_buf, 1, dims=3) + torch.roll(p_buf, -1, dims=3)
    res = p_buf + (6.0 * p_buf - nb) / 6.0
    if out is not None:
        out.copy_(res)
        res = out
    return (res, f) if return_d1 else res


def gpu_lift4_beltrami_lamb(u: Any, ku: Any, h: float, star1: float, gate: float, use_triton: bool = False) -> Any:
    import torch

    g_eff = float(np.tanh(max(gate, 0.0)))
    if use_triton and u.is_cuda:
        out, mo = triton_l4_lamb_and_adj(u, ku, h, star1, g_eff)
        return out - mo.view(3, 1, 1, 1)
    inv_h = 1.0 / h
    u_s, w_s = (u - u.mean(dim=(1, 2, 3), keepdim=True)) * inv_h, ku * (inv_h / star1)
    uv, wv = torch.empty_like(u), torch.empty_like(u)
    for a in range(3):
        uv[a] = 0.0625 * (-torch.roll(u_s[a], 2, dims=a) + 9.0 * (torch.roll(u_s[a], 1, dims=a) + u_s[a]) - torch.roll(u_s[a], -1, dims=a))
        wv[a] = 0.0625 * (-torch.roll(w_s[a], 2, dims=a) + 9.0 * (torch.roll(w_s[a], 1, dims=a) + w_s[a]) - torch.roll(w_s[a], -1, dims=a))
    if u.dtype == torch.float32:
        s_uw, c_uw = _kbn_add(uv[0] * wv[0], uv[1] * wv[1], torch.zeros_like(uv[0]))
        s_uw, c_uw = _kbn_add(s_uw, uv[2] * wv[2], c_uw)
        uw = s_uw + c_uw
        chi = 1.0 - g_eff * (uw * uw) / ((uv * uv).sum(dim=0) * (wv * wv).sum(dim=0) + 1e-30)
        gv = -chi.unsqueeze(0) * _kbn_cross_axis0(wv, uv)
    else:
        uw = (uv * wv).sum(dim=0)
        chi = 1.0 - g_eff * (uw * uw) / ((uv * uv).sum(dim=0) * (wv * wv).sum(dim=0) + 1e-30)
        gv = -chi.unsqueeze(0) * torch.linalg.cross(wv, uv, dim=0)
    out, s = torch.empty_like(u), 0.0625 * h
    for a in range(3):
        out[a] = s * (-torch.roll(gv[a], 1, dims=a) + 9.0 * (gv[a] + torch.roll(gv[a], -1, dims=a)) - torch.roll(gv[a], -2, dims=a))
    return out - out.mean(dim=(1, 2, 3), keepdim=True)
