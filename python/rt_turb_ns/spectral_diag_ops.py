"""Exact Parseval FRG Diagnostics for Non-Triton GPUs (MPS, XPU, DirectML, CPU):
Computes exact (E, H, Z, div_inf, d1s, d2s, l_tr, u_inf) from `u_hat` via 1D separable tables."""

from __future__ import annotations

import math
from typing import Any

from rt_turb_ns.gpu_dec_ops import gpu_b1_m1


def build_diag_1d_tables(n: int, device: Any, dtype: Any) -> dict[str, Any]:
    """Build tiny O(N) 1D Fourier symbol tables for exact Parseval DEC diagnostics."""
    import torch

    with torch.no_grad():
        kf = torch.arange(n, device=device, dtype=dtype)
        kh = torch.arange(n // 2 + 1, device=device, dtype=dtype)
        th_f, th_h = (math.tau / n) * kf, (math.tau / n) * kh
        wz = torch.full((n // 2 + 1,), 2.0, device=device, dtype=dtype)
        wz[0] = 1.0
        if n % 2 == 0:
            wz[-1] = 1.0
        ep_f, ep_h = torch.complex(torch.cos(th_f), torch.sin(th_f)), torch.complex(torch.cos(th_h), torch.sin(th_h))
        em_f, em_h = torch.conj(ep_f), torch.conj(ep_h)
        return {
            "n": n, "wz": wz,
            "s1_f": 4.0 * torch.sin(0.5 * th_f).pow(2), "s1_h": 4.0 * torch.sin(0.5 * th_h).pow(2),
            "s2_f": 4.0 * torch.sin(th_f).pow(2), "s2_h": 4.0 * torch.sin(th_h).pow(2),
            "c2_f": torch.cos(0.5 * th_f).pow(2), "c2_h": torch.cos(0.5 * th_h).pow(2),
            "gf": ep_f - 1.0, "gh": ep_h - 1.0,
            "pf_p": 0.5 * (1.0 + ep_f), "ph_p": 0.5 * (1.0 + ep_h),
            "pf_m": 0.5 * (1.0 + em_f), "ph_m": 0.5 * (1.0 + em_h),
        }


def spectral_frg_diagnostics(
    u: Any, u_hat: Any, h: float, star1: float, star2: float, tables: dict[str, Any],
) -> tuple[Any, Any, Any, Any, Any, Any, Any, Any]:
    """Exact Parseval FRG diagnostics matching spatial DEC operators to machine precision."""
    n = int(tables["n"])
    inv_n3 = 1.0 / float(n**3)
    wz = tables["wz"][None, None, :]
    uh0, uh1, uh2 = u_hat[0], u_hat[1], u_hat[2]
    p_u2 = (uh0.real * uh0.real + uh0.imag * uh0.imag) + (uh1.real * uh1.real + uh1.imag * uh1.imag) + (uh2.real * uh2.real + uh2.imag * uh2.imag)
    wp = wz * p_u2

    m1 = tables["s1_f"][:, None, None] + tables["s1_f"][None, :, None] + tables["s1_h"][None, None, :]
    m2 = tables["s2_f"][:, None, None] + tables["s2_f"][None, :, None] + tables["s2_h"][None, None, :]
    c2 = tables["c2_f"][:, None, None] * tables["c2_f"][None, :, None] * tables["c2_h"][None, None, :]

    sum_u2 = wp.sum() * inv_n3
    d1s = (wp * m1).sum() * inv_n3
    d2s = (wp * m2).sum() * inv_n3
    l_tr = (wp * (1.0 - c2).clamp(min=0.0)).sum() * (inv_n3 * inv_n3 / (h * h))

    gx, gy, gz = tables["gf"][:, None, None], tables["gf"][None, :, None], tables["gh"][None, None, :]
    wh0 = gy * uh2 - gz * uh1
    wh1 = gz * uh0 - gx * uh2
    wh2 = gx * uh1 - gy * uh0
    p_w2 = (wh0.real * wh0.real + wh0.imag * wh0.imag) + (wh1.real * wh1.real + wh1.imag * wh1.imag) + (wh2.real * wh2.real + wh2.imag * wh2.imag)
    sum_w2 = (wz * p_w2).sum() * inv_n3

    p12_0 = tables["pf_p"][:, None, None] * tables["pf_m"][None, :, None] * tables["ph_m"][None, None, :] * wh0
    p12_1 = tables["pf_m"][:, None, None] * tables["pf_p"][None, :, None] * tables["ph_m"][None, None, :] * wh1
    p12_2 = tables["pf_m"][:, None, None] * tables["pf_m"][None, :, None] * tables["ph_p"][None, None, :] * wh2
    re_up = (
        (uh0.real * p12_0.real + uh0.imag * p12_0.imag)
        + (uh1.real * p12_1.real + uh1.imag * p12_1.imag)
        + (uh2.real * p12_2.real + uh2.imag * p12_2.imag)
    )
    helicity = (wz * (1.0 + m1 / 6.0) * re_up).sum() * inv_n3

    div_inf = gpu_b1_m1(u, star1, use_triton=False).abs().max()
    u_inf = u.abs().max()
    return 0.5 * star1 * sum_u2, helicity, 0.5 * star2 * sum_w2, div_inf, d1s, d2s, l_tr, u_inf
