"""Mixed-Mode Deterministic `_div_e_cast_f64` Kernel:
Computes bit-exact FP64 `div_inf`, `E`, `u_inf` in 1 read while casting `u64 -> u32` into L2-warm `ws.s0`."""

from __future__ import annotations

import functools
from typing import Any

from rt_turb_ns.triton_diag_kernels import launch_frg_diag_reduce


@functools.lru_cache(maxsize=1)
def get_mixed_diag_kernel() -> Any:
    """Compile and cache the 1-pass FP64 `div_inf`/energy + FP32 cast pencil kernel."""
    import triton
    import triton.language as tl

    @triton.jit # type: ignore[untyped-decorator]
    def _div_e_cast_f64(u64_p, u32_p, s_e_p, max_p, star1: tl.float64, nx, ny, nz, BK: tl.constexpr): # type: ignore[no-untyped-def]
        ij = tl.program_id(0)
        i, j = ij // ny, ij % ny
        im, jm = tl.where(i == 0, nx - 1, i - 1), tl.where(j == 0, ny - 1, j - 1)
        nv, r = nx * ny * nz, (i * ny + j) * nz
        r_im, r_jm = (im * ny + j) * nz, (i * ny + jm) * nz
        z64 = tl.full([], 0.0, tl.float64)
        s_e, m_div, m_u = z64, z64, z64

        for k0 in range(0, nz, BK):
            k = k0 + tl.arange(0, BK)
            m = k < nz
            km = tl.where(k == 0, nz - 1, k - 1)
            u0 = tl.load(u64_p + r + k, mask=m, other=0.0)
            u1 = tl.load(u64_p + nv + r + k, mask=m, other=0.0)
            u2 = tl.load(u64_p + 2 * nv + r + k, mask=m, other=0.0)
            tl.store(u32_p + r + k, u0.to(tl.float32), mask=m)
            tl.store(u32_p + nv + r + k, u1.to(tl.float32), mask=m)
            tl.store(u32_p + 2 * nv + r + k, u2.to(tl.float32), mask=m)
            u0_im = tl.load(u64_p + r_im + k, mask=m, other=0.0)
            u1_jm = tl.load(u64_p + nv + r_jm + k, mask=m, other=0.0)
            u2_km = tl.load(u64_p + 2 * nv + r + km, mask=m, other=0.0)
            s_e += tl.sum(tl.where(m, u0 * u0 + u1 * u1 + u2 * u2, z64), axis=0)
            m_u = tl.maximum(m_u, tl.max(tl.where(m, tl.maximum(tl.abs(u0), tl.maximum(tl.abs(u1), tl.abs(u2))), z64), axis=0))
            m_div = tl.maximum(m_div, tl.max(tl.where(m, tl.abs((u0_im - u0) + (u1_jm - u1) + (u2_km - u2)), z64), axis=0))

        tl.store(s_e_p + ij, s_e)
        tl.store(max_p + ij * 2 + 0, m_div * star1)
        tl.store(max_p + ij * 2 + 1, m_u)

    return _div_e_cast_f64


def launch_mixed_diag_reduce(u64: Any, u32_buf: Any, star1: float, sbuf: Any, mbuf: Any, ebuf: Any, mbuf64: Any) -> None:
    nx, ny, nz = int(u64.shape[1]), int(u64.shape[2]), int(u64.shape[3])
    get_mixed_diag_kernel()[(nx * ny,)](u64.contiguous(), u32_buf, ebuf, mbuf64, float(star1), nx, ny, nz, BK=64)
    launch_frg_diag_reduce(u32_buf, star1, sbuf, mbuf)


def triton_mixed_frg_diagnostics(
    u64: Any, u32_buf: Any, h: float, star1: float, star2: float, sbuf: Any, mbuf: Any, ebuf: Any = None, mbuf64: Any = None,
) -> tuple[Any, Any, Any, Any, Any, Any, Any, Any]:
    """Bit-exact FP64 `(E, div_inf, u_inf)` + L2-warm FP32 `(H, Z, d1s, d2s, l_tr)` with 0 syncs."""
    import torch

    nx, ny, nz = int(u64.shape[1]), int(u64.shape[2]), int(u64.shape[3])
    eb = ebuf if ebuf is not None else torch.empty((nx * ny,), dtype=torch.float64, device=u64.device)
    m64 = mbuf64 if mbuf64 is not None else torch.empty((nx * ny, 2), dtype=torch.float64, device=u64.device)
    launch_mixed_diag_reduce(u64, u32_buf, star1, sbuf, mbuf, eb, m64)
    tot, mx64 = sbuf.sum(dim=0), m64.max(dim=0).values
    inv_l = 1.0 / (h * h * float(nx * ny * nz))
    return 0.5 * star1 * eb.sum(), tot[1], 0.5 * star2 * tot[2], mx64[0], tot[3], tot[4], tot[5] * inv_l, mx64[1]
