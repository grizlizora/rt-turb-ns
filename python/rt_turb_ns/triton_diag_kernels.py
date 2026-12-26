"""Native-Dtype Deterministic Triton FRG Diagnostics (`<= 1.0 MB` temp VRAM):
Native-dtype stencil ALU (`* inv6`, hoisted `star1`, single-load `d2a`) + FP64 pencil sums."""

from __future__ import annotations

import functools
from typing import Any


@functools.lru_cache(maxsize=1)
def get_diag_kernel() -> Any:
    """Compile and cache the 1-pass per-(i,j)-pencil native-dtype diagnostic kernel."""
    import triton
    import triton.language as tl

    @triton.jit # type: ignore[untyped-decorator]
    def _frg_diag_reduce(u_p, sum_p, max_p, star1: tl.float64, nx, ny, nz, BK: tl.constexpr): # type: ignore[no-untyped-def]
        dt = u_p.dtype.element_ty
        ij = tl.program_id(0)
        i, j = ij // ny, ij % ny
        im, ip = tl.where(i == 0, nx - 1, i - 1), tl.where(i + 1 == nx, 0, i + 1)
        ip2 = tl.where(ip + 1 == nx, 0, ip + 1)
        jm, jp = tl.where(j == 0, ny - 1, j - 1), tl.where(j + 1 == ny, 0, j + 1)
        jp2 = tl.where(jp + 1 == ny, 0, jp + 1)
        nv, r = nx * ny * nz, (i * ny + j) * nz
        r_im, r_ip, r_ip2 = (im * ny + j) * nz, (ip * ny + j) * nz, (ip2 * ny + j) * nz
        r_jm, r_jp, r_jp2 = (i * ny + jm) * nz, (i * ny + jp) * nz, (i * ny + jp2) * nz
        r_ip_jm, r_ip_jp = (ip * ny + jm) * nz, (ip * ny + jp) * nz
        r_im_jm, r_im_jp = (im * ny + jm) * nz, (im * ny + jp) * nz
        z64, z = tl.full([], 0.0, tl.float64), tl.full([], 0.0, dt)
        c125, inv6, two = tl.full([], 0.125, dt), tl.full([], 1.0 / 6.0, dt), tl.full([], 2.0, dt)
        s_u2, s_h, s_w2, s_d1, s_d2, s_lt = z64, z64, z64, z64, z64, z64
        m_div, m_u = z, z

        for k0 in range(0, nz, BK):
            k = k0 + tl.arange(0, BK)
            m = k < nz
            km, kp = tl.where(k == 0, nz - 1, k - 1), tl.where(k + 1 == nz, 0, k + 1)
            kp2 = tl.where(kp + 1 == nz, 0, kp + 1)
            u0 = tl.load(u_p + r + k, mask=m, other=0.0)
            u1 = tl.load(u_p + nv + r + k, mask=m, other=0.0)
            u2 = tl.load(u_p + 2 * nv + r + k, mask=m, other=0.0)
            u0_im, u0_ip = tl.load(u_p + r_im + k, mask=m, other=0.0), tl.load(u_p + r_ip + k, mask=m, other=0.0)
            u0_jm, u0_jp = tl.load(u_p + r_jm + k, mask=m, other=0.0), tl.load(u_p + r_jp + k, mask=m, other=0.0)
            u0_km, u0_kp = tl.load(u_p + r + km, mask=m, other=0.0), tl.load(u_p + r + kp, mask=m, other=0.0)
            u1_im, u1_ip = tl.load(u_p + nv + r_im + k, mask=m, other=0.0), tl.load(u_p + nv + r_ip + k, mask=m, other=0.0)
            u1_jm, u1_jp = tl.load(u_p + nv + r_jm + k, mask=m, other=0.0), tl.load(u_p + nv + r_jp + k, mask=m, other=0.0)
            u1_km, u1_kp = tl.load(u_p + nv + r + km, mask=m, other=0.0), tl.load(u_p + nv + r + kp, mask=m, other=0.0)
            u2_im, u2_ip = tl.load(u_p + 2 * nv + r_im + k, mask=m, other=0.0), tl.load(u_p + 2 * nv + r_ip + k, mask=m, other=0.0)
            u2_jm, u2_jp = tl.load(u_p + 2 * nv + r_jm + k, mask=m, other=0.0), tl.load(u_p + 2 * nv + r_jp + k, mask=m, other=0.0)
            u2_km, u2_kp = tl.load(u_p + 2 * nv + r + km, mask=m, other=0.0), tl.load(u_p + 2 * nv + r + kp, mask=m, other=0.0)

            s_u2 += tl.sum(tl.where(m, u0 * u0 + u1 * u1 + u2 * u2, z), axis=0).to(tl.float64)
            m_u = tl.maximum(m_u, tl.max(tl.where(m, tl.maximum(tl.abs(u0), tl.maximum(tl.abs(u1), tl.abs(u2))), z), axis=0))
            m_div = tl.maximum(m_div, tl.max(tl.where(m, tl.abs((u0_im - u0) + (u1_jm - u1) + (u2_km - u2)), z), axis=0))
            w0, w1, w2 = u1 + u2_jp - u1_kp - u2, u2 + u0_kp - u2_ip - u0, u0 + u1_ip - u0_jp - u1
            s_w2 += tl.sum(tl.where(m, w0 * w0 + w1 * w1 + w2 * w2, z), axis=0).to(tl.float64)

            s4_0 = two * u0 - (u0_im + u0_ip + u0_jm + u0_jp + u0_km + u0_kp) * inv6
            s4_1 = two * u1 - (u1_im + u1_ip + u1_jm + u1_jp + u1_km + u1_kp) * inv6
            s4_2 = two * u2 - (u2_im + u2_ip + u2_jm + u2_jp + u2_km + u2_kp) * inv6
            p0 = c125 * (
                u1_km - u1_kp + tl.load(u_p + nv + r_jm + km, mask=m, other=0.0) - tl.load(u_p + nv + r_jm + kp, mask=m, other=0.0)
                + tl.load(u_p + nv + r_ip + km, mask=m, other=0.0) - tl.load(u_p + nv + r_ip + kp, mask=m, other=0.0)
                + tl.load(u_p + nv + r_ip_jm + km, mask=m, other=0.0) - tl.load(u_p + nv + r_ip_jm + kp, mask=m, other=0.0)
                + u2_jp - u2_jm + tl.load(u_p + 2 * nv + r_jp + km, mask=m, other=0.0) - tl.load(u_p + 2 * nv + r_jm + km, mask=m, other=0.0)
                + tl.load(u_p + 2 * nv + r_ip_jp + k, mask=m, other=0.0) - tl.load(u_p + 2 * nv + r_ip_jm + k, mask=m, other=0.0)
                + tl.load(u_p + 2 * nv + r_ip_jp + km, mask=m, other=0.0) - tl.load(u_p + 2 * nv + r_ip_jm + km, mask=m, other=0.0)
            )
            p1 = c125 * (
                u2_im - u2_ip + tl.load(u_p + 2 * nv + r_im + km, mask=m, other=0.0) - tl.load(u_p + 2 * nv + r_ip + km, mask=m, other=0.0)
                + tl.load(u_p + 2 * nv + r_im_jp + k, mask=m, other=0.0) - tl.load(u_p + 2 * nv + r_ip_jp + k, mask=m, other=0.0)
                + tl.load(u_p + 2 * nv + r_im_jp + km, mask=m, other=0.0) - tl.load(u_p + 2 * nv + r_ip_jp + km, mask=m, other=0.0)
                + u0_kp - u0_km + tl.load(u_p + r_jp + kp, mask=m, other=0.0) - tl.load(u_p + r_jp + km, mask=m, other=0.0)
                + tl.load(u_p + r_im + kp, mask=m, other=0.0) - tl.load(u_p + r_im + km, mask=m, other=0.0)
                + tl.load(u_p + r_im_jp + kp, mask=m, other=0.0) - tl.load(u_p + r_im_jp + km, mask=m, other=0.0)
            )
            p2 = c125 * (
                u0_jm - u0_jp + tl.load(u_p + r_jm + kp, mask=m, other=0.0) - tl.load(u_p + r_jp + kp, mask=m, other=0.0)
                + tl.load(u_p + r_im_jm + k, mask=m, other=0.0) - tl.load(u_p + r_im_jp + k, mask=m, other=0.0)
                + tl.load(u_p + r_im_jm + kp, mask=m, other=0.0) - tl.load(u_p + r_im_jp + kp, mask=m, other=0.0)
                + u1_ip - u1_im + tl.load(u_p + nv + r_ip + kp, mask=m, other=0.0) - tl.load(u_p + nv + r_im + kp, mask=m, other=0.0)
                + tl.load(u_p + nv + r_ip_jm + k, mask=m, other=0.0) - tl.load(u_p + nv + r_im_jm + k, mask=m, other=0.0)
                + tl.load(u_p + nv + r_ip_jm + kp, mask=m, other=0.0) - tl.load(u_p + nv + r_im_jm + kp, mask=m, other=0.0)
            )
            s_h += tl.sum(tl.where(m, s4_0 * p0 + s4_1 * p1 + s4_2 * p2, z), axis=0).to(tl.float64)

            d1v = (
                (u0_ip - u0) * (u0_ip - u0) + (u0_jp - u0) * (u0_jp - u0) + (u0_kp - u0) * (u0_kp - u0)
                + (u1_ip - u1) * (u1_ip - u1) + (u1_jp - u1) * (u1_jp - u1) + (u1_kp - u1) * (u1_kp - u1)
                + (u2_ip - u2) * (u2_ip - u2) + (u2_jp - u2) * (u2_jp - u2) + (u2_kp - u2) * (u2_kp - u2)
            )
            s_d1 += tl.sum(tl.where(m, d1v, z), axis=0).to(tl.float64)
            for a in tl.static_range(3):
                ba = a * nv
                c000 = tl.load(u_p + ba + r + k, mask=m, other=0.0)
                c100, c010 = tl.load(u_p + ba + r_ip + k, mask=m, other=0.0), tl.load(u_p + ba + r_jp + k, mask=m, other=0.0)
                c001, c110 = tl.load(u_p + ba + r + kp, mask=m, other=0.0), tl.load(u_p + ba + r_ip_jp + k, mask=m, other=0.0)
                c101, c011 = tl.load(u_p + ba + r_ip + kp, mask=m, other=0.0), tl.load(u_p + ba + r_jp + kp, mask=m, other=0.0)
                c111 = tl.load(u_p + ba + r_ip_jp + kp, mask=m, other=0.0)
                cb = c125 * (c000 + c100 + c010 + c001 + c110 + c101 + c011 + c111)
                var8 = c125 * (
                    (c000 - cb) * (c000 - cb) + (c100 - cb) * (c100 - cb) + (c010 - cb) * (c010 - cb) + (c001 - cb) * (c001 - cb)
                    + (c110 - cb) * (c110 - cb) + (c101 - cb) * (c101 - cb) + (c011 - cb) * (c011 - cb) + (c111 - cb) * (c111 - cb)
                )
                s_lt += tl.sum(tl.where(m, var8, z), axis=0).to(tl.float64)
                dx2 = tl.load(u_p + ba + r_ip2 + k, mask=m, other=0.0) - c000
                dy2 = tl.load(u_p + ba + r_jp2 + k, mask=m, other=0.0) - c000
                dz2 = tl.load(u_p + ba + r + kp2, mask=m, other=0.0) - c000
                s_d2 += tl.sum(tl.where(m, dx2 * dx2 + dy2 * dy2 + dz2 * dz2, z), axis=0).to(tl.float64)

        tl.store(sum_p + ij * 6 + 0, s_u2); tl.store(sum_p + ij * 6 + 1, s_h)
        tl.store(sum_p + ij * 6 + 2, s_w2); tl.store(sum_p + ij * 6 + 3, s_d1)
        tl.store(sum_p + ij * 6 + 4, s_d2); tl.store(sum_p + ij * 6 + 5, s_lt)
        tl.store(max_p + ij * 2 + 0, m_div.to(tl.float64) * star1)
        tl.store(max_p + ij * 2 + 1, m_u.to(tl.float64))

    return _frg_diag_reduce


def launch_frg_diag_reduce(u: Any, star1: float, sum_buf: Any, max_buf: Any) -> None:
    nx, ny, nz = int(u.shape[1]), int(u.shape[2]), int(u.shape[3])
    get_diag_kernel()[(nx * ny,)](u.contiguous(), sum_buf, max_buf, float(star1), nx, ny, nz, BK=64)


def triton_frg_diagnostics(
    u: Any, h: float, star1: float, star2: float, sum_buf: Any = None, max_buf: Any = None,
) -> tuple[Any, Any, Any, Any, Any, Any, Any, Any]:
    """Return 8 0-D FP64 GPU scalars `(E, H, Z, div_inf, d1s, d2s, l_tr, u_inf)` in 1 kernel."""
    import torch

    nx, ny, nz = int(u.shape[1]), int(u.shape[2]), int(u.shape[3])
    sbuf = sum_buf if sum_buf is not None else torch.empty((nx * ny, 6), dtype=torch.float64, device=u.device)
    mbuf = max_buf if max_buf is not None else torch.empty((nx * ny, 2), dtype=torch.float64, device=u.device)
    launch_frg_diag_reduce(u, star1, sbuf, mbuf)
    tot, mx = sbuf.sum(dim=0), mbuf.max(dim=0).values
    inv_l = 1.0 / (h * h * float(nx * ny * nz))
    return 0.5 * star1 * tot[0], tot[1], 0.5 * star2 * tot[2], mx[0], tot[3], tot[4], tot[5] * inv_l, mx[1]
