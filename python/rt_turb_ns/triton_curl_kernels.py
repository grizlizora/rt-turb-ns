"""Cached 2D-Grid FP64-Exact Triton Curl Kernels (`_d1_p12`, `_sym4`)."""

from __future__ import annotations

from typing import Any


def get_curl_kernels() -> tuple[Any, Any]:
    """Build fused 2D-grid `_d1_p12` (telescoped P12(d1(u))) and exact `/ 6.0` `_sym4` kernels."""
    import triton
    import triton.language as tl

    @triton.jit # type: ignore[untyped-decorator]
    def _d1_p12(u_p, p_p, w_p, nx, ny, nz, WRITE_W: tl.constexpr, BK: tl.constexpr): # type: ignore[no-untyped-def]
        dt = u_p.dtype.element_ty
        ij = tl.program_id(0)
        i, j = ij // ny, ij % ny
        k = tl.program_id(1) * BK + tl.arange(0, BK)
        m = k < nz
        im, ip = tl.where(i == 0, nx - 1, i - 1), tl.where(i + 1 == nx, 0, i + 1)
        jm, jp = tl.where(j == 0, ny - 1, j - 1), tl.where(j + 1 == ny, 0, j + 1)
        km, kp = tl.where(k == 0, nz - 1, k - 1), tl.where(k + 1 == nz, 0, k + 1)
        nv, c125 = nx * ny * nz, tl.full([], 0.125, dt)
        r = (i * ny + j) * nz
        r_ip, r_im = (ip * ny + j) * nz, (im * ny + j) * nz
        r_jp, r_jm = (i * ny + jp) * nz, (i * ny + jm) * nz
        p0 = (
            tl.load(u_p + nv + r + km, mask=m, other=0.0) - tl.load(u_p + nv + r + kp, mask=m, other=0.0)
            + tl.load(u_p + nv + r_jm + km, mask=m, other=0.0) - tl.load(u_p + nv + r_jm + kp, mask=m, other=0.0)
            + tl.load(u_p + nv + r_ip + km, mask=m, other=0.0) - tl.load(u_p + nv + r_ip + kp, mask=m, other=0.0)
            + tl.load(u_p + nv + (ip * ny + jm) * nz + km, mask=m, other=0.0) - tl.load(u_p + nv + (ip * ny + jm) * nz + kp, mask=m, other=0.0)
            + tl.load(u_p + 2 * nv + r_jp + k, mask=m, other=0.0) - tl.load(u_p + 2 * nv + r_jm + k, mask=m, other=0.0)
            + tl.load(u_p + 2 * nv + r_jp + km, mask=m, other=0.0) - tl.load(u_p + 2 * nv + r_jm + km, mask=m, other=0.0)
            + tl.load(u_p + 2 * nv + (ip * ny + jp) * nz + k, mask=m, other=0.0) - tl.load(u_p + 2 * nv + (ip * ny + jm) * nz + k, mask=m, other=0.0)
            + tl.load(u_p + 2 * nv + (ip * ny + jp) * nz + km, mask=m, other=0.0) - tl.load(u_p + 2 * nv + (ip * ny + jm) * nz + km, mask=m, other=0.0)
        )
        p1 = (
            tl.load(u_p + 2 * nv + r_im + k, mask=m, other=0.0) - tl.load(u_p + 2 * nv + r_ip + k, mask=m, other=0.0)
            + tl.load(u_p + 2 * nv + r_im + km, mask=m, other=0.0) - tl.load(u_p + 2 * nv + r_ip + km, mask=m, other=0.0)
            + tl.load(u_p + 2 * nv + (im * ny + jp) * nz + k, mask=m, other=0.0) - tl.load(u_p + 2 * nv + (ip * ny + jp) * nz + k, mask=m, other=0.0)
            + tl.load(u_p + 2 * nv + (im * ny + jp) * nz + km, mask=m, other=0.0) - tl.load(u_p + 2 * nv + (ip * ny + jp) * nz + km, mask=m, other=0.0)
            + tl.load(u_p + r + kp, mask=m, other=0.0) - tl.load(u_p + r + km, mask=m, other=0.0)
            + tl.load(u_p + r_jp + kp, mask=m, other=0.0) - tl.load(u_p + r_jp + km, mask=m, other=0.0)
            + tl.load(u_p + r_im + kp, mask=m, other=0.0) - tl.load(u_p + r_im + km, mask=m, other=0.0)
            + tl.load(u_p + (im * ny + jp) * nz + kp, mask=m, other=0.0) - tl.load(u_p + (im * ny + jp) * nz + km, mask=m, other=0.0)
        )
        p2 = (
            tl.load(u_p + r_jm + k, mask=m, other=0.0) - tl.load(u_p + r_jp + k, mask=m, other=0.0)
            + tl.load(u_p + r_jm + kp, mask=m, other=0.0) - tl.load(u_p + r_jp + kp, mask=m, other=0.0)
            + tl.load(u_p + (im * ny + jm) * nz + k, mask=m, other=0.0) - tl.load(u_p + (im * ny + jp) * nz + k, mask=m, other=0.0)
            + tl.load(u_p + (im * ny + jm) * nz + kp, mask=m, other=0.0) - tl.load(u_p + (im * ny + jp) * nz + kp, mask=m, other=0.0)
            + tl.load(u_p + nv + r_ip + k, mask=m, other=0.0) - tl.load(u_p + nv + r_im + k, mask=m, other=0.0)
            + tl.load(u_p + nv + r_ip + kp, mask=m, other=0.0) - tl.load(u_p + nv + r_im + kp, mask=m, other=0.0)
            + tl.load(u_p + nv + (ip * ny + jm) * nz + k, mask=m, other=0.0) - tl.load(u_p + nv + (im * ny + jm) * nz + k, mask=m, other=0.0)
            + tl.load(u_p + nv + (ip * ny + jm) * nz + kp, mask=m, other=0.0) - tl.load(u_p + nv + (im * ny + jm) * nz + kp, mask=m, other=0.0)
        )
        tl.store(p_p + r + k, c125 * p0, mask=m)
        tl.store(p_p + nv + r + k, c125 * p1, mask=m)
        tl.store(p_p + 2 * nv + r + k, c125 * p2, mask=m)
        if WRITE_W:
            u0, u1, u2 = tl.load(u_p + r + k, mask=m, other=0.0), tl.load(u_p + nv + r + k, mask=m, other=0.0), tl.load(u_p + 2 * nv + r + k, mask=m, other=0.0)
            tl.store(w_p + r + k, u1 + tl.load(u_p + 2 * nv + r_jp + k, mask=m, other=0.0) - tl.load(u_p + nv + r + kp, mask=m, other=0.0) - u2, mask=m)
            tl.store(w_p + nv + r + k, u2 + tl.load(u_p + r + kp, mask=m, other=0.0) - tl.load(u_p + 2 * nv + r_ip + k, mask=m, other=0.0) - u0, mask=m)
            tl.store(w_p + 2 * nv + r + k, u0 + tl.load(u_p + nv + r_ip + k, mask=m, other=0.0) - tl.load(u_p + r_jp + k, mask=m, other=0.0) - u1, mask=m)

    @triton.jit # type: ignore[untyped-decorator]
    def _sym4(p_p, o_p, nx, ny, nz, BK: tl.constexpr): # type: ignore[no-untyped-def]
        dt = p_p.dtype.element_ty
        ij = tl.program_id(0)
        i, j = ij // ny, ij % ny
        k = tl.program_id(1) * BK + tl.arange(0, BK)
        m = k < nz
        im, ip = tl.where(i == 0, nx - 1, i - 1), tl.where(i + 1 == nx, 0, i + 1)
        jm, jp = tl.where(j == 0, ny - 1, j - 1), tl.where(j + 1 == ny, 0, j + 1)
        km, kp = tl.where(k == 0, nz - 1, k - 1), tl.where(k + 1 == nz, 0, k + 1)
        nv, r, six = nx * ny * nz, (i * ny + j) * nz, tl.full([], 6.0, dt)
        r_im, r_ip, r_jm, r_jp = (im * ny + j) * nz, (ip * ny + j) * nz, (i * ny + jm) * nz, (i * ny + jp) * nz
        for a in tl.static_range(3):
            b = a * nv
            v0 = tl.load(p_p + b + r + k, mask=m, other=0.0)
            nb = (
                tl.load(p_p + b + r_im + k, mask=m, other=0.0) + tl.load(p_p + b + r_ip + k, mask=m, other=0.0)
                + tl.load(p_p + b + r_jm + k, mask=m, other=0.0) + tl.load(p_p + b + r_jp + k, mask=m, other=0.0)
                + tl.load(p_p + b + r + km, mask=m, other=0.0) + tl.load(p_p + b + r + kp, mask=m, other=0.0)
            )
            tl.store(o_p + b + r + k, v0 + (six * v0 - nb) / six, mask=m)

    return _d1_p12, _sym4
