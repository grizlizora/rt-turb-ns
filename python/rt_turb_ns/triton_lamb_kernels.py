"""Cached 2D/1D FP64-Exact Triton Lamb, Projection, AA(3) & Delta Kernels."""

from __future__ import annotations

from typing import Any


def get_lamb_kernels() -> tuple[Any, Any, Any, Any, Any, Any, Any]:
    """Build fused Beltrami-Lamb, L4^T, B1*M1, Picard update, `_sub_d0`, `_aa3_combine`, & delta."""
    import triton
    import triton.language as tl

    @triton.jit # type: ignore[untyped-decorator]
    def _l4_lamb(u_p, ku_p, gv_p, mu_p, params_p, g_idx, inv_h: tl.float64, inv_hs1: tl.float64, eps: tl.float64, nx, ny, nz, BK: tl.constexpr): # type: ignore[no-untyped-def]
        dt = u_p.dtype.element_ty
        ij = tl.program_id(0)
        i, j = ij // ny, ij % ny
        k = tl.program_id(1) * BK + tl.arange(0, BK)
        m = k < nz
        im, ip = tl.where(i == 0, nx - 1, i - 1), tl.where(i + 1 == nx, 0, i + 1)
        im2 = tl.where(im == 0, nx - 1, im - 1)
        jm, jp = tl.where(j == 0, ny - 1, j - 1), tl.where(j + 1 == ny, 0, j + 1)
        jm2 = tl.where(jm == 0, ny - 1, jm - 1)
        km, kp = tl.where(k == 0, nz - 1, k - 1), tl.where(k + 1 == nz, 0, k + 1)
        km2 = tl.where(km == 0, nz - 1, km - 1)
        nv, r = nx * ny * nz, (i * ny + j) * nz
        r_im2, r_im, r_ip = (im2 * ny + j) * nz, (im * ny + j) * nz, (ip * ny + j) * nz
        r_jm2, r_jm, r_jp = (i * ny + jm2) * nz, (i * ny + jm) * nz, (i * ny + jp) * nz
        ih, g_eff = inv_h.to(dt), tl.load(params_p + g_idx).to(dt)
        su, sw = tl.full([], 0.0625, dt) * ih, tl.full([], 0.0625, dt) * inv_hs1.to(dt)
        nine, one = tl.full([], 9.0, dt), tl.full([], 1.0, dt)
        ux = su * (-tl.load(u_p + r_im2 + k, mask=m, other=0.0) + nine * (tl.load(u_p + r_im + k, mask=m, other=0.0) + tl.load(u_p + r + k, mask=m, other=0.0)) - tl.load(u_p + r_ip + k, mask=m, other=0.0)) - tl.load(mu_p + 0) * ih
        uy = su * (-tl.load(u_p + nv + r_jm2 + k, mask=m, other=0.0) + nine * (tl.load(u_p + nv + r_jm + k, mask=m, other=0.0) + tl.load(u_p + nv + r + k, mask=m, other=0.0)) - tl.load(u_p + nv + r_jp + k, mask=m, other=0.0)) - tl.load(mu_p + 1) * ih
        uz = su * (-tl.load(u_p + 2 * nv + r + km2, mask=m, other=0.0) + nine * (tl.load(u_p + 2 * nv + r + km, mask=m, other=0.0) + tl.load(u_p + 2 * nv + r + k, mask=m, other=0.0)) - tl.load(u_p + 2 * nv + r + kp, mask=m, other=0.0)) - tl.load(mu_p + 2) * ih
        wx = sw * (-tl.load(ku_p + r_im2 + k, mask=m, other=0.0) + nine * (tl.load(ku_p + r_im + k, mask=m, other=0.0) + tl.load(ku_p + r + k, mask=m, other=0.0)) - tl.load(ku_p + r_ip + k, mask=m, other=0.0))
        wy = sw * (-tl.load(ku_p + nv + r_jm2 + k, mask=m, other=0.0) + nine * (tl.load(ku_p + nv + r_jm + k, mask=m, other=0.0) + tl.load(ku_p + nv + r + k, mask=m, other=0.0)) - tl.load(ku_p + nv + r_jp + k, mask=m, other=0.0))
        wz = sw * (-tl.load(ku_p + 2 * nv + r + km2, mask=m, other=0.0) + nine * (tl.load(ku_p + 2 * nv + r + km, mask=m, other=0.0) + tl.load(ku_p + 2 * nv + r + k, mask=m, other=0.0)) - tl.load(ku_p + 2 * nv + r + kp, mask=m, other=0.0))
        uw = ux * wx + uy * wy + uz * wz
        chi = one - g_eff * (uw * uw) / ((ux * ux + uy * uy + uz * uz) * (wx * wx + wy * wy + wz * wz) + eps.to(dt))
        tl.store(gv_p + r + k, -chi * (wy * uz - wz * uy), mask=m)
        tl.store(gv_p + nv + r + k, -chi * (wz * ux - wx * uz), mask=m)
        tl.store(gv_p + 2 * nv + r + k, -chi * (wx * uy - wy * ux), mask=m)

    @triton.jit # type: ignore[untyped-decorator]
    def _l4t(gv_p, out_p, s_h: tl.float64, nx, ny, nz, BK: tl.constexpr): # type: ignore[no-untyped-def]
        dt = gv_p.dtype.element_ty
        ij = tl.program_id(0)
        i, j = ij // ny, ij % ny
        k = tl.program_id(1) * BK + tl.arange(0, BK)
        m = k < nz
        im, ip = tl.where(i == 0, nx - 1, i - 1), tl.where(i + 1 == nx, 0, i + 1)
        ip2 = tl.where(ip + 1 == nx, 0, ip + 1)
        jm, jp = tl.where(j == 0, ny - 1, j - 1), tl.where(j + 1 == ny, 0, j + 1)
        jp2 = tl.where(jp + 1 == ny, 0, jp + 1)
        km, kp = tl.where(k == 0, nz - 1, k - 1), tl.where(k + 1 == nz, 0, k + 1)
        kp2 = tl.where(kp + 1 == nz, 0, kp + 1)
        nv, sc, nine, r = nx * ny * nz, s_h.to(dt), tl.full([], 9.0, dt), (i * ny + j) * nz
        o0 = sc * (-tl.load(gv_p + (im * ny + j) * nz + k, mask=m, other=0.0) + nine * (tl.load(gv_p + r + k, mask=m, other=0.0) + tl.load(gv_p + (ip * ny + j) * nz + k, mask=m, other=0.0)) - tl.load(gv_p + (ip2 * ny + j) * nz + k, mask=m, other=0.0))
        o1 = sc * (-tl.load(gv_p + nv + (i * ny + jm) * nz + k, mask=m, other=0.0) + nine * (tl.load(gv_p + nv + r + k, mask=m, other=0.0) + tl.load(gv_p + nv + (i * ny + jp) * nz + k, mask=m, other=0.0)) - tl.load(gv_p + nv + (i * ny + jp2) * nz + k, mask=m, other=0.0))
        o2 = sc * (-tl.load(gv_p + 2 * nv + r + km, mask=m, other=0.0) + nine * (tl.load(gv_p + 2 * nv + r + k, mask=m, other=0.0) + tl.load(gv_p + 2 * nv + r + kp, mask=m, other=0.0)) - tl.load(gv_p + 2 * nv + r + kp2, mask=m, other=0.0))
        tl.store(out_p + r + k, o0, mask=m)
        tl.store(out_p + nv + r + k, o1, mask=m)
        tl.store(out_p + 2 * nv + r + k, o2, mask=m)

    @triton.jit # type: ignore[untyped-decorator]
    def _b1m1(u_p, rhs_p, s0: tl.float64, s1: tl.float64, s2: tl.float64, nx, ny, nz, BK: tl.constexpr): # type: ignore[no-untyped-def]
        dt = u_p.dtype.element_ty
        ij = tl.program_id(0)
        i, j = ij // ny, ij % ny
        k = tl.program_id(1) * BK + tl.arange(0, BK)
        m = k < nz
        im, jm, km = tl.where(i == 0, nx - 1, i - 1), tl.where(j == 0, ny - 1, j - 1), tl.where(k == 0, nz - 1, k - 1)
        nv, r = nx * ny * nz, (i * ny + j) * nz
        dx = s0.to(dt) * (tl.load(u_p + (im * ny + j) * nz + k, mask=m, other=0.0) - tl.load(u_p + r + k, mask=m, other=0.0))
        dy = s1.to(dt) * (tl.load(u_p + nv + (i * ny + jm) * nz + k, mask=m, other=0.0) - tl.load(u_p + nv + r + k, mask=m, other=0.0))
        dz = s2.to(dt) * (tl.load(u_p + 2 * nv + r + km, mask=m, other=0.0) - tl.load(u_p + 2 * nv + r + k, mask=m, other=0.0))
        tl.store(rhs_p + r + k, dx + dy + dz, mask=m)

    @triton.jit # type: ignore[untyped-decorator]
    def _sub_d0_cand_res(out_p, phi_p, u_p, un_p, cand_p, res_p, mo_p, params_p, dt_idx, nx, ny, nz, BK: tl.constexpr): # type: ignore[no-untyped-def]
        dt = out_p.dtype.element_ty
        ij = tl.program_id(0)
        i, j = ij // ny, ij % ny
        k = tl.program_id(1) * BK + tl.arange(0, BK)
        m = k < nz
        ip, jp, kp = tl.where(i + 1 == nx, 0, i + 1), tl.where(j + 1 == ny, 0, j + 1), tl.where(k + 1 == nz, 0, k + 1)
        nv, r, dtv = nx * ny * nz, (i * ny + j) * nz, tl.load(params_p + dt_idx).to(dt)
        p0 = tl.load(phi_p + r + k, mask=m, other=0.0)
        px = tl.load(phi_p + (ip * ny + j) * nz + k, mask=m, other=0.0) - p0
        py = tl.load(phi_p + (i * ny + jp) * nz + k, mask=m, other=0.0) - p0
        pz = tl.load(phi_p + r + kp, mask=m, other=0.0) - p0
        c0 = tl.load(u_p + r + k, mask=m, other=0.0) + dtv * (tl.load(out_p + r + k, mask=m, other=0.0) - tl.load(mo_p + 0) - px)
        c1 = tl.load(u_p + nv + r + k, mask=m, other=0.0) + dtv * (tl.load(out_p + nv + r + k, mask=m, other=0.0) - tl.load(mo_p + 1) - py)
        c2 = tl.load(u_p + 2 * nv + r + k, mask=m, other=0.0) + dtv * (tl.load(out_p + 2 * nv + r + k, mask=m, other=0.0) - tl.load(mo_p + 2) - pz)
        tl.store(cand_p + r + k, c0, mask=m); tl.store(cand_p + nv + r + k, c1, mask=m); tl.store(cand_p + 2 * nv + r + k, c2, mask=m)
        tl.store(res_p + r + k, c0 - tl.load(un_p + r + k, mask=m, other=0.0), mask=m)
        tl.store(res_p + nv + r + k, c1 - tl.load(un_p + nv + r + k, mask=m, other=0.0), mask=m)
        tl.store(res_p + 2 * nv + r + k, c2 - tl.load(un_p + 2 * nv + r + k, mask=m, other=0.0), mask=m)

    @triton.jit # type: ignore[untyped-decorator]
    def _sub_d0(u_p, phi_p, out_p, nx, ny, nz, BK: tl.constexpr): # type: ignore[no-untyped-def]
        ij = tl.program_id(0)
        i, j = ij // ny, ij % ny
        k = tl.program_id(1) * BK + tl.arange(0, BK)
        m = k < nz
        ip, jp, kp = tl.where(i + 1 == nx, 0, i + 1), tl.where(j + 1 == ny, 0, j + 1), tl.where(k + 1 == nz, 0, k + 1)
        nv, r = nx * ny * nz, (i * ny + j) * nz
        p0 = tl.load(phi_p + r + k, mask=m, other=0.0)
        tl.store(out_p + r + k, tl.load(u_p + r + k, mask=m, other=0.0) - (tl.load(phi_p + (ip * ny + j) * nz + k, mask=m, other=0.0) - p0), mask=m)
        tl.store(out_p + nv + r + k, tl.load(u_p + nv + r + k, mask=m, other=0.0) - (tl.load(phi_p + (i * ny + jp) * nz + k, mask=m, other=0.0) - p0), mask=m)
        tl.store(out_p + 2 * nv + r + k, tl.load(u_p + 2 * nv + r + k, mask=m, other=0.0) - (tl.load(phi_p + r + kp, mask=m, other=0.0) - p0), mask=m)

    @triton.jit # type: ignore[untyped-decorator]
    def _aa3_combine(cand_p, g0_p, g1_p, g2_p, w_p, out_p, n_elem, BK: tl.constexpr): # type: ignore[no-untyped-def]
        idx = tl.program_id(0) * BK + tl.arange(0, BK)
        m = idx < n_elem
        w0, w1, w2, w3 = tl.load(w_p + 0), tl.load(w_p + 1), tl.load(w_p + 2), tl.load(w_p + 3)
        val = w0 * tl.load(cand_p + idx, mask=m, other=0.0) + w1 * tl.load(g0_p + idx, mask=m, other=0.0) + w2 * tl.load(g1_p + idx, mask=m, other=0.0) + w3 * tl.load(g2_p + idx, mask=m, other=0.0)
        tl.store(out_p + idx, val, mask=m)

    @triton.jit # type: ignore[untyped-decorator]
    def _delta_add_f32_to_f64(u64_p, uc32_p, n_elem, BK: tl.constexpr): # type: ignore[no-untyped-def]
        idx = tl.program_id(0) * BK + tl.arange(0, BK)
        m = idx < n_elem
        u64 = tl.load(u64_p + idx, mask=m, other=0.0)
        du32 = tl.load(uc32_p + idx, mask=m, other=0.0) - u64.to(tl.float32)
        tl.store(u64_p + idx, u64 + du32.to(tl.float64), mask=m)

    return _l4_lamb, _l4t, _b1m1, _sub_d0_cand_res, _sub_d0, _aa3_combine, _delta_add_f32_to_f64
