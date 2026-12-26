"""Layer A Fused Triton AA(3) & ChaosBandFilter Launch-Compression Kernels:
`_aa3_norm_dots` + 1-block `_aa3_cramer_finalize` (`13-136 -> 5` launches) and
`_chaos_du_dots` + 1-block `_chaos_atten_finalize` (`15 -> 2` launches, 0 temp allocs)."""

from __future__ import annotations

import functools
from typing import Any


@functools.lru_cache(maxsize=1)
def get_aa3_and_chaos_kernels() -> tuple[Any, Any, Any, Any]:
    """Compile and cache fused AA(3) dot/Cramer and branchless ChaosBandFilter kernels."""
    import triton
    import triton.language as tl

    @triton.jit # type: ignore[untyped-decorator]
    def _aa3_norm_dots(res_p, rf32_p, f0_p, f1_p, f2_p, sc_p, part_p, n_elem, N_BLK: tl.constexpr, M_HIST: tl.constexpr, BK: tl.constexpr): # type: ignore[no-untyped-def]
        pid = tl.program_id(0)
        sc = tl.maximum(tl.load(sc_p).to(tl.float64), tl.full([], 1e-30, tl.float64))
        inv_sc = (tl.full([], 1.0, tl.float64) / sc).to(res_p.dtype.element_ty)
        z64, z32 = tl.full([], 0.0, tl.float64), tl.full([], 0.0, tl.float32)
        s_rr, s_r0, s_r1, s_r2 = z64, z64, z64, z64
        stride = N_BLK * BK
        for base in range(pid * BK, n_elem, stride):
            idx = base + tl.arange(0, BK)
            m = idx < n_elem
            r32 = (tl.load(res_p + idx, mask=m, other=0.0) * inv_sc).to(tl.float32)
            tl.store(rf32_p + idx, r32, mask=m)
            s_rr += tl.sum(tl.where(m, r32 * r32, z32), axis=0).to(tl.float64)
            if M_HIST >= 1:
                s_r0 += tl.sum(tl.where(m, tl.load(f0_p + idx, mask=m, other=0.0) * r32, z32), axis=0).to(tl.float64)
            if M_HIST >= 2:
                s_r1 += tl.sum(tl.where(m, tl.load(f1_p + idx, mask=m, other=0.0) * r32, z32), axis=0).to(tl.float64)
            if M_HIST >= 3:
                s_r2 += tl.sum(tl.where(m, tl.load(f2_p + idx, mask=m, other=0.0) * r32, z32), axis=0).to(tl.float64)
        pdt = part_p.dtype.element_ty
        tl.store(part_p + pid * 4 + 0, s_rr.to(pdt)); tl.store(part_p + pid * 4 + 1, s_r0.to(pdt))
        tl.store(part_p + pid * 4 + 2, s_r1.to(pdt)); tl.store(part_p + pid * 4 + 3, s_r2.to(pdt))

    @triton.jit # type: ignore[untyped-decorator]
    def _aa3_cramer_finalize(part_p, sc_p, ff_p, fsc_p, w_p, reg: tl.float64, N_BLK: tl.constexpr, M_HIST: tl.constexpr): # type: ignore[no-untyped-def]
        offs = tl.arange(0, N_BLK)
        sc = tl.maximum(tl.load(sc_p).to(tl.float64), tl.full([], 1e-30, tl.float64))
        rr = tl.sum(tl.load(part_p + offs * 4 + 0), axis=0) * (sc * sc)
        rf0 = tl.sum(tl.load(part_p + offs * 4 + 1), axis=0) * (tl.load(fsc_p + 0) * sc)
        rf1 = tl.sum(tl.load(part_p + offs * 4 + 2), axis=0) * (tl.load(fsc_p + 1) * sc)
        rf2 = tl.sum(tl.load(part_p + offs * 4 + 3), axis=0) * (tl.load(fsc_p + 2) * sc)
        z64, one = tl.full([], 0.0, tl.float64), tl.full([], 1.0, tl.float64)
        c0, c1, c2 = z64, z64, z64
        if M_HIST == 1:
            g00 = rr - 2.0 * rf0 + tl.load(ff_p + 0) + reg
            r0 = (rr - rf0) / tl.maximum(g00, 1e-30)
            ok = (tl.abs(g00) > 1e-30) & (tl.abs(r0) < 10.0)
            c0 = tl.where(ok, r0, z64)
        elif M_HIST == 2:
            b0, b1 = rr - rf0, rr - rf1
            g00 = rr - 2.0 * rf0 + tl.load(ff_p + 0) + reg
            g01 = rr - rf0 - rf1 + tl.load(ff_p + 1)
            g11 = rr - 2.0 * rf1 + tl.load(ff_p + 4) + reg
            det = g00 * g11 - g01 * g01
            sd = tl.where(tl.abs(det) > 1e-30, det, one)
            r0, r1 = (b0 * g11 - b1 * g01) / sd, (g00 * b1 - g01 * b0) / sd
            ok = (tl.abs(det) > 1e-30) & (tl.abs(r0) < 10.0) & (tl.abs(r1) < 10.0)
            c0, c1 = tl.where(ok, r0, z64), tl.where(ok, r1, z64)
        elif M_HIST == 3:
            b0, b1, b2 = rr - rf0, rr - rf1, rr - rf2
            g00, g01, g02 = rr - 2.0 * rf0 + tl.load(ff_p + 0) + reg, rr - rf0 - rf1 + tl.load(ff_p + 1), rr - rf0 - rf2 + tl.load(ff_p + 2)
            g11, g12, g22 = rr - 2.0 * rf1 + tl.load(ff_p + 4) + reg, rr - rf1 - rf2 + tl.load(ff_p + 5), rr - 2.0 * rf2 + tl.load(ff_p + 8) + reg
            a00, a01, a02 = g11 * g22 - g12 * g12, g12 * g02 - g01 * g22, g01 * g12 - g11 * g02
            a11, a12, a22 = g00 * g22 - g02 * g02, g01 * g02 - g00 * g12, g00 * g11 - g01 * g01
            det = g00 * a00 + g01 * a01 + g02 * a02
            sd = tl.where(tl.abs(det) > 1e-30, det, one)
            r0, r1, r2 = (a00 * b0 + a01 * b1 + a02 * b2) / sd, (a01 * b0 + a11 * b1 + a12 * b2) / sd, (a02 * b0 + a12 * b1 + a22 * b2) / sd
            ok = (tl.abs(det) > 1e-30) & (tl.abs(r0) < 10.0) & (tl.abs(r1) < 10.0) & (tl.abs(r2) < 10.0)
            c0, c1, c2 = tl.where(ok, r0, z64), tl.where(ok, r1, z64), tl.where(ok, r2, z64)
        wdt = w_p.dtype.element_ty
        fdt = ff_p.dtype.element_ty
        sdt = fsc_p.dtype.element_ty
        tl.store(w_p + 0, (one - c0 - c1 - c2).to(wdt))
        tl.store(w_p + 1, c0.to(wdt)); tl.store(w_p + 2, c1.to(wdt)); tl.store(w_p + 3, c2.to(wdt))
        if M_HIST == 0:
            tl.store(ff_p + 0, rr.to(fdt)); tl.store(fsc_p + 0, sc.to(sdt))
        elif M_HIST == 1:
            tl.store(ff_p + 1, rf0.to(fdt)); tl.store(ff_p + 3, rf0.to(fdt)); tl.store(ff_p + 4, rr.to(fdt)); tl.store(fsc_p + 1, sc.to(sdt))
        elif M_HIST == 2:
            tl.store(ff_p + 2, rf0.to(fdt)); tl.store(ff_p + 6, rf0.to(fdt)); tl.store(ff_p + 5, rf1.to(fdt)); tl.store(ff_p + 7, rf1.to(fdt)); tl.store(ff_p + 8, rr.to(fdt)); tl.store(fsc_p + 2, sc.to(sdt))
        else:
            f11, f12, f22 = tl.load(ff_p + 4).to(fdt), tl.load(ff_p + 5).to(fdt), tl.load(ff_p + 8).to(fdt)
            tl.store(ff_p + 0, f11); tl.store(ff_p + 1, f12); tl.store(ff_p + 3, f12); tl.store(ff_p + 4, f22)
            tl.store(ff_p + 2, rf1.to(fdt)); tl.store(ff_p + 6, rf1.to(fdt)); tl.store(ff_p + 5, rf2.to(fdt)); tl.store(ff_p + 7, rf2.to(fdt)); tl.store(ff_p + 8, rr.to(fdt))
            s1, s2 = tl.load(fsc_p + 1).to(sdt), tl.load(fsc_p + 2).to(sdt)
            tl.store(fsc_p + 0, s1); tl.store(fsc_p + 1, s2); tl.store(fsc_p + 2, sc.to(sdt))

    @triton.jit # type: ignore[untyped-decorator]
    def _chaos_du_dots(uc_p, u0_p, pdu_p, part_p, n_elem, N_BLK: tl.constexpr, BK: tl.constexpr): # type: ignore[no-untyped-def]
        pid = tl.program_id(0)
        z64, z32 = tl.full([], 0.0, tl.float64), tl.full([], 0.0, tl.float32)
        sd, sn, sp = z64, z64, z64
        stride = N_BLK * BK
        for base in range(pid * BK, n_elem, stride):
            idx = base + tl.arange(0, BK)
            m = idx < n_elem
            du = (tl.load(uc_p + idx, mask=m, other=0.0) - tl.load(u0_p + idx, mask=m, other=0.0)).to(tl.float32)
            pv = tl.load(pdu_p + idx, mask=m, other=0.0)
            tl.store(pdu_p + idx, du, mask=m)
            sd += tl.sum(tl.where(m, du * pv, z32), axis=0).to(tl.float64)
            sn += tl.sum(tl.where(m, du * du, z32), axis=0).to(tl.float64)
            sp += tl.sum(tl.where(m, pv * pv, z32), axis=0).to(tl.float64)
        pdt = part_p.dtype.element_ty
        tl.store(part_p + pid * 4 + 0, sd.to(pdt)); tl.store(part_p + pid * 4 + 1, sn.to(pdt)); tl.store(part_p + pid * 4 + 2, sp.to(pdt))

    @triton.jit # type: ignore[untyped-decorator]
    def _chaos_atten_finalize(part_p, out_p, c_chaos: tl.float64, max_att: tl.float64, N_BLK: tl.constexpr): # type: ignore[no-untyped-def]
        offs = tl.arange(0, N_BLK)
        sd = tl.sum(tl.load(part_p + offs * 4 + 0).to(tl.float64), axis=0)
        sn = tl.sum(tl.load(part_p + offs * 4 + 1).to(tl.float64), axis=0)
        sp = tl.sum(tl.load(part_p + offs * 4 + 2).to(tl.float64), axis=0)
        tau = sd / (tl.sqrt(sn * sp) + tl.full([], 1e-30, tl.float64))
        att = tl.minimum(tl.maximum(-c_chaos * tau, tl.full([], 0.0, tl.float64)), max_att)
        tl.store(out_p, att.to(out_p.dtype.element_ty))

    return _aa3_norm_dots, _aa3_cramer_finalize, _chaos_du_dots, _chaos_atten_finalize


def triton_chaos_atten(u_cay: Any, u_curr: Any, ws: Any, c_chaos: float = 0.5, max_atten: float = 0.15) -> Any:
    """2-launch zero-alloc branchless chaos attenuation updating `ws.prev_du` & `ws.chaos_atten`."""
    _, _, k_du, k_fin = get_aa3_and_chaos_kernels()
    n_elem, n_blk = int(u_cay.numel()), int(ws.red_blocks)
    k_du[(n_blk,)](u_cay.contiguous(), u_curr.contiguous(), ws.prev_du, ws.red_part, n_elem, N_BLK=n_blk, BK=512)
    k_fin[(1,)](ws.red_part, ws.chaos_atten, float(c_chaos), float(max_atten), N_BLK=n_blk)
    return ws.chaos_atten
