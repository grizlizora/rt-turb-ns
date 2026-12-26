"""Layer A Fused Triton ASPC Extrapolation Guard (`13 -> 3` launches)
& 1-Block `_diag_pack12` Reduction/Packing (`8-12 -> 1` launch, `CUDAGraph`-safe)."""

from __future__ import annotations

import functools
from typing import Any


@functools.lru_cache(maxsize=1)
def get_step_fusion_kernels() -> tuple[Any, Any, Any, Any]:
    """Compile and cache ASPC extrapolation/guard kernels and 1-block `_diag_pack12`."""
    import triton
    import triton.language as tl

    @triton.jit # type: ignore[untyped-decorator]
    def _aspc_extrap_norm(u_p, h0_p, h1_p, h2_p, dst_p, part_p, n_elem, N_BLK: tl.constexpr, ORDER: tl.constexpr, BK: tl.constexpr): # type: ignore[no-untyped-def]
        pid = tl.program_id(0)
        dt = u_p.dtype.element_ty
        z = tl.full([], 0.0, dt)
        md, mu = z, z
        stride = N_BLK * BK
        for base in range(pid * BK, n_elem, stride):
            idx = base + tl.arange(0, BK)
            m = idx < n_elem
            uv = tl.load(u_p + idx, mask=m, other=0.0)
            a0 = tl.load(h0_p + idx, mask=m, other=0.0).to(dt)
            a1 = tl.load(h1_p + idx, mask=m, other=0.0).to(dt)
            if ORDER == 3:
                a2 = tl.load(h2_p + idx, mask=m, other=0.0).to(dt)
                pv = tl.full([], 2.5, dt) * a0 - tl.full([], 2.0, dt) * a1 + tl.full([], 0.5, dt) * a2
            else:
                pv = tl.full([], 2.0, dt) * a0 - a1
            tl.store(dst_p + idx, pv, mask=m)
            md = tl.maximum(md, tl.max(tl.where(m, tl.abs(pv - uv), z), axis=0))
            mu = tl.maximum(mu, tl.max(tl.where(m, tl.abs(uv), z), axis=0))
        pdt = part_p.dtype.element_ty
        tl.store(part_p + pid * 4 + 0, md.to(pdt))
        tl.store(part_p + pid * 4 + 1, mu.to(pdt))

    @triton.jit # type: ignore[untyped-decorator]
    def _aspc_flag(part_p, flag_p, N_BLK: tl.constexpr): # type: ignore[no-untyped-def]
        offs = tl.arange(0, N_BLK)
        md = tl.max(tl.load(part_p + offs * 4 + 0), axis=0)
        mu = tl.max(tl.load(part_p + offs * 4 + 1), axis=0)
        bad = md > tl.full([], 0.5, tl.float64) * tl.maximum(mu, tl.full([], 1e-6, tl.float64))
        tl.store(flag_p, tl.where(bad, 1, 0))

    @triton.jit # type: ignore[untyped-decorator]
    def _aspc_select(u_p, dst_p, flag_p, n_elem, BK: tl.constexpr): # type: ignore[no-untyped-def]
        if tl.load(flag_p) == 0:
            return
        idx = tl.program_id(0) * BK + tl.arange(0, BK)
        m = idx < n_elem
        tl.store(dst_p + idx, tl.load(u_p + idx, mask=m, other=0.0), mask=m)

    @triton.jit # type: ignore[untyped-decorator]
    def _diag_pack12( # type: ignore[no-untyped-def]
        sum6_p, max2_p, e64_p, max64_p, force3_p, res_p, out12_p,
        s1_half: tl.float64, s2_half: tl.float64, inv_l: tl.float64,
        n_pencils, IS_MIXED: tl.constexpr, BK: tl.constexpr,
    ):
        z64 = tl.full([], 0.0, tl.float64)
        s0, s1, s2, s3, s4, s5, se = z64, z64, z64, z64, z64, z64, z64
        md, mu = z64, z64
        for base in range(0, n_pencils, BK):
            idx = base + tl.arange(0, BK)
            m = idx < n_pencils
            s1 += tl.sum(tl.load(sum6_p + idx * 6 + 1, mask=m, other=0.0), axis=0)
            s2 += tl.sum(tl.load(sum6_p + idx * 6 + 2, mask=m, other=0.0), axis=0)
            s3 += tl.sum(tl.load(sum6_p + idx * 6 + 3, mask=m, other=0.0), axis=0)
            s4 += tl.sum(tl.load(sum6_p + idx * 6 + 4, mask=m, other=0.0), axis=0)
            s5 += tl.sum(tl.load(sum6_p + idx * 6 + 5, mask=m, other=0.0), axis=0)
            if IS_MIXED:
                se += tl.sum(tl.load(e64_p + idx, mask=m, other=0.0), axis=0)
                md = tl.maximum(md, tl.max(tl.load(max64_p + idx * 2 + 0, mask=m, other=0.0), axis=0))
                mu = tl.maximum(mu, tl.max(tl.load(max64_p + idx * 2 + 1, mask=m, other=0.0), axis=0))
            else:
                s0 += tl.sum(tl.load(sum6_p + idx * 6 + 0, mask=m, other=0.0), axis=0)
                md = tl.maximum(md, tl.max(tl.load(max2_p + idx * 2 + 0, mask=m, other=0.0), axis=0))
                mu = tl.maximum(mu, tl.max(tl.load(max2_p + idx * 2 + 1, mask=m, other=0.0), axis=0))
        e_val = s1_half * (se if IS_MIXED else s0)
        tl.store(out12_p + 0, e_val); tl.store(out12_p + 1, s1); tl.store(out12_p + 2, s2_half * s2)
        tl.store(out12_p + 3, md); tl.store(out12_p + 4, s3); tl.store(out12_p + 5, s4)
        tl.store(out12_p + 6, s5 * inv_l)
        tl.store(out12_p + 7, tl.load(force3_p + 0).to(tl.float64))
        tl.store(out12_p + 8, tl.load(force3_p + 1).to(tl.float64))
        tl.store(out12_p + 9, tl.load(force3_p + 2).to(tl.float64))
        tl.store(out12_p + 10, mu); tl.store(out12_p + 11, tl.load(res_p).to(tl.float64))

    return _aspc_extrap_norm, _aspc_flag, _aspc_select, _diag_pack12


def triton_aspc_predict_into(u: Any, ws: Any, dst: Any, order: int) -> None:
    """3-launch zero-alloc ASPC extrapolation + guard (`CUDAGraph`-safe)."""
    import triton

    k_ext, k_flg, k_sel, _ = get_step_fusion_kernels()
    n_elem, n_blk = int(u.numel()), int(ws.red_blocks)
    k_ext[(n_blk,)](u.contiguous(), ws.aspc_hist[0], ws.aspc_hist[1], ws.aspc_hist[2], dst, ws.red_part, n_elem, N_BLK=n_blk, ORDER=int(order), BK=512)
    k_flg[(1,)](ws.red_part, ws.aspc_flag, N_BLK=n_blk)
    k_sel[(triton.cdiv(n_elem, 256),)](u.contiguous(), dst, ws.aspc_flag, n_elem, BK=256)


def triton_diag_pack12(ws: Any, force_vec: Any, res_inf: Any, h: float, star1: float, star2: float, is_mixed: bool) -> Any:
    """1-block kernel reducing pencil buffers and packing all 12 FP64 scalars into `ws.diag_out12`."""
    _, _, _, k_pack = get_step_fusion_kernels()
    n = ws.n
    n_pencils = n * n
    inv_l = 1.0 / (h * h * float(n**3))
    eb = ws.diag_e64 if is_mixed else ws.diag_sum
    m64 = ws.diag_max64 if is_mixed else ws.diag_max
    k_pack[(1,)](ws.diag_sum, ws.diag_max, eb, m64, force_vec, res_inf, ws.diag_out12, 0.5 * star1, 0.5 * star2, inv_l, n_pencils, IS_MIXED=bool(is_mixed), BK=256)
    return ws.diag_out12
