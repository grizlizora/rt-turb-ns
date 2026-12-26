"""Zero-Sync Branchless ChaosBandFilter, Hysteretic `PicardGovernor`,
and Zero-Alloc Analytic Cramer Anderson Acceleration `AA(3)` (Layer A Triton + PyTorch fallback)."""

from __future__ import annotations

from typing import Any

from rt_turb_ns.triton_aa3_kernels import get_aa3_and_chaos_kernels, triton_chaos_atten
from rt_turb_ns.triton_dec_kernels import triton_aa3_combine


def compute_chaos_atten_gpu(
    u_cay: Any, u_curr: Any, prev_du: Any, scratch_f32: Any, has_fp64: bool = True,
    ws: Any = None, c_chaos: float = 0.5, max_atten: float = 0.15,
) -> Any:
    """Compute branchless 0-D GPU attenuation `clamp(-c_chaos * tau_f, 0, max_atten)` & update `prev_du`."""
    import torch

    if ws is not None and ws.use_triton and u_cay.is_cuda:
        return triton_chaos_atten(u_cay, u_curr, ws, c_chaos=c_chaos, max_atten=max_atten)
    acc = torch.float64 if has_fp64 else torch.float32
    scratch_f32.copy_(u_cay - u_curr)
    dot_p = (scratch_f32 * prev_du).sum(dtype=acc)
    n_cur = (scratch_f32 * scratch_f32).sum(dtype=acc)
    n_prv = (prev_du * prev_du).sum(dtype=acc)
    tau_f = dot_p / (torch.sqrt(n_cur * n_prv) + 1e-30)
    prev_du.copy_(scratch_f32)
    att = torch.clamp(-float(c_chaos) * tau_f, 0.0, float(max_atten))
    if ws is not None:
        ws.chaos_atten.copy_(att)
        return ws.chaos_atten
    return att


class PicardGovernor:
    """Hysteretic adaptive Picard iteration budget (0 mid-Picard `.item()` syncs)."""

    def __init__(self, is_fp64: bool) -> None:
        self.is_fp64 = bool(is_fp64)
        self.tol = 1e-13 if self.is_fp64 else 1e-6
        self.k_min, self.k_max = 2, 6
        self.k_cold = 5 if self.is_fp64 else 3
        self.k = 3 if self.is_fp64 else 2
        self._calm_streak = 0

    def reset(self) -> None:
        self.k = 3 if self.is_fp64 else 2
        self._calm_streak = 0

    def next_k(self, has_aspc_hist: bool) -> int:
        return self.k if has_aspc_hist else self.k_cold

    def update(self, rel_res: float) -> None:
        if rel_res > 1e-3:
            self.k, self._calm_streak = self.k_max, 0
        elif rel_res > 10.0 * self.tol:
            self.k, self._calm_streak = min(self.k + 1, self.k_max), 0
        elif rel_res < 0.05 * self.tol:
            self._calm_streak += 1
            if self._calm_streak >= 4:
                self.k, self._calm_streak = max(self.k - 1, self.k_min), 0
        else:
            self._calm_streak = 0


def _cramer_weights(m: int, rr: Any, rf: list[Any], ff: list[list[Any]], reg: float, z: Any) -> list[Any]:
    import torch

    b = [rr - rf[i] for i in range(m)]
    g = [[rr - rf[i] - rf[j] + ff[i][j] + (reg if i == j else 0.0) for j in range(m)] for i in range(m)]
    if m == 1:
        det, raw = g[0][0], [b[0] / g[0][0].clamp(min=1e-30)]
    elif m == 2:
        det = g[0][0] * g[1][1] - g[0][1] * g[0][1]
        sd = torch.where(det.abs() > 1e-30, det, torch.ones_like(det))
        raw = [(b[0] * g[1][1] - b[1] * g[0][1]) / sd, (g[0][0] * b[1] - g[0][1] * b[0]) / sd]
    else:
        a00, a01, a02 = g[1][1] * g[2][2] - g[1][2] * g[1][2], g[1][2] * g[0][2] - g[0][1] * g[2][2], g[0][1] * g[1][2] - g[1][1] * g[0][2]
        a11, a12, a22 = g[0][0] * g[2][2] - g[0][2] * g[0][2], g[0][1] * g[0][2] - g[0][0] * g[1][2], g[0][0] * g[1][1] - g[0][1] * g[0][1]
        det = g[0][0] * a00 + g[0][1] * a01 + g[0][2] * a02
        sd = torch.where(det.abs() > 1e-30, det, torch.ones_like(det))
        raw = [(a00 * b[0] + a01 * b[1] + a02 * b[2]) / sd, (a01 * b[0] + a11 * b[1] + a12 * b[2]) / sd, (a02 * b[0] + a12 * b[1] + a22 * b[2]) / sd]
    ok = det.abs() > 1e-30
    for cj in raw:
        ok = ok & torch.isfinite(cj) & (cj.abs() < 10.0)
    return [torch.where(ok, cj, z) for cj in raw]


def aa3_cramer_gpu(cand: Any, res: Any, g_hist: list[Any], f_hist: list[Any], ff: list[list[Any]]) -> tuple[Any, Any, list[Any]]:
    """Standalone zero-sync GPU analytic Cramer AA(3) via Gram identity."""
    import torch

    z = torch.zeros((), dtype=res.dtype, device=res.device)
    rr, rf = (res * res).sum(), [(fh * res).sum() for fh in f_hist]
    cs = _cramer_weights(len(g_hist), rr, rf, ff, 1e-14 if res.dtype == torch.float64 else 1e-10, z)
    acc = cand * (1.0 - sum(cs, z))
    for gj, cj in zip(g_hist, cs, strict=True):
        acc.add_(gj * cj)
    return acc, rr, rf


def aa3_cramer_ws_gpu(cand: Any, res: Any, ws: Any, use_triton: bool, out: Any) -> None:
    """Zero-alloc AA(3): 5-launch fused Triton (`CUDAGraph`-safe) or PyTorch fallback."""
    import torch

    m, res_f32 = ws.aa_len, ws.s1_f32_view()
    reg = 1e-14 if ws.dtype == torch.float64 else 1e-10
    if use_triton and cand.is_cuda:
        k_dots, k_fin, _, _ = get_aa3_and_chaos_kernels()
        n_elem, n_blk = int(res.numel()), int(ws.red_blocks)
        torch.amax(res.abs(), out=ws.aa_sc_cur)
        k_dots[(n_blk,)](res.contiguous(), res_f32, ws.aa_f[0], ws.aa_f[1], ws.aa_f[2], ws.aa_sc_cur, ws.red_part, n_elem, N_BLK=n_blk, M_HIST=m, BK=512)
        k_fin[(1,)](ws.red_part, ws.aa_sc_cur, ws.aa_ff_gpu, ws.aa_scale_gpu, ws.aa_w, reg, N_BLK=n_blk, M_HIST=m)
        if m == 0:
            out.copy_(cand)
        else:
            triton_aa3_combine(cand, ws.aa_g[:m], ws.aa_w, out)
        if m < 3:
            ws.aa_g[m].copy_(cand); ws.aa_f[m].copy_(res_f32); ws.aa_len = m + 1
        else:
            ws.aa_g[0].copy_(ws.aa_g[1]); ws.aa_g[1].copy_(ws.aa_g[2]); ws.aa_g[2].copy_(cand)
            ws.aa_f[0].copy_(ws.aa_f[1]); ws.aa_f[1].copy_(ws.aa_f[2]); ws.aa_f[2].copy_(res_f32)
        return
    sc = res.abs().max().to(ws.acc_dtype).clamp(min=1e-30)
    res_f32.copy_(res / sc.to(res.dtype))
    r_flat = res_f32.reshape(-1)
    rr = torch.dot(r_flat, r_flat).to(ws.acc_dtype) * (sc * sc)
    if m == 0:
        out.copy_(cand)
        ws.aa_push(cand, res_f32, sc, rr, [])
        return
    rf = [torch.dot(ws.aa_f[i].reshape(-1), r_flat).to(ws.acc_dtype) * (ws.aa_f_scale[i] * sc) for i in range(m)]
    z = torch.zeros((), dtype=ws.acc_dtype, device=res.device)
    cs = _cramer_weights(m, rr, rf, ws.aa_ff, reg, z)
    out.copy_(cand).mul_((1.0 - sum(cs, z)).to(ws.dtype))
    for i in range(m):
        out.add_(ws.aa_g[i] * cs[i].to(ws.dtype))
    ws.aa_push(cand, res_f32, sc, rr, rf)
