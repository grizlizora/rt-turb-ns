"""Honest 1:1 Same-GPU `cuFFT` 3D Fourier-Space RK4 + 2/3-Dealiased Baseline:
Integrates RK4 directly in Fourier space (no redundant stage round-trips; matches `ext_tgv_bench`)."""

from __future__ import annotations

import math
import time
from typing import Any

from rt_turb_ns import gpu_device as gd


def _gpu_rfft_step_rk4_hat(
    uh: Any, dt: float, nu: float, kx: Any, ky: Any, kz: Any,
    k2: Any, k2_inv: Any, dealias: Any, n: int,
) -> Any:
    import torch

    def _rhs_hat(v_hat: Any) -> Any:
        uh_d = v_hat * dealias
        ud = torch.fft.irfftn(uh_d, s=(n, n, n), dim=(-3, -2, -1))
        w_hat = torch.stack([1j * (ky * uh_d[2] - kz * uh_d[1]), 1j * (kz * uh_d[0] - kx * uh_d[2]), 1j * (kx * uh_d[1] - ky * uh_d[0])], dim=0)
        w = torch.fft.irfftn(w_hat, s=(n, n, n), dim=(-3, -2, -1))
        nl = torch.stack([ud[1] * w[2] - ud[2] * w[1], ud[2] * w[0] - ud[0] * w[2], ud[0] * w[1] - ud[1] * w[0]], dim=0)
        nh = torch.fft.rfftn(nl, dim=(-3, -2, -1)) * dealias
        kdot = (kx * nh[0] + ky * nh[1] + kz * nh[2]) * k2_inv
        nh[0] = nh[0] - kx * kdot - nu * k2 * v_hat[0]
        nh[1] = nh[1] - ky * kdot - nu * k2 * v_hat[1]
        nh[2] = nh[2] - kz * kdot - nu * k2 * v_hat[2]
        return nh

    k1 = _rhs_hat(uh)
    k2_r = _rhs_hat(uh + 0.5 * dt * k1)
    k3 = _rhs_hat(uh + 0.5 * dt * k2_r)
    k4 = _rhs_hat(uh + dt * k3)
    return uh + (dt / 6.0) * (k1 + 2.0 * k2_r + 2.0 * k3 + k4)


def run_gpu_cufft_rk4_case(
    n: int, steps: int = 5, dt: float = 0.01, reynolds: float = 1600.0,
    device: str = "cuda", use_fp64: bool = True,
) -> dict[str, Any]:
    """Run a single 1:1 same-GPU Fourier-space `cuFFT` RK4 TGV case with 3-step warmup."""
    import torch

    gd.release_and_reset_vram(device)
    tdev = gd.resolve_torch_device(device)
    fp64 = use_fp64 and gd.device_supports_fp64(device)
    dtype = torch.float64 if fp64 else torch.float32
    label = "fp64" if fp64 else "fp32"
    with torch.no_grad():
        h, nu = math.tau / n, 1.0 / reynolds
        c = torch.arange(n, device=tdev, dtype=dtype) * h
        u = torch.zeros((3, n, n, n), device=tdev, dtype=dtype)
        u[0] = torch.sin(c)[:, None, None] * torch.cos(c)[None, :, None] * torch.cos(c)[None, None, :]
        u[1] = -torch.cos(c)[:, None, None] * torch.sin(c)[None, :, None] * torch.cos(c)[None, None, :]
        uh = torch.fft.rfftn(u, dim=(-3, -2, -1))
        del u
        kf = torch.fft.fftfreq(n, d=1.0 / n, device=tdev, dtype=dtype)
        kr = torch.fft.rfftfreq(n, d=1.0 / n, device=tdev, dtype=dtype)
        kx, ky, kz = kf[:, None, None], kf[None, :, None], kr[None, None, :]
        k2 = kx * kx + ky * ky + kz * kz
        k2_inv = torch.where(k2 > 0.0, 1.0 / k2.clamp(min=1.0), torch.zeros_like(k2))
        dealias = (kf.abs()[:, None, None] <= n / 3.0) & (kf.abs()[None, :, None] <= n / 3.0) & (kr.abs()[None, None, :] <= n / 3.0)

        for _ in range(3):
            uh = _gpu_rfft_step_rk4_hat(uh, dt, nu, kx, ky, kz, k2, k2_inv, dealias, n)
        gd.sync_device(device)
        gd.reset_peak_vram_for(device)
        gd.sync_device(device)
        t0 = time.perf_counter()
        for _ in range(steps):
            uh = _gpu_rfft_step_rk4_hat(uh, dt, nu, kx, ky, kz, k2, k2_inv, dealias, n)
        gd.sync_device(device)
        ms_step = (time.perf_counter() - t0) * 1000.0 / steps
        vram_mb = gd.peak_vram_mb_for(device)
        div_inf = float(torch.fft.irfftn(1j * (kx * uh[0] + ky * uh[1] + kz * uh[2]), s=(n, n, n), dim=(-3, -2, -1)).abs().max().item())
        del uh
        gd.release_and_reset_vram(device)
    return {
        "n": n, "steps": steps, "engine": f"cufft-rk4-{label}", "dtype": label,
        "fps": round(1000.0 / max(ms_step, 1e-9), 2), "ms_step": round(ms_step, 3),
        "peak_vram_mb": round(float(vram_mb), 2), "div_inf": div_inf,
    }


def run_gpu_cufft_baseline_suite(
    device: str, quick: bool = False, force_fp32: bool = False, precision: str = "auto",
) -> list[dict[str, Any]]:
    """Run 1:1 same-GPU `cuFFT` RK4 suite matching `full_bench.py` resolutions & dtypes."""
    has_fp64 = gd.device_supports_fp64(device)
    modes = (True, False) if (has_fp64 and not force_fp32 and precision == "auto") else (has_fp64 and not force_fp32 and precision != "fp32",)
    cases = ((64, 4),) if quick else ((64, 10), (128, 5))
    return [run_gpu_cufft_rk4_case(n, steps=st, dt=0.01, reynolds=1600.0, device=device, use_fp64=fp64) for n, st in cases for fp64 in modes]
