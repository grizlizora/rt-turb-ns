"""Honest 1:1 3D & 2D pseudospectral / Smagorinsky LES reference baselines."""

from __future__ import annotations

import time
import tracemalloc

import numpy as np
from numpy.typing import NDArray

from rt_turb_ns.benchmarks.staggered_metrics import (
    Baseline3DResult,
    _f2_transfer_factors,
    build_aabb_mask_3d,
    high_k_alias_energy_ratio,
    isotropic_energy_spectrum,
    lift_f2_staggered,
    readout_f2_inv,
    relative_l2_error,
    spectrum_log_error,
)

__all__ = [
    "Baseline3DResult", "_f2_transfer_factors", "build_aabb_mask_3d", "high_k_alias_energy_ratio",
    "isotropic_energy_spectrum", "lift_f2_staggered", "readout_f2_inv", "relative_l2_error",
    "run_2d_kolmogorov_pseudospectral", "run_3d_tgv_pseudospectral", "spectrum_log_error",
]


def run_3d_tgv_pseudospectral(
    n: int = 8, reynolds: float = 1600.0, steps: int = 6, dt: float = 0.02,
    smagorinsky_cs: float = 0.0, u0: NDArray[np.float64] | None = None,
    obstacle_mask: NDArray[np.bool_] | None = None, brinkman_eta: float = 0.05,
) -> Baseline3DResult:
    """Honest 3D pseudospectral Navier-Stokes / LES reference with optional matched Brinkman obstacle."""
    nu = 1.0 / reynolds
    if u0 is None:
        x = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        xx, yy, zz = np.meshgrid(x, x, x, indexing="ij")
        u = np.stack([np.sin(xx) * np.cos(yy) * np.cos(zz), -np.cos(xx) * np.sin(yy) * np.cos(zz), np.zeros_like(xx)])
    else:
        u = np.asarray(u0, dtype=np.float64)
    f1 = np.fft.fftfreq(n, d=1.0 / n)
    kx, ky, kz = np.meshgrid(f1, f1, f1, indexing="ij")
    k2 = kx * kx + ky * ky + kz * kz
    k2_safe = np.where(k2 == 0.0, 1.0, k2)
    dealias = (np.abs(kx) <= n / 3.0) & (np.abs(ky) <= n / 3.0) & (np.abs(kz) <= n / 3.0)
    dx = 2.0 * np.pi / n
    u_hat = np.fft.fftn(u, axes=(1, 2, 3))
    damp = float(np.exp(-dt / max(brinkman_eta, 1e-6))) if obstacle_mask is not None else 1.0
    dx_f, dy_f, dz_f = 1.0 - np.exp(-1j * kx * dx), 1.0 - np.exp(-1j * ky * dx), 1.0 - np.exp(-1j * kz * dx)
    l0_mac = np.abs(dx_f) ** 2 + np.abs(dy_f) ** 2 + np.abs(dz_f) ** 2
    l0_safe = np.where(l0_mac < 1e-14, 1.0, l0_mac)

    def _leray(vh: NDArray[np.complex128]) -> NDArray[np.complex128]:
        kdot = (kx * vh[0] + ky * vh[1] + kz * vh[2]) / k2_safe
        out = vh.copy()
        out[0] -= kx * kdot; out[1] -= ky * kdot; out[2] -= kz * kdot
        return out

    tracemalloc.start()
    t0 = time.perf_counter()
    for _ in range(steps):
        u_cur = np.fft.ifftn(u_hat, axes=(1, 2, 3)).real
        wx = np.fft.ifftn(1j * (ky * u_hat[2] - kz * u_hat[1])).real
        wy = np.fft.ifftn(1j * (kz * u_hat[0] - kx * u_hat[2])).real
        wz = np.fft.ifftn(1j * (kx * u_hat[1] - ky * u_hat[0])).real
        lamb = np.stack([-(wy * u_cur[2] - wz * u_cur[1]), -(wz * u_cur[0] - wx * u_cur[2]), -(wx * u_cur[1] - wy * u_cur[0])])
        rhs_hat = _leray(np.fft.fftn(lamb, axes=(1, 2, 3)) * dealias)
        nu_eff = nu + ((smagorinsky_cs * dx) ** 2 * float(np.sqrt(np.mean(wx * wx + wy * wy + wz * wz))) if smagorinsky_cs > 0 else 0.0)
        u_hat = _leray((u_hat + dt * rhs_hat) / (1.0 + dt * nu_eff * k2))
        if obstacle_mask is not None:
            u_tmp = np.fft.ifftn(u_hat, axes=(1, 2, 3)).real
            if obstacle_mask.ndim == 4:
                u_st = lift_f2_staggered(u_tmp, include_sinc=False)
                u_st[obstacle_mask] *= damp
                sh = np.fft.fftn(u_st, axes=(1, 2, 3))
                phi_h = np.where(l0_mac < 1e-14, 0.0, (dx_f * sh[0] + dy_f * sh[1] + dz_f * sh[2]) / l0_safe)
                sh[0] -= np.conj(dx_f) * phi_h
                sh[1] -= np.conj(dy_f) * phi_h
                sh[2] -= np.conj(dz_f) * phi_h
                u_tmp = readout_f2_inv(np.fft.ifftn(sh, axes=(1, 2, 3)).real, include_sinc=False)
                u_hat = np.fft.fftn(u_tmp, axes=(1, 2, 3))
            else:
                u_tmp[:, obstacle_mask] *= damp
                u_hat = _leray(np.fft.fftn(u_tmp, axes=(1, 2, 3)))
    wall = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    u_phys = np.fft.ifftn(u_hat, axes=(1, 2, 3)).real
    div_inf = float(np.max(np.abs(np.fft.ifftn(1j * (kx * u_hat[0] + ky * u_hat[1] + kz * u_hat[2])).real)))
    ks, es = isotropic_energy_spectrum(u_phys)
    energy = 0.5 * float(np.mean(np.sum(u_phys * u_phys, axis=0))) * (2.0 * np.pi) ** 3
    label = f"3d_smagorinsky_les_cs{smagorinsky_cs:.2f}" if smagorinsky_cs > 0 else "3d_pseudospectral_ref"
    return Baseline3DResult(label, wall, (wall / max(steps, 1)) * 1000.0, peak / 1048576.0, u_phys, energy, div_inf, ks, es)


def run_2d_kolmogorov_pseudospectral(
    n: int = 32, reynolds: float = 100.0, steps: int = 25, dt: float = 0.01, seed: int = 42, smagorinsky_cs: float = 0.0
) -> Baseline3DResult:
    """Honest reference 2D Kolmogorov flow pseudospectral / Smagorinsky LES baseline."""
    rng = np.random.default_rng(seed)
    nu = 1.0 / reynolds
    x = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    _, yy = np.meshgrid(x, x, indexing="ij")
    w_hat = np.fft.fft2(np.sin(4.0 * yy) + 0.1 * rng.standard_normal((n, n)))
    f1 = np.fft.fftfreq(n, d=1.0 / n)
    kxx, kyy = np.meshgrid(f1, f1, indexing="ij")
    k2 = kxx * kxx + kyy * kyy
    k2_safe = np.where(k2 == 0.0, 1.0, k2)
    dealias = (np.abs(kxx) <= n / 3.0) & (np.abs(kyy) <= n / 3.0)
    forcing_hat = np.fft.fft2(-4.0 * np.cos(4.0 * yy))
    dx = 2.0 * np.pi / n
    tracemalloc.start()
    t0 = time.perf_counter()
    for _ in range(steps):
        psi_hat = w_hat / k2_safe
        psi_hat[0, 0] = 0.0
        ux, uy = np.fft.ifft2(1j * kyy * psi_hat).real, np.fft.ifft2(-1j * kxx * psi_hat).real
        wx, wy = np.fft.ifft2(1j * kxx * w_hat).real, np.fft.ifft2(1j * kyy * w_hat).real
        adv_hat = np.fft.fft2(ux * wx + uy * wy) * dealias
        nu_eff = nu + ((smagorinsky_cs * dx) ** 2 * float(np.sqrt(np.mean(wx * wx + wy * wy))) if smagorinsky_cs > 0 else 0.0)
        w_hat = (w_hat + dt * (-adv_hat + forcing_hat)) / (1.0 + dt * nu_eff * k2)
    wall = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    psi_hat = w_hat / k2_safe
    psi_hat[0, 0] = 0.0
    u_field = np.stack([np.fft.ifft2(1j * kyy * psi_hat).real, np.fft.ifft2(-1j * kxx * psi_hat).real])
    div_inf = float(np.max(np.abs(np.fft.ifft2(1j * kxx * np.fft.fft2(u_field[0]) + 1j * kyy * np.fft.fft2(u_field[1])).real)))
    ks, es = isotropic_energy_spectrum(u_field)
    label = f"2d_smagorinsky_cs{smagorinsky_cs:.2f}" if smagorinsky_cs > 0 else "2d_pseudospectral_ref"
    return Baseline3DResult(label, wall, (wall / max(steps, 1)) * 1000.0, peak / 1048576.0, u_field, 0.5 * float(np.mean(u_field**2)), div_inf, ks, es)
