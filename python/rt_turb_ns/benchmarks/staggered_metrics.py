"""Exact staggered dual-face flux lifting, matched AABB obstacle masks, and spectral metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class Baseline3DResult:
    name: str
    wall_clock_s: float
    step_ms: float
    peak_mem_mb: float
    u_phys: NDArray[np.float64]
    energy_final: float
    div_inf: float
    spectrum_k: list[float]
    spectrum_e: list[float]


def _f2_transfer_factors(n: int, include_sinc: bool) -> list[NDArray[np.complex128]]:
    f1 = np.fft.fftfreq(n, d=1.0 / n)
    ks = np.meshgrid(f1, f1, f1, indexing="ij")
    h = 2.0 * np.pi / n
    factors: list[NDArray[np.complex128]] = []
    for a in range(3):
        phase = np.where(np.abs(ks[a]) >= n / 2.0, 1.0 + 0.0j, np.exp(0.5j * ks[a] * h))
        if include_sinc:
            s = np.ones_like(ks[0], dtype=np.float64)
            for b in range(3):
                if b != a:
                    s = s * np.sinc(ks[b] * h / (2.0 * np.pi))
            factors.append(np.asarray(phase * s, dtype=np.complex128))
        else:
            factors.append(np.asarray(phase, dtype=np.complex128))
    return factors


def lift_f2_staggered(u_collocated: NDArray[np.float64], include_sinc: bool = True) -> NDArray[np.float64]:
    """Exact divergence-preserving dual-face 2-form flux lifting collocated -> staggered."""
    n = u_collocated.shape[1]
    u_hat = np.fft.fftn(u_collocated, axes=(1, 2, 3))
    facs = _f2_transfer_factors(n, include_sinc)
    out_hat = np.stack([u_hat[a] * facs[a] for a in range(3)])
    return np.asarray(np.fft.ifftn(out_hat, axes=(1, 2, 3)).real, dtype=np.float64)


def readout_f2_inv(u_staggered: NDArray[np.float64], include_sinc: bool = False) -> NDArray[np.float64]:
    """Exact inverse staggered readout ^-1: staggered edge velocity -> collocated vertex velocity."""
    n = u_staggered.shape[1]
    u_hat = np.fft.fftn(u_staggered, axes=(1, 2, 3))
    facs = _f2_transfer_factors(n, include_sinc)
    out_hat = np.stack([u_hat[a] * np.conj(facs[a]) / np.maximum(np.abs(facs[a]) ** 2, 1e-12) for a in range(3)])
    return np.asarray(np.fft.ifftn(out_hat, axes=(1, 2, 3)).real, dtype=np.float64)


def build_aabb_mask_3d(n: int, bmin: list[float], bmax: list[float]) -> NDArray[np.bool_]:
    """Build exact staggered `(3, n, n, n)` solid mask matching Rust `build_obstacle_edge_mask` 1-to-1."""
    lx = 2.0 * np.pi
    h = lx / n
    span = [abs(bmax[a] - bmin[a]) for a in range(3)]
    max_span = max(span)
    if max_span <= 1e-12:
        return np.zeros((3, n, n, n), dtype=np.bool_)
    in_dom = all(0.0 <= bmin[a] and bmax[a] <= lx and span[a] >= h for a in range(3))
    if in_dom:
        lo, hi = bmin, bmax
    else:
        sc = 0.42 * lx / max_span
        half = [max(0.5 * span[a] * sc, 0.6 * h) for a in range(3)]
        lo = [0.5 * lx - half[a] for a in range(3)]
        hi = [0.5 * lx + half[a] for a in range(3)]
    c = np.arange(n, dtype=np.float64) * h
    ch = (np.arange(n, dtype=np.float64) + 0.5) * h
    masks = []
    for a in range(3):
        xx, yy, zz = np.meshgrid(ch if a == 0 else c, ch if a == 1 else c, ch if a == 2 else c, indexing="ij")
        masks.append((xx >= lo[0]) & (xx <= hi[0]) & (yy >= lo[1]) & (yy <= hi[1]) & (zz >= lo[2]) & (zz <= hi[2]))
    return np.asarray(np.stack(masks), dtype=np.bool_)


def isotropic_energy_spectrum(u: NDArray[np.float64]) -> tuple[list[float], list[float]]:
    """Compute radial energy spectrum E(k) from velocity field u with shape (C, N, N[, N])."""
    ndim, n = u.ndim - 1, u.shape[1]
    u_hat = np.fft.fftn(u, axes=tuple(range(1, ndim + 1))) / (n**ndim)
    e_hat = 0.5 * np.sum(np.abs(u_hat) ** 2, axis=0)
    freqs = np.fft.fftfreq(n, d=1.0 / n)
    kmag = np.sqrt(sum(g * g for g in np.meshgrid(*([freqs] * ndim), indexing="ij")))
    ks = [float(k) for k in range(1, n // 2 + 1)]
    es = [float(np.sum(e_hat[(kmag >= k - 0.5) & (kmag < k + 0.5)])) for k in range(1, n // 2 + 1)]
    return ks, es


def relative_l2_error(u_ref: NDArray[np.float64], u_cand: NDArray[np.float64]) -> float:
    return float(np.linalg.norm(u_cand - u_ref) / max(float(np.linalg.norm(u_ref)), 1e-12))


def spectrum_log_error(e_ref: list[float], e_cand: list[float]) -> float:
    """Honest active-shell spectral RMS log10 error (k <= floor(N/3) or E_ref > 1e-8 * E_max)."""
    a = np.asarray(e_ref, dtype=np.float64)
    b = np.asarray(e_cand, dtype=np.float64)
    e_max = max(float(np.max(a)), 1e-12)
    floor = 1e-8 * e_max
    k_cut = max(1, (2 * len(a)) // 3)
    ks = np.arange(1, len(a) + 1)
    active = (ks <= k_cut) | (a > floor)
    if not np.any(active):
        active[:] = True
    return float(np.sqrt(np.mean((np.log10(a[active] + floor) - np.log10(b[active] + floor)) ** 2)))


def high_k_alias_energy_ratio(e_cand: list[float], n: int) -> float:
    """Companion metric: fraction of spectral energy residing above the 2/3 dealiasing cutoff."""
    b = np.asarray(e_cand, dtype=np.float64)
    tot = float(np.sum(b))
    if tot <= 1e-30:
        return 0.0
    k_cut = max(1, n // 3)
    return float(np.sum(b[k_cut:]) / tot)
