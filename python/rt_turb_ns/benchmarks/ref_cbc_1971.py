"""Verified Published Experimental Reference: Comte-Bellot & Corrsin (1971, JFM 48, Table 3)
wind-tunnel decaying isotropic grid turbulence (`t* = 42, 98, 171`) + exact `[0, 2pi]^3` mapping."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

CBC_REF_CITATION = (
    "Comte-Bellot, G., & Corrsin, S. (1971). Simple Eulerian time correlation of full- and "
    "narrow-band velocity signals in grid-generated, 'isotropic' turbulence. "
    "J. Fluid Mech., 48(2), 273-337 (Table 3)."
)
CBC_REF_URL = "https://doi.org/10.1017/S0022112071001599"

# Exact physical & dimensionless [0, 2*pi]^3 box mapping (L_box = 11*M = 55.88 cm)
CBC_M_CM = 5.08
CBC_U0_CM_S = 1000.0
CBC_NU_CM2_S = 0.15
CBC_L_BOX_CM = 11.0 * CBC_M_CM
CBC_L_REF_CM = CBC_L_BOX_CM / math.tau
CBC_U_REF_CM_S = 22.2
CBC_RE_SIM = CBC_U_REF_CM_S * CBC_L_REF_CM / CBC_NU_CM2_S
CBC_DT_12_SIM = ((98.0 - 42.0) * CBC_M_CM / CBC_U0_CM_S) * (CBC_U_REF_CM_S / CBC_L_REF_CM)
CBC_DT_23_SIM = ((171.0 - 98.0) * CBC_M_CM / CBC_U0_CM_S) * (CBC_U_REF_CM_S / CBC_L_REF_CM)

# Verbatim 20-row Table 3: (k [cm^-1], E_42, E_98, E_171 [cm^3/s^2])
CBC_1971_TABLE3: tuple[tuple[float, float | None, float | None, float | None], ...] = (
    (0.15, None, None, 49.7),
    (0.20, 129.0, 106.0, 92.0),
    (0.25, 230.0, 196.0, 120.0),
    (0.30, 322.0, 195.0, 125.0),
    (0.40, 435.0, 202.0, 98.0),
    (0.50, 457.0, 168.0, 81.5),
    (0.70, 380.0, 127.0, 60.2),
    (1.00, 270.0, 79.2, 39.4),
    (1.50, 168.0, 47.8, 24.1),
    (2.00, 120.0, 34.6, 16.5),
    (2.50, 89.0, 28.6, 12.5),
    (3.00, 70.3, 23.1, 9.12),
    (4.00, 47.0, 14.3, 5.62),
    (6.00, 24.7, 5.95, 1.69),
    (8.00, 12.6, 2.23, 0.52),
    (10.0, 7.42, 0.90, 0.161),
    (12.5, 3.96, 0.363, 0.052),
    (15.0, 2.33, 0.162, 0.0141),
    (17.5, 1.34, 0.066, None),
    (20.0, 0.80, 0.033, None),
)


def log_interp_cbc_spectrum(k_phys: NDArray[np.float64], station: int) -> NDArray[np.float64]:
    """Log-log interpolation of published CBC-1971 3D energy spectrum `E(k)` in `[cm^3/s^2]`."""
    col = {42: 1, 98: 2, 171: 3}.get(int(station))
    if col is None:
        raise ValueError(f"Unsupported CBC station {station}; expected 42, 98, or 171")
    pts: list[tuple[float, float]] = []
    for r in CBC_1971_TABLE3:
        val = r[col]
        if val is not None:
            pts.append((r[0], val))
    ks = np.array([p[0] for p in pts], dtype=np.float64)
    es = np.array([p[1] for p in pts], dtype=np.float64)
    kq = np.clip(np.asarray(k_phys, dtype=np.float64), ks[0], ks[-1])
    return np.asarray(np.exp(np.interp(np.log(kq), np.log(ks), np.log(es))), dtype=np.float64)


def cbc_sim_spectrum(k_sim: NDArray[np.float64], station: int) -> NDArray[np.float64]:
    """Dimensionless box spectrum `E_sim(k_sim) = E_phys(k_sim / L_ref) / (U_ref^2 * L_ref)`."""
    e_phys = log_interp_cbc_spectrum(np.asarray(k_sim, dtype=np.float64) / CBC_L_REF_CM, station)
    return np.asarray(e_phys / (CBC_U_REF_CM_S * CBC_U_REF_CM_S * CBC_L_REF_CM), dtype=np.float64)


def synthesize_cbc_t42_field(n: int, seed: int = 42) -> NDArray[np.float64]:
    """Deterministic divergence-free 3D IC `(3, n, n, n)` matching CBC `t*=42` on `k in [1, N//3]`."""
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((3, n, n, n))
    uh = np.fft.rfftn(raw, axes=(-3, -2, -1))
    kf = np.fft.fftfreq(n, d=1.0 / n)
    kr = np.fft.rfftfreq(n, d=1.0 / n)
    kx, ky, kz = np.meshgrid(kf, kf, kr, indexing="ij")
    k2 = kx * kx + ky * ky + kz * kz
    k2_safe = np.where(k2 > 0.0, k2, 1.0)
    kdot = kx * uh[0] + ky * uh[1] + kz * uh[2]
    uh[0] -= kx * kdot / k2_safe
    uh[1] -= ky * kdot / k2_safe
    uh[2] -= kz * kdot / k2_safe
    uh[:, 0, 0, 0] = 0.0

    kmag = np.rint(np.sqrt(k2)).astype(np.int64)
    k_max = max(2, n // 3)
    w_r = np.full(n // 2 + 1, 2.0, dtype=np.float64)
    w_r[0] = 1.0
    if n % 2 == 0:
        w_r[-1] = 1.0
    e_mode = 0.5 * (np.abs(uh[0]) ** 2 + np.abs(uh[1]) ** 2 + np.abs(uh[2]) ** 2) * w_r[None, None, :] / float(n**6)
    e_tgt = cbc_sim_spectrum(np.arange(1, k_max + 1, dtype=np.float64), 42)
    scale = np.zeros_like(k2)
    for k_i in range(1, k_max + 1):
        mask = kmag == k_i
        cur = float(np.sum(e_mode[mask]))
        if cur > 1e-30:
            scale[mask] = math.sqrt(float(e_tgt[k_i - 1]) / cur)
    uh *= scale[None, :, :, :]
    return np.asarray(np.fft.irfftn(uh, s=(n, n, n), axes=(-3, -2, -1)), dtype=np.float64)
