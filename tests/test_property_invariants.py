"""Property-Based Invariant Suite (24 randomized cases + TGV 16^3 vs 8^3 convergence)."""

from __future__ import annotations

import math

import numpy as np
from rt_turb_ns import _core
from rt_turb_ns.benchmarks.baselines import readout_f2_inv, relative_l2_error, run_3d_tgv_pseudospectral


def _random_div_free_field(n: int, lx: float, ly: float, lz: float, rng: np.random.Generator) -> np.ndarray:
    """Synthesize a smooth random 3D divergence-free velocity field via curl of a random vector potential."""
    x = np.arange(n, dtype=np.float64) * (lx / n)
    y = np.arange(n, dtype=np.float64) * (ly / n)
    z = np.arange(n, dtype=np.float64) * (lz / n)
    xx, yy, zz = np.meshgrid(x, y, z, indexing="ij")
    a = np.zeros((3, n, n, n), dtype=np.float64)
    for _ in range(4):
        kx = int(rng.integers(1, 3)) * (math.tau / lx)
        ky = int(rng.integers(1, 3)) * (math.tau / ly)
        kz = int(rng.integers(1, 3)) * (math.tau / lz)
        for comp in range(3):
            amp = float(rng.uniform(-0.35, 0.35))
            ph = float(rng.uniform(0.0, math.tau))
            a[comp] += amp * np.sin(kx * xx + ky * yy + kz * zz + ph)
    ax_h, ay_h, az_h = (np.fft.fftn(a[c]) for c in range(3))
    fx = np.fft.fftfreq(n, d=lx / (n * math.tau))
    fy = np.fft.fftfreq(n, d=ly / (n * math.tau))
    fz = np.fft.fftfreq(n, d=lz / (n * math.tau))
    kxx, kyy, kzz = np.meshgrid(fx, fy, fz, indexing="ij")
    ux = np.fft.ifftn(1j * (kyy * az_h - kzz * ay_h)).real
    uy = np.fft.ifftn(1j * (kzz * ax_h - kxx * az_h)).real
    uz = np.fft.ifftn(1j * (kxx * ay_h - kyy * ax_h)).real
    u = np.stack([ux, uy, uz], axis=0)
    umax = max(float(np.max(np.abs(u))), 1e-12)
    return np.asarray(u / umax, dtype=np.float64)


def test_property_24_randomized_invariants_and_energy_stability() -> None:
    """24 deterministic random (Re, dt, anisotropic Lx/Ly/Lz, div-free IC) cases:
    0 NaN/Inf, div_inf < 1e-13, and strict discrete energy non-growth E(t+dt) <= E(t) + 1e-12."""
    rng = np.random.default_rng(20261226)
    n = 8
    for case_id in range(24):
        re = float(10.0 ** rng.uniform(math.log10(50.0), 5.0))
        dt = float(rng.uniform(0.002, 0.03))
        lx = float(rng.uniform(0.5 * math.pi, 4.0 * math.pi))
        ly = float(rng.uniform(0.5 * math.pi, 4.0 * math.pi))
        lz = float(rng.uniform(0.5 * math.pi, 4.0 * math.pi))
        seed = 100 + case_id

        solver = _core.RtTurbSolver(n, n, n, re, seed, lx, ly, lz)
        u0 = _random_div_free_field(n, lx, ly, lz, rng)
        solver.set_velocity_field(np.ascontiguousarray(u0, dtype=np.float64).ravel().tolist())

        prev_e: float | None = None
        for step in range(3):
            rep = dict(solver.step_macro(dt))
            e_val = float(rep["energy"])
            div_inf = float(rep["div_inf"])
            assert math.isfinite(e_val) and e_val >= 0.0, f"case {case_id} step {step}: bad energy {e_val}"
            assert math.isfinite(div_inf) and div_inf < 1e-13, f"case {case_id} step {step}: div_inf={div_inf}"
            assert math.isfinite(float(rep["enstrophy"])), f"case {case_id}: NaN enstrophy"
            assert math.isfinite(float(rep["helicity"])), f"case {case_id}: NaN helicity"
            if prev_e is not None:
                assert e_val <= prev_e + 1e-12, (
                    f"case {case_id} (Re={re:.1f}, dt={dt:.4f}, L=({lx:.2f},{ly:.2f},{lz:.2f})) "
                    f"step {step}: energy grew {prev_e:.12e} -> {e_val:.12e}"
                )
            prev_e = e_val

        u_arr = np.asarray(solver, dtype=np.float64)
        p_arr = np.asarray(solver.pressure_field(), dtype=np.float64)
        assert np.all(np.isfinite(u_arr)), f"case {case_id}: non-finite velocity"
        assert np.all(np.isfinite(p_arr)), f"case {case_id}: non-finite pressure"


def test_tgv_spatial_convergence_16_beats_8() -> None:
    """Grid refinement check: 16^3 smooth TGV Re=1600 velocity field strictly beats 8^3 by > 5x."""
    errs: dict[int, float] = {}
    for n in (8, 16):
        solver = _core.RtTurbSolver(n, n, n, 1600.0, 42)
        for _ in range(20):
            solver.step_macro(0.02)
        u_rt = readout_f2_inv(np.asarray(solver, dtype=np.float64) / (math.tau / n), include_sinc=False)
        ref = run_3d_tgv_pseudospectral(n=n, reynolds=1600.0, steps=20, dt=0.02)
        errs[n] = relative_l2_error(ref.u_phys, u_rt)
    assert math.isfinite(errs[8]) and math.isfinite(errs[16])
    assert errs[16] < 0.2 * errs[8], f"Expected 16^3 ({errs[16]:.3e}) < 0.2 * 8^3 ({errs[8]:.3e})"
