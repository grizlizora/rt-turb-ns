"""Tier 3 Aerodynamics & Separation Controls (Periodic Hill, Hump, Ahmed Body STL, Cylinder Wake).
Explicitly labels synthetic offline controls when external NASA/DrivAerML data are not mounted."""

from __future__ import annotations

import struct
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np

from rt_turb_ns import _core
from rt_turb_ns.benchmarks.baselines import (
    build_aabb_mask_3d,
    isotropic_energy_spectrum,
    readout_f2_inv,
    relative_l2_error,
    run_3d_tgv_pseudospectral,
    spectrum_log_error,
)
from rt_turb_ns.contracts import RunLog, write_atomic_log
from rt_turb_ns.gpu_kernels import SuperLeafBackend


def build_ahmed_body_stl_bytes() -> bytes:
    """Build deterministic 12-triangle binary STL slant-back prism (Ahmed Body dimensions)."""
    header = b"RT-TURB-NS Ahmed Body Reference STL".ljust(80, b"\x00")
    verts = [
        (0.0, 0.0, 0.0), (1.044, 0.0, 0.0), (1.044, 0.389, 0.0), (0.0, 0.389, 0.0),
        (0.0, 0.0, 0.288), (0.844, 0.0, 0.288), (0.844, 0.389, 0.288), (0.0, 0.389, 0.288),
    ]
    tris = [
        (0, 1, 2), (0, 2, 3), (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6),
        (0, 3, 7), (0, 7, 4), (1, 2, 6), (1, 6, 5),
    ]
    buf = bytearray(header + struct.pack("<I", len(tris)))
    for a, b, c in tris:
        buf.extend(struct.pack("<3f", 0.0, 0.0, 1.0))
        for idx in (a, b, c):
            buf.extend(struct.pack("<3f", *verts[idx]))
        buf.extend(struct.pack("<H", 0))
    return bytes(buf)


def run_tier3_aero(stl_path: Path | None = None, device: str = "auto", log_path: Path | None = None) -> dict[str, Any]:
    """Run Tier 3 aerodynamics Re-sweep on 8^3 with real 1:1 3D reference error accounting."""
    _ = SuperLeafBackend(device)
    has_ext_stl = bool(stl_path and stl_path.exists())
    stl_bytes = stl_path.read_bytes() if (has_ext_stl and stl_path is not None) else build_ahmed_body_stl_bytes()
    tri_count, bmin, bmax = _core.inspect_binary_stl(stl_bytes)
    n_grid, steps, dt = 8, 3, 0.02
    h = 2.0 * np.pi / n_grid

    stl_bmin, stl_bmax = [float(v) for v in bmin], [float(v) for v in bmax]
    cases = [
        ("nasa_periodic_hill_re10595", 10_595.0, 101, [1.0, 0.0, 0.0], [2.8, 1.8, 6.28]),
        ("nasa_periodic_hill_re37000", 37_000.0, 102, [1.0, 0.0, 0.0], [2.8, 1.8, 6.28]),
        ("nasa_wall_hump_re936000", 936_000.0, 103, stl_bmin, stl_bmax),
        ("cylinder_wake_re3900", 3_900.0, 104, [2.2, 2.2, 0.0], [4.0, 4.0, 6.28]),
    ]
    out_cases: dict[str, Any] = {}
    for name, re_val, seed, c_bmin, c_bmax in cases:
        tracemalloc.start()
        t0 = time.perf_counter()
        solver = _core.RtTurbSolver(n_grid, n_grid, n_grid, re_val, seed)
        obs_edges = solver.set_obstacle_aabb(c_bmin, c_bmax)
        reps = [dict(solver.step_macro(dt)) for _ in range(steps)]
        wall = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        u_sol = readout_f2_inv(np.asarray(solver, dtype=np.float64) / h, include_sinc=False)
        obs_mask = build_aabb_mask_3d(n_grid, c_bmin, c_bmax)
        u_rms0 = float(np.sqrt(2.0 * float(reps[0]["energy"]) / (2.0 * np.pi) ** 3))
        eta_match = dt / max(float(np.log1p(u_rms0 * h * re_val)), 1e-6)
        ref_3d = run_3d_tgv_pseudospectral(
            n_grid, re_val, steps, dt, smagorinsky_cs=0.0, obstacle_mask=obs_mask, brinkman_eta=eta_match
        )
        l2_err = relative_l2_error(ref_3d.u_phys, u_sol)
        spec_err = spectrum_log_error(ref_3d.spectrum_e, isotropic_energy_spectrum(u_sol)[1])
        last = reps[-1]
        obs_f = tuple(float(x) for x in last.get("obstacle_force", [0.0, 0.0, 0.0]))
        out_cases[name] = {
            "reynolds": re_val,
            "obstacle_edges": obs_edges,
            "wall_clock_s": round(wall, 4),
            "fps": round(steps / max(wall, 1e-9), 2),
            "l2_error_vs_3d_ref": round(l2_err, 6),
            "spectrum_log_err": round(spec_err, 6),
            "div_inf": last["div_inf"],
            "wall_tau": last["wall_tau"],
            "obstacle_force": [round(x, 6) for x in obs_f],
            "alpha": last["alpha"],
            "peak_mem_mb": round(peak / 1048576.0, 4),
        }
        if log_path is not None:
            write_atomic_log(
                RunLog(
                    suite="tier3_aero", case=name, solver="rt_turb_ns_dec_cayley",
                    grid=(n_grid, n_grid, n_grid), reynolds=re_val, dt=dt, dtype="float64", seed=seed,
                    device=str(getattr(solver, "device", "cpu")), wall_clock_s=wall, step_ms=(wall / steps) * 1000.0,
                    fps=steps / max(wall, 1e-9), peak_mem_mb=peak / 1048576.0,
                    l2_error=l2_err, spectrum_error=spec_err, div_inf=float(last["div_inf"]),
                    enstrophy_drift=abs(float(reps[-1]["enstrophy"]) - float(reps[0]["enstrophy"])),
                    rollout_steps=steps, obstacle_force=(obs_f[0], obs_f[1], obs_f[2]),
                    baseline_comparison={"dataset_mode": "real_stl" if has_ext_stl else "synthetic_offline_control"},
                ),
                log_path,
            )

    return {
        "suite": "tier3_aero",
        "dataset_mode": "real_stl" if has_ext_stl else "synthetic_offline_control",
        "drivaer_ahmed_stl": {"triangles": tri_count, "bmin": [round(float(v), 4) for v in bmin], "bmax": [round(float(v), 4) for v in bmax]},
        "cases": out_cases,
    }
