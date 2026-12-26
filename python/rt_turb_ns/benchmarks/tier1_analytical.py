"""Tier 1 Analytical Controls (< 10 s, Tier-1): honest 1:1 3D TGV (8^3, Re=1600, same dt & u0)
vs 3D pseudospectral/LES baseline, ABC Beltrami, Stokes-Rayleigh, and 2D Kolmogorov Flow."""

from __future__ import annotations

import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np

from rt_turb_ns import _core
from rt_turb_ns.benchmarks.baselines import (
    high_k_alias_energy_ratio,
    isotropic_energy_spectrum,
    readout_f2_inv,
    relative_l2_error,
    run_2d_kolmogorov_pseudospectral,
    run_3d_tgv_pseudospectral,
    spectrum_log_error,
)
from rt_turb_ns.contracts import RunLog, write_atomic_log
from rt_turb_ns.gpu_kernels import SuperLeafBackend


def run_tier1_suite(device: str = "auto", log_path: Path | None = None) -> dict[str, Any]:
    """Execute honest 1:1 Tier 1 analytical benchmark suite deterministically in < 10 s."""
    t_suite = time.perf_counter()
    backend = SuperLeafBackend(device)
    n_grid, re_val, n_steps, dt_fixed = 8, 1600.0, 6, 0.02
    h = 2.0 * np.pi / n_grid

    # 1. RT-TURB-NS structure-preserving DEC-Lamb-Cayley 3D solver on 8^3 TGV (Re=1600, exact fixed dt=0.02)
    tracemalloc.start()
    t0 = time.perf_counter()
    solver = _core.RtTurbSolver(n_grid, n_grid, n_grid, re_val, 42)
    reports = [dict(solver.step_macro(dt_fixed)) for _ in range(n_steps)]
    wall_tgv = time.perf_counter() - t0
    _, peak_tgv = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Convert zero-copy staggered 1-cochain edge values back to collocated velocity via exact ^-1
    u_rt_phys = readout_f2_inv(np.asarray(solver, dtype=np.float64) / h, include_sinc=False)
    ks_rt, es_rt = isotropic_energy_spectrum(u_rt_phys)
    alias_ratio = high_k_alias_energy_ratio(es_rt, n_grid)
    final_tgv = reports[-1]

    # 2. Honest 1:1 3D pseudospectral DNS ref + 3D Smagorinsky LES on SAME 8^3 grid, u0, Re, dt!
    ref_3d = run_3d_tgv_pseudospectral(n_grid, re_val, n_steps, dt_fixed, smagorinsky_cs=0.0)
    les_3d = run_3d_tgv_pseudospectral(n_grid, re_val, n_steps, dt_fixed, smagorinsky_cs=0.16)
    l2_vs_ref = relative_l2_error(ref_3d.u_phys, u_rt_phys)
    spec_vs_ref = spectrum_log_error(ref_3d.spectrum_e, es_rt)

    # 3. Non-tautological native oracles (ABC Beltrami O3, Stokes-Rayleigh O7) + 2D Kolmogorov
    o13 = dict(_core.run_oracle_o1_o3())
    o47 = dict(_core.run_oracle_o4_o7())
    ref_2d = run_2d_kolmogorov_pseudospectral(32, 100.0, 25, 0.01, 42, 0.0)
    les_2d = run_2d_kolmogorov_pseudospectral(32, 100.0, 25, 0.01, 42, 0.16)
    spec_2d_les = spectrum_log_error(ref_2d.spectrum_e, les_2d.spectrum_e)

    run_log = RunLog(
        suite="tier1_analytical",
        case="tgv_8cubed_re1600_1to1_vs_3d_pseudospectral",
        solver="rt_turb_ns_dec_cayley",
        grid=(n_grid, n_grid, n_grid),
        reynolds=re_val,
        dt=dt_fixed,
        dtype="float64",
        seed=42,
        device=str(getattr(solver, "device", "cpu")),
        wall_clock_s=wall_tgv,
        step_ms=(wall_tgv / n_steps) * 1000.0,
        fps=n_steps / max(wall_tgv, 1e-9),
        peak_mem_mb=peak_tgv / 1048576.0,
        l2_error=l2_vs_ref,
        spectrum_error=spec_vs_ref,
        div_inf=float(final_tgv["div_inf"]),
        enstrophy_drift=abs(float(reports[-1]["enstrophy"]) - float(reports[0]["enstrophy"])),
        rollout_steps=n_steps,
        baseline_comparison={
            "3d_ref_step_ms": round(ref_3d.step_ms, 4),
            "3d_les_step_ms": round(les_3d.step_ms, 4),
            "3d_les_l2_vs_ref": round(relative_l2_error(ref_3d.u_phys, les_3d.u_phys), 6),
            "2d_kolmogorov_les_spec_err": round(spec_2d_les, 6),
        },
    ).finalize_metadata()

    if log_path is not None:
        write_atomic_log(run_log, log_path)

    return {
        "suite": "tier1_analytical",
        "total_wall_clock_s": round(time.perf_counter() - t_suite, 4),
        "backend": backend.info().__dict__,
        "tgv_3d_re1600_8cubed": {
            "steps": n_steps,
            "dt": dt_fixed,
            "wall_clock_s": round(wall_tgv, 4),
            "fps": round(n_steps / max(wall_tgv, 1e-9), 2),
            "div_inf": final_tgv["div_inf"],
            "l2_error_vs_3d_ref": round(l2_vs_ref, 6),
            "spectrum_log_err_vs_3d_ref": round(spec_vs_ref, 6),
            "high_k_alias_energy_ratio": round(alias_ratio, 6),
            "ref_3d_step_ms": round(ref_3d.step_ms, 4),
            "les_3d_step_ms": round(les_3d.step_ms, 4),
            "spectrum_k": ks_rt,
            "spectrum_e": es_rt,
        },
        "abc_beltrami": {"de_rel": o13["o3_de_rel"], "dh_rel": o13["o3_dh_rel"], "div_inf": o13["o3_div_inf"]},
        "stokes_rayleigh": {"phase_friction_err": o47["o7_stokes_rayleigh_err"], "u_star_sep": o47["o7_u_star_sep"]},
        "kolmogorov_2d": {"ref_step_ms": round(ref_2d.step_ms, 4), "les_spec_err": round(spec_2d_les, 6), "ref_div_inf": ref_2d.div_inf},
    }
