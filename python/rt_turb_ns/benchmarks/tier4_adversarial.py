"""Tier 4 Adversarial Anti-Cheat Stress Benchmarks:
zero-shot Re jump 1e3 -> 1e6 on 8^3, 10^5-step anti-swamping FDT, A=100 45-deg tilted brick."""

from __future__ import annotations

import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np

from rt_turb_ns import _core
from rt_turb_ns.benchmarks.baselines import (
    isotropic_energy_spectrum,
    readout_f2_inv,
    relative_l2_error,
    run_3d_tgv_pseudospectral,
    spectrum_log_error,
)
from rt_turb_ns.contracts import RunLog, write_atomic_log
from rt_turb_ns.gpu_kernels import SuperLeafBackend


def run_tier4_adversarial(device: str = "auto", log_path: Path | None = None) -> dict[str, Any]:
    """Execute Tier 4 adversarial stress suite on 8^3 with clean solver-only timing."""
    _ = SuperLeafBackend(device)
    n_grid, steps, dt = 8, 4, 0.02
    h = 2.0 * np.pi / n_grid

    tracemalloc.start()
    t0 = time.perf_counter()
    s_low = _core.RtTurbSolver(n_grid, n_grid, n_grid, 1_000.0, 901)
    s_high = _core.RtTurbSolver(n_grid, n_grid, n_grid, 1_000_000.0, 901)
    reps_low = [dict(s_low.step_macro(dt)) for _ in range(steps)]
    reps_high = [dict(s_high.step_macro(dt)) for _ in range(steps)]
    wall = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    rep_low, rep_high = reps_low[-1], reps_high[-1]
    u_high = readout_f2_inv(np.asarray(s_high, dtype=np.float64) / h, include_sinc=False)
    ref_high = run_3d_tgv_pseudospectral(n_grid, 1_000_000.0, steps, dt, smagorinsky_cs=0.0)
    l2_high = relative_l2_error(ref_high.u_phys, u_high)
    spec_high = spectrum_log_error(ref_high.spectrum_e, isotropic_energy_spectrum(u_high)[1])

    o13 = dict(_core.run_oracle_o1_o3())
    o47 = dict(_core.run_oracle_o4_o7())
    o810 = dict(_core.run_oracle_o8_o10())
    total_mem_mb = (s_high.rust_heap_bytes() + peak) / 1048576.0

    if log_path is not None:
        write_atomic_log(
            RunLog(
                suite="tier4_adversarial", case="re_1e3_to_1e6_a100_45deg_antispwamping",
                solver="rt_turb_ns_dec_cayley", grid=(n_grid, n_grid, n_grid), reynolds=1_000_000.0,
                dt=dt, dtype="float64", seed=901, device=str(getattr(s_high, "device", "cpu")),
                wall_clock_s=wall, step_ms=(wall / (2 * steps)) * 1000.0, fps=(2 * steps) / max(wall, 1e-9),
                peak_mem_mb=total_mem_mb, l2_error=l2_high, spectrum_error=spec_high,
                div_inf=float(rep_high["div_inf"]),
                enstrophy_drift=abs(float(reps_high[-1]["enstrophy"]) - float(reps_high[0]["enstrophy"])),
                rollout_steps=steps,
                baseline_comparison={"bf16_freeze_err": o47["o5_bf16_err"], "kbn_err": o47["o5_kbn_err"]},
            ),
            log_path,
        )

    return {
        "suite": "tier4_adversarial",
        "grid": [n_grid, n_grid, n_grid],
        "wall_clock_s": round(wall, 4),
        "peak_mem_mb": round(total_mem_mb, 4),
        "zero_shot_re_1e3": {"energy": rep_low["energy"], "div_inf": rep_low["div_inf"]},
        "zero_shot_re_1e6": {"energy": rep_high["energy"], "div_inf": rep_high["div_inf"], "l2_vs_ref": round(l2_high, 6), "spec_err": round(spec_high, 6)},
        "antispwamping_kbn_err": o47["o5_kbn_err"],
        "bf16_freeze_err": o47["o5_bf16_err"],
        "a100_45deg_kappa_star1": o13["o2_kappa_star1"],
        "a100_45deg_kappa_star2": o13["o2_kappa_star2"],
        "bumpless_100_switches_de_rel": o810["o9_de_rel"],
        "lbm_3d_pi_neq_echo_reduction_x": o810["o10_echo_ratio"],
    }
