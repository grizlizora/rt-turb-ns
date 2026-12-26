"""Zero-Leakage 8-Parameter Physical Closure Calibration:
Train ONLY on CBC-1971 `t*=42->98`; blind test on CBC `t*=171` & Leave-One-Flow-Out NASA TGV Re=1600;
verify Shuffle Canary degradation; emit SHA-256 `configs/calibrated_closure.json`."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from rt_turb_ns.benchmarks.ext_cbc_bench import cbc_station_metrics, rollout_rt_cbc_t98, run_ext_cbc_1971
from rt_turb_ns.benchmarks.ext_tgv_bench import run_ext_tgv_re1600
from rt_turb_ns.benchmarks.ref_cbc_1971 import cbc_sim_spectrum, synthesize_cbc_t42_field
from rt_turb_ns.closure_params import (
    CLOSURE_BOUNDS,
    ClosureParams,
    save_calibrated_closure,
)

DEFAULT_CALIB_PATH = Path("configs/calibrated_closure.json")


def _train_loss_t98(
    params: list[float], u0: NDArray[np.float64], n: int, n12: int, device: str,
    target_override: NDArray[np.float64] | None = None,
) -> float:
    _, u98 = rollout_rt_cbc_t98(u0, n, n12, device, "auto", 42, params)
    r98, e98 = cbc_station_metrics(u98, n, 98, e_target_override=target_override)
    return r98 + 0.5 * e98


def _coordinate_pattern_search(
    u0: NDArray[np.float64], n: int, n12: int, device: str,
    target_override: NDArray[np.float64] | None = None, rounds: int = 2,
) -> tuple[ClosureParams, float, int]:
    """Deterministic bounded coordinate pattern search over the 8 physical `ClosureParams`."""
    base = ClosureParams().to_list()
    seeds = [base[:]]
    for ce in (0.08, 0.14, 0.20, 0.28):
        s = base[:]
        s[0] = ce
        seeds.append(s)
    best_x, best_loss, evals = base[:], float("inf"), 0
    for s in seeds:
        loss = _train_loss_t98(s, u0, n, n12, device, target_override)
        evals += 1
        if loss < best_loss:
            best_x, best_loss = s[:], loss
    steps = [0.04, 0.03, 5e-4, 2.0, 0.5, 0.08, 0.25, 0.06]
    for _ in range(rounds):
        for i, (lo, hi) in enumerate(CLOSURE_BOUNDS):
            st = steps[i]
            for sgn in (1.0, -1.0):
                cand_v = min(max(best_x[i] + sgn * st, lo), hi)
                if abs(cand_v - best_x[i]) <= 1e-12:
                    continue
                cand = best_x[:]
                cand[i] = cand_v
                loss = _train_loss_t98(cand, u0, n, n12, device, target_override)
                evals += 1
                if loss < best_loss - 1e-6:
                    best_x, best_loss = cand, loss
                    break
        steps = [0.5 * s for s in steps]
    return ClosureParams.from_list(best_x), best_loss, evals


def _print_calibration_report(rep: dict[str, Any]) -> None:
    b_cbc, c_cbc = rep["baseline"]["cbc_1971"]["rt_turb_ns"], rep["calibrated"]["cbc_1971"]["rt_turb_ns"]
    sm_cbc, cs0_cbc = rep["baseline"]["cbc_1971"]["smagorinsky_les_cs016"], rep["baseline"]["cbc_1971"]["underresolved_dns_cs0"]
    b_tgv, c_tgv = rep["baseline"]["tgv_re1600"]["rt_turb_ns"], rep["calibrated"]["tgv_re1600"]["rt_turb_ns"]
    sm_tgv, cs0_tgv = rep["baseline"]["tgv_re1600"]["smagorinsky_les_cs016"], rep["baseline"]["tgv_re1600"]["underresolved_dns_cs0"]
    can = rep["shuffle_canary"]
    print(f"\n=== RT-TURB-NS Zero-Leakage Closure Calibration (n_train={rep['n_train']}, n_eval={rep['n_eval']}) ===")
    print("  [CBC-1971 Wind-Tunnel: Train t*=98 | BLIND Test t*=171 (zero_posthoc_offset=True)]")
    print(f"    Default RT-TURB : log10_t98={b_cbc['spec_log10_rmse_t98']:.4f}  BLIND_t171={b_cbc['spec_log10_rmse_t171']:.4f}  Ek_t171={b_cbc['resolved_ek_rel_err_t171']:.4f}")
    print(f"    Calibrated RT   : log10_t98={c_cbc['spec_log10_rmse_t98']:.4f}  BLIND_t171={c_cbc['spec_log10_rmse_t171']:.4f}  Ek_t171={c_cbc['resolved_ek_rel_err_t171']:.4f}")
    print(f"    Smagorinsky .16 : log10_t98={sm_cbc['spec_log10_rmse_t98']:.4f}  BLIND_t171={sm_cbc['spec_log10_rmse_t171']:.4f}  Ek_t171={sm_cbc['resolved_ek_rel_err_t171']:.4f}")
    print(f"    Underres. Cs=0  : log10_t98={cs0_cbc['spec_log10_rmse_t98']:.4f}  BLIND_t171={cs0_cbc['spec_log10_rmse_t171']:.4f}  Ek_t171={cs0_cbc['resolved_ek_rel_err_t171']:.4f}")
    print(f"    Shuffle Canary  : train_loss={can['canary_train_loss']:.4f} (vs {rep['train_loss_t98']:.4f})  BLIND_t171={can['blind_spec_log10_rmse_t171']:.4f}  degraded={can['canary_degraded']}")
    print("  [BLIND Leave-One-Flow-Out: NASA HiOCFD TGV Re=1600 t in [0,20] (zero_posthoc_offset=True)]")
    print(f"    Default RT-TURB : Ek_L2={b_tgv['ek_rel_l2']:.4f}  eps_L2={b_tgv['eps_rel_l2']:.4f}  t_pk={b_tgv['t_peak']:.2f} (ref 8.97)")
    print(f"    Calibrated RT   : Ek_L2={c_tgv['ek_rel_l2']:.4f}  eps_L2={c_tgv['eps_rel_l2']:.4f}  t_pk={c_tgv['t_peak']:.2f} (ref 8.97)")
    print(f"    Smagorinsky .16 : Ek_L2={sm_tgv['ek_rel_l2']:.4f}  eps_L2={sm_tgv['eps_rel_l2']:.4f}  t_pk={sm_tgv['t_peak']:.2f}")
    print(f"    Underres. Cs=0  : Ek_L2={cs0_tgv['ek_rel_l2']:.4f}  eps_L2={cs0_tgv['eps_rel_l2']:.4f}  t_pk={cs0_tgv['t_peak']:.2f}")
    print(f"  Calibrated params: {rep['calibrated_params']} | no_gain={rep['no_gain']} | sha256={rep['sha256'][:16]}...")
    print(f"  Saved: {rep['saved_path']} | Wall-clock: {rep['wall_clock_s']:.2f} s\n")


def run_closure_calibration(
    n_train: int = 16, n_eval: int = 16, device: str = "cpu",
    out_path: Path | None = DEFAULT_CALIB_PATH, rounds: int = 2,
    n_steps_12: int = 71, n_steps_23: int = 93, print_table: bool = True,
) -> dict[str, Any]:
    """Run zero-leakage calibration on CBC `t*=42->98`, blind tests, & Shuffle Canary."""
    t0 = time.perf_counter()
    u0_train = synthesize_cbc_t42_field(n_train, seed=42)
    cal_params, train_loss, evals = _coordinate_pattern_search(u0_train, n_train, n_steps_12, device, None, rounds)

    k_band = np.arange(2, max(3, n_train // 3) + 1, dtype=np.float64)
    e_t98_true = cbc_sim_spectrum(k_band, 98)
    e_t98_shuf = e_t98_true[::-1] * 0.25
    canary_params, canary_train_loss, canary_evals = _coordinate_pattern_search(u0_train, n_train, n_steps_12, device, e_t98_shuf, 1)

    base_cbc = run_ext_cbc_1971(n=n_eval, device=device, closure_params=ClosureParams(), n_steps_12=n_steps_12, n_steps_23=n_steps_23, eval_baselines=True)
    cal_cbc = run_ext_cbc_1971(n=n_eval, device=device, closure_params=cal_params, n_steps_12=n_steps_12, n_steps_23=n_steps_23, eval_baselines=False)
    can_cbc = run_ext_cbc_1971(n=n_eval, device=device, closure_params=canary_params, n_steps_12=n_steps_12, n_steps_23=n_steps_23, eval_baselines=False)
    base_tgv = run_ext_tgv_re1600(n=n_eval, dt=0.05, device=device, closure_params=ClosureParams(), eval_baselines=True)
    cal_tgv = run_ext_tgv_re1600(n=n_eval, dt=0.05, device=device, closure_params=cal_params, eval_baselines=False)

    b_c, c_c, k_c = base_cbc["rt_turb_ns"], cal_cbc["rt_turb_ns"], can_cbc["rt_turb_ns"]
    b_t, c_t = base_tgv["rt_turb_ns"], cal_tgv["rt_turb_ns"]
    cbc_gain = c_c["spec_log10_rmse_t171"] < b_c["spec_log10_rmse_t171"]
    tgv_gain = (c_t["ek_rel_l2"] < b_t["ek_rel_l2"]) or (c_t["eps_rel_l2"] < b_t["eps_rel_l2"])
    no_gain = not (cbc_gain and tgv_gain)
    canary_degraded = (k_c["spec_log10_rmse_t171"] + 0.5 * k_c["resolved_ek_rel_err_t171"]) > (c_c["spec_log10_rmse_t171"] + 0.5 * c_c["resolved_ek_rel_err_t171"])

    proto = {
        "name": "zero_leakage_cbc_t42_to_t98_only", "zero_posthoc_offset": True,
        "n_train": n_train, "n_eval": n_eval, "evals": evals,
    }
    metrics = {
        "train_loss_t98": round(train_loss, 6), "no_gain": no_gain,
        "cbc_blind_gain": cbc_gain, "tgv_blind_gain": tgv_gain,
        "canary_degraded": canary_degraded,
        "baseline_cbc_t171": b_c["spec_log10_rmse_t171"], "calibrated_cbc_t171": c_c["spec_log10_rmse_t171"],
        "baseline_tgv_ek_l2": b_t["ek_rel_l2"], "calibrated_tgv_ek_l2": c_t["ek_rel_l2"],
    }
    sha = str(save_calibrated_closure(out_path, cal_params, metrics, proto)["sha256"]) if out_path is not None else ""
    rep: dict[str, Any] = {
        "protocol": proto["name"], "n_train": n_train, "n_eval": n_eval, "evals": evals,
        "train_loss_t98": round(train_loss, 6), "calibrated_params": cal_params.to_dict(),
        "baseline": {"cbc_1971": base_cbc, "tgv_re1600": base_tgv},
        "calibrated": {"cbc_1971": cal_cbc, "tgv_re1600": cal_tgv},
        "shuffle_canary": {
            "canary_params": canary_params.to_dict(), "canary_train_loss": round(canary_train_loss, 6),
            "canary_evals": canary_evals, "blind_spec_log10_rmse_t171": k_c["spec_log10_rmse_t171"],
            "blind_ek_rel_err_t171": k_c["resolved_ek_rel_err_t171"], "canary_degraded": canary_degraded,
        },
        "no_gain": no_gain, "sha256": sha, "saved_path": str(out_path) if out_path else "",
        "wall_clock_s": round(time.perf_counter() - t0, 3), "zero_posthoc_offset": True,
    }
    if print_table:
        _print_calibration_report(rep)
    return rep
