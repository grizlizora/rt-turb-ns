"""Universal Full-Benchmark Orchestrator (`full-bench` CLI subcommand):
Hardware banner, GPU parity/roofline vs same-GPU cuFFT, Tier 1-5, & External Published CFD."""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np

from rt_turb_ns import _core
from rt_turb_ns import gpu_device as gd
from rt_turb_ns.benchmarks.baselines import relative_l2_error
from rt_turb_ns.benchmarks.ext_cbc_bench import run_ext_cbc_1971
from rt_turb_ns.benchmarks.ext_tgv_bench import run_ext_tgv_re1600
from rt_turb_ns.benchmarks.gpu_cufft_baseline import run_gpu_cufft_baseline_suite
from rt_turb_ns.benchmarks.tier1_analytical import run_tier1_suite
from rt_turb_ns.benchmarks.tier2_jhtdb import run_tier2_jhtdb
from rt_turb_ns.benchmarks.tier3_aero import run_tier3_aero
from rt_turb_ns.benchmarks.tier4_adversarial import run_tier4_adversarial
from rt_turb_ns.benchmarks.tier5_scaling_crossover import run_tier5_scaling_crossover
from rt_turb_ns.closure_params import ClosureParams, load_calibrated_closure
from rt_turb_ns.gpu_kernels import SuperLeafBackend
from rt_turb_ns.gpu_solver import create_solver


def _run_gpu_parity_and_throughput(device: str, quick: bool, force_fp32: bool, precision: str = "auto") -> dict[str, Any]:
    triple = gd.device_supports_fp64(device) and (not force_fp32) and precision == "auto"
    par_jobs = [(16, "fp64"), (32, "fp64"), (32, "mixed"), (32, "fp32")] if triple else [(16, precision), (32, precision)]
    parity: list[dict[str, Any]] = []
    for n_par, prec in par_jobs:
        gd.release_and_reset_vram(device)
        cpu_s = _core.RtTurbSolver(n_par, n_par, n_par, 1600.0, 42)
        gpu_s = create_solver(n_par, 1600.0, seed=42, device=device, force_gpu=True, force_fp32=force_fp32, precision=prec)
        r_cpu, r_gpu = dict(cpu_s.step_macro(0.02)), dict(gpu_s.step_macro(0.02, flush=True))
        l2_step1 = relative_l2_error(np.asarray(cpu_s, dtype=np.float64), gpu_s.sync_to_cpu() if hasattr(gpu_s, "sync_to_cpu") else np.asarray(gpu_s, dtype=np.float64))
        for st in range(2):
            r_cpu, r_gpu = dict(cpu_s.step_macro(0.02)), dict(gpu_s.step_macro(0.02, flush=(st == 1)))
        l2_3step = relative_l2_error(np.asarray(cpu_s, dtype=np.float64), gpu_s.sync_to_cpu() if hasattr(gpu_s, "sync_to_cpu") else np.asarray(gpu_s, dtype=np.float64))
        de_rel = abs(float(r_gpu["energy"]) - float(r_cpu["energy"])) / max(float(r_cpu["energy"]), 1e-18)
        parity.append({"n": n_par, "engine": str(gpu_s.solver_engine), "dtype": str(gpu_s.dtype_label), "l2_step1": l2_step1, "l2_3step": l2_3step, "de_rel": de_rel, "div_gpu": float(r_gpu["div_inf"])})
        del gpu_s, cpu_s; gd.release_and_reset_vram(device)
    throughput: list[dict[str, Any]] = []
    precs = ("fp64", "mixed", "fp32") if triple else (precision,)
    cases = ((64, 4),) if quick else ((64, 10), (128, 5))
    for n_gpu, steps_gpu in cases:
        for prec in precs:
            gd.release_and_reset_vram(device)
            s = create_solver(n_gpu, 1600.0, seed=42, device=device, force_gpu=True, force_fp32=force_fp32, precision=prec)
            r0: dict[str, Any] = {}
            for _ in range(5):
                r0 = dict(s.step_macro(0.01))
            gd.sync_device(device); gd.reset_peak_vram_for(device); gd.sync_device(device)
            t0, last = time.perf_counter(), r0
            for _ in range(steps_gpu):
                last = dict(s.step_macro(0.01))
            gd.sync_device(device)
            ms_step = (time.perf_counter() - t0) * 1000.0 / steps_gpu
            de_rel = abs(float(last["energy"]) - float(r0["energy"])) / max(float(r0["energy"]), 1e-18)
            throughput.append({"n": n_gpu, "steps": steps_gpu, "engine": str(s.solver_engine), "dtype": str(s.dtype_label), "fps": round(1000.0 / max(ms_step, 1e-9), 2), "ms_step": round(ms_step, 3), "peak_vram_mb": round(float(s.peak_vram_mb()), 2), "div_inf": float(last["div_inf"]), "de_rel": de_rel})
            del s; gd.release_and_reset_vram(device)
    cufft_ref = run_gpu_cufft_baseline_suite(device, quick=quick, force_fp32=force_fp32, precision=precision)
    return {"parity": parity, "throughput": throughput, "cufft_rk4_baseline": cufft_ref}


def _print_summary_table(report: dict[str, Any]) -> None:
    hw = report["hardware"]
    print(f"\n=== RT-TURB-NS Full Benchmark ({hw['os']} / {hw['arch']} / {hw['device_name']} / {hw['kernel_engine']}) ===")
    if "gpu" in report:
        print("\n[GPU Parity vs Rust CPU FP64]")
        for p in report["gpu"]["parity"]:
            print(f"  {p['n']}^3 [{p['engine']:16s}]: L2_step1={p['l2_step1']:.2e}  L2_3step={p['l2_3step']:.2e}  div={p['div_gpu']:.2e}  dE/E={p['de_rel']:.2e}")
        print("\n[GPU Roofline Throughput]")
        for g in report["gpu"]["throughput"]:
            print(f"  {g['n']:3d}^3 [{g['engine']:16s}]: {g['fps']:7.1f} FPS ({g['ms_step']:6.2f} ms/step)  VRAM={g['peak_vram_mb']:6.1f} MB  div={g['div_inf']:.2e}")
        print("\n[GPU cuFFT RK4 1:1 Baseline (Same GPU)]")
        for b in report["gpu"].get("cufft_rk4_baseline", []):
            print(f"  {b['n']:3d}^3 [{b['engine']:16s}]: {b['fps']:7.1f} FPS ({b['ms_step']:6.2f} ms/step)  VRAM={b['peak_vram_mb']:6.1f} MB  div={b['div_inf']:.2e}")
    if "tier1" in report:
        t1 = report["tier1"]
        tgv, abc = t1["tgv_3d_re1600_8cubed"], t1["abc_beltrami"]
        print(f"\n[Tier 1] TGV 8^3: {tgv['fps']:.1f} FPS  L2={tgv['l2_error_vs_3d_ref']:.5f}  div={tgv['div_inf']:.2e} | ABC dE/E={abc['de_rel']:.2e} dH/H={abc['dh_rel']:.2e}")
    if "tier3" in report:
        c = report["tier3"]["cases"]
        tag = "real STL" if report["tier3"].get("dataset_mode") == "real_stl" else "synthetic 8^3 control"
        print(f"[Tier 3 — {tag}] Wake L2={c['cylinder_wake_re3900']['l2_error_vs_3d_ref']:.4f} (a={c['cylinder_wake_re3900']['alpha']:.3f}) | Hump L2={c['nasa_wall_hump_re936000']['l2_error_vs_3d_ref']:.4f} (a={c['nasa_wall_hump_re936000']['alpha']:.3f})")
    if "tier5" in report:
        t5 = report["tier5"]
        print("\n[Tier 5A Periodic TGV]")
        for r in t5["regime_5a_periodic_tgv"]:
            print(f"  {r['n']:2d}^3 [{r['solver_engine']:15s}]: {r['rt_fps']:7.1f} FPS ({r['rt_step_ms']:6.3f} ms vs FFT {r['fft_step_ms']:6.3f} ms)  L2={r['l2_err']:.6f}  div={r['div_inf']:.2e}")
        print("[Tier 5B Aniso Wall AMG A=100]")
        for r in t5["regime_5b_aniso_wall_a100"]:
            print(f"  {r['n']:2d}^3: setup={r['amg_setup_ms']:.4f} ms  solve={r['amg_solve_ms']:.3f} ms ({r['amg_iters']} it) vs CG {r['cg_ms']:.3f} ms ({r['cg_iters']} it)")
        print("[Tier 5C STL Obstacle Wake]")
        for r in t5["regime_5c_stl_obstacle_wake"]:
            print(f"  {r['n']:2d}^3: {r['rt_fps']:7.1f} FPS ({r['rt_step_ms']:6.3f} ms vs FFT {r['fft_step_ms']:6.3f} ms)  RAM={r['bytes_per_active_dof_rt']:6.2f} B/DOF (FFT {r['bytes_per_dof_fft']:6.2f})")
        cx = t5["crossovers"]
        print(f"Crossovers: N*_mem_5c={cx['N_star_mem_5c']}  N*_time_5a={cx['N_star_time_5a']}  N*_time_5c={cx['N_star_time_5c']}  alpha_5a={cx['scaling_exponent_5a']}")
    if "external" in report:
        ex = report["external"]
        tg, cb = ex["tgv_re1600"], ex["cbc_1971"]
        print(f"\n[External Published Benchmarks ({ex['n']}^3, closure={ex['closure_source']}, zero_posthoc_offset=True)]")
        print(f"  NASA TGV Re=1600 : RT Ek_L2={tg['rt_turb_ns']['ek_rel_l2']:.4f} eps_L2={tg['rt_turb_ns']['eps_rel_l2']:.4f} | Smag0.16 Ek_L2={tg['smagorinsky_les_cs016']['ek_rel_l2']:.4f} | Cs=0 Ek_L2={tg['underresolved_dns_cs0']['ek_rel_l2']:.4f}")
        print(f"  CBC-1971 Tunnel  : RT log10(t98/t171)={cb['rt_turb_ns']['spec_log10_rmse_t98']:.4f}/{cb['rt_turb_ns']['spec_log10_rmse_t171']:.4f} | Smag0.16={cb['smagorinsky_les_cs016']['spec_log10_rmse_t98']:.4f}/{cb['smagorinsky_les_cs016']['spec_log10_rmse_t171']:.4f}")
    print(f"\nTotal wall-clock: {report['total_wall_clock_s']:.2f} s | Saved: {report['saved_json']}\n")


def run_full_bench(
    device: str = "auto", quick: bool = False, gpu_only: bool = False,
    force_fp32: bool = False, log_path: Path | None = None, as_json: bool = False, precision: str = "auto",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    backend = SuperLeafBackend(device)
    resolved = backend.device
    has_gpu = resolved in (gd.GPU_VENDORS - {"vulkan"}) and backend.has_torch
    hw = {"os": platform.system(), "arch": platform.machine(), "cpus": os.cpu_count() or 1, "device": resolved, "device_name": gd.gpu_device_name(resolved), "kernel_engine": backend.kernel_engine, "force_fp32": force_fp32, "precision": precision, "has_gpu": has_gpu}
    report: dict[str, Any] = {"suite": "full_bench", "quick": quick, "hardware": hw}
    if has_gpu:
        report["gpu"] = _run_gpu_parity_and_throughput(resolved, quick=quick, force_fp32=force_fp32, precision=precision)
    if not gpu_only:
        report["tier1"] = run_tier1_suite(device=device, log_path=log_path)
        if not quick:
            report["tier2"] = run_tier2_jhtdb(device=device, log_path=log_path)
            report["tier3"] = run_tier3_aero(device=device, log_path=log_path)
            report["tier4"] = run_tier4_adversarial(device=device, log_path=log_path)
        report["tier5"] = run_tier5_scaling_crossover(device=device, log_path=log_path, full=(has_gpu and not quick), force_fp32=(force_fp32 or precision == "fp32"), precision=precision)
        if not quick:
            cal_file = Path("configs/calibrated_closure.json")
            cp, src = ClosureParams(), "default"
            if cal_file.exists():
                cal_cp, cal_data = load_calibrated_closure(cal_file)
                cp, src = (ClosureParams(), "default(calib_no_gain)") if cal_data.get("metrics", {}).get("no_gain", False) else (cal_cp, "calibrated")
            n_ext = 32 if has_gpu else 16
            report["external"] = {"n": n_ext, "closure_source": src, "tgv_re1600": run_ext_tgv_re1600(n=n_ext, device=device, precision=precision, closure_params=cp), "cbc_1971": run_ext_cbc_1971(n=n_ext, device=device, precision=precision, closure_params=cp)}
    report["total_wall_clock_s"] = round(time.perf_counter() - t0, 3)
    out_json = (log_path.parent / "last_full_bench.json") if log_path is not None else Path("logs/last_full_bench.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_json = out_json.with_suffix(".tmp")
    report["saved_json"] = str(out_json)
    tmp_json.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    tmp_json.replace(out_json)
    print(json.dumps(report, indent=2, sort_keys=True)) if as_json else _print_summary_table(report)
    return report
