"""Command handlers for `rt-turb-ns` CLI (`solve`, `bench`, `full-bench`, `ext`, `calibrate`, `serve`, `verify`)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from rt_turb_ns import _core
from rt_turb_ns.benchmarks.calibrate_closure import run_closure_calibration
from rt_turb_ns.benchmarks.ext_cbc_bench import run_ext_cbc_1971
from rt_turb_ns.benchmarks.ext_tgv_bench import run_ext_tgv_re1600
from rt_turb_ns.benchmarks.full_bench import run_full_bench
from rt_turb_ns.benchmarks.tier1_analytical import run_tier1_suite
from rt_turb_ns.benchmarks.tier2_jhtdb import run_tier2_jhtdb
from rt_turb_ns.benchmarks.tier3_aero import run_tier3_aero
from rt_turb_ns.benchmarks.tier4_adversarial import run_tier4_adversarial
from rt_turb_ns.benchmarks.tier5_scaling_crossover import run_tier5_scaling_crossover
from rt_turb_ns.closure_params import ClosureParams, load_calibrated_closure
from rt_turb_ns.gpu_kernels import SuperLeafBackend
from rt_turb_ns.gpu_solver import GpuSpectralDecSolver, create_solver
from rt_turb_ns.symbolic_proofs import verify_all_symbolic_invariants
from rt_turb_ns.tcp_server import RtnsTcpServer


def _cmd_solve(args: argparse.Namespace) -> int:
    backend = SuperLeafBackend(args.device)
    solver = create_solver(
        args.n, args.re, seed=args.seed, device=args.device,
        lx=args.lx, ly=args.ly, lz=args.lz, force_fp32=args.fp32, precision=getattr(args, "precision", "auto"),
    )
    mesh_info: dict[str, Any] = {"mode": args.mesh}
    if args.mesh != "periodic":
        mesh_path = Path(args.mesh)
        if not mesh_path.exists():
            raise FileNotFoundError(f"Mesh STL not found: {mesh_path}")
        tris, bmin, bmax = _core.inspect_stl(mesh_path.read_bytes())
        obs_edges = solver.set_obstacle_aabb([float(v) for v in bmin], [float(v) for v in bmax])
        mesh_info = {
            "mode": "stl", "path": str(mesh_path), "triangles": tris, "obstacle_edges": obs_edges,
            "bmin": [round(float(v), 4) for v in bmin], "bmax": [round(float(v), 4) for v in bmax],
        }
    t0, last = time.perf_counter(), {}
    for _ in range(args.steps):
        last = dict(solver.step_macro())
    elapsed = time.perf_counter() - t0
    if args.vtk_out or args.zarr_out:
        io_solver = solver
        if isinstance(solver, GpuSpectralDecSolver):
            io_solver = _core.RtTurbSolver(args.n, args.n, args.n, args.re, args.seed)
            solver.sync_to_cpu(io_solver)
        if args.vtk_out:
            io_solver.export_vtk(args.vtk_out)
        if args.zarr_out:
            io_solver.export_zarr(args.zarr_out)
    payload = {
        "cmd": "solve", "mesh": mesh_info, "backend": backend.info().__dict__,
        "solver_engine": str(solver.solver_engine), "dtype": str(solver.dtype_label),
        "peak_vram_mb": round(float(solver.peak_vram_mb()), 3),
        "grid": [args.n, args.n, args.n], "re": args.re, "steps": args.steps,
        "wall_clock_s": round(elapsed, 6), "fps": round(args.steps / max(elapsed, 1e-9), 2), "final": last,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    suites = {s.strip().lower() for s in args.suite.split(",") if s.strip()}
    log_path = Path(args.log_path) if args.log_path else None
    results: dict[str, Any] = {}
    if suites & {"tier1", "tgv", "all"}:
        results["tier1"] = run_tier1_suite(device=args.device, log_path=log_path)
    if suites & {"tier2", "jhtdb", "all"}:
        results["tier2"] = run_tier2_jhtdb(device=args.device, log_path=log_path)
    if suites & {"tier3", "hills", "drivaer", "all"}:
        results["tier3"] = run_tier3_aero(device=args.device, log_path=log_path)
    if suites & {"tier4", "adversarial", "all"}:
        results["tier4"] = run_tier4_adversarial(device=args.device, log_path=log_path)
    if suites & {"tier5", "scaling", "crossover", "all"}:
        prec = getattr(args, "precision", "auto")
        results["tier5"] = run_tier5_scaling_crossover(
            device=args.device, log_path=log_path, full=args.full,
            force_fp32=(args.fp32 or prec == "fp32"), precision=prec,
        )
    print(json.dumps(results, indent=2, sort_keys=True))
    return 0


def _cmd_full_bench(args: argparse.Namespace) -> int:
    log_path = Path(args.log_path) if args.log_path else None
    run_full_bench(
        device=args.device, quick=args.quick, gpu_only=args.gpu_only,
        force_fp32=args.fp32, log_path=log_path, as_json=args.json,
        precision=getattr(args, "precision", "auto"),
    )
    return 0


def _cmd_ext(args: argparse.Namespace) -> int:
    cp = load_calibrated_closure(Path(args.closure_json))[0] if args.closure_json else ClosureParams()
    out = {
        "cmd": "ext", "n": args.n,
        "tgv_re1600": run_ext_tgv_re1600(n=args.n, device=args.device, precision=args.precision, closure_params=cp),
        "cbc_1971": run_ext_cbc_1971(n=args.n, device=args.device, precision=args.precision, closure_params=cp),
    }
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    rep = run_closure_calibration(
        n_train=args.n_train, n_eval=args.n_eval, device=args.device,
        out_path=Path(args.out) if args.out else None, print_table=(not args.json),
    )
    if args.json:
        print(json.dumps(rep, indent=2, sort_keys=True))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    with RtnsTcpServer(args.host, args.port) as srv:
        host, port = srv.bound_endpoint
        print(json.dumps({"cmd": "serve", "protocol": args.protocol, "endpoint": f"{host}:{port}", "status": "listening"}, sort_keys=True), flush=True)
        if args.max_requests > 0:
            for _ in range(args.max_requests):
                srv.handle_request()
        else:
            srv.serve_forever()
    return 0


def _cmd_verify(_args: argparse.Namespace) -> int:
    out = {
        "o1_o3": dict(_core.run_oracle_o1_o3()),
        "o4_o7": dict(_core.run_oracle_o4_o7()),
        "o8_o10": dict(_core.run_oracle_o8_o10()),
        "symbolic": verify_all_symbolic_invariants().__dict__,
    }
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0
