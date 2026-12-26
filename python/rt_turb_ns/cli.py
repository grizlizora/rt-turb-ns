"""1-command CLI (`rt-turb-ns full-bench|solve|bench|ext|calibrate|serve|verify`, zero-Docker)."""

from __future__ import annotations

import argparse
import sys

from rt_turb_ns.cli_commands import (
    _cmd_bench,
    _cmd_calibrate,
    _cmd_ext,
    _cmd_full_bench,
    _cmd_serve,
    _cmd_solve,
    _cmd_verify,
)
from rt_turb_ns.gpu_device import SUPPORTED_DEVICES
from rt_turb_ns.gpu_solver import VALID_PRECISIONS


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rt-turb-ns", description="RT-TURB-NS structure-preserving DEC-Lamb-Cayley 3D Turbulence CLI")
    sub = p.add_subparsers(dest="command", required=True)
    ps = sub.add_parser("solve", help="Run structure-preserving DEC-Lamb-Cayley 3D Navier-Stokes solver")
    ps.add_argument("--mesh", default="periodic", help="Mesh mode ('periodic') or binary/ASCII .STL path")
    ps.add_argument("--n", type=int, default=8, help="Cubic grid resolution N")
    ps.add_argument("--re", type=float, default=1600.0, help="Reynolds number")
    ps.add_argument("--steps", type=int, default=4, help="Macro steps")
    ps.add_argument("--seed", type=int, default=42, help="Deterministic seed")
    ps.add_argument("--lx", type=float, default=None, help="Optional domain length Lx (default 2*pi)")
    ps.add_argument("--ly", type=float, default=None, help="Optional domain length Ly (default 2*pi)")
    ps.add_argument("--lz", type=float, default=None, help="Optional domain length Lz (default 2*pi)")
    ps.add_argument("--device", default="auto", choices=list(SUPPORTED_DEVICES))
    ps.add_argument("--fp32", action="store_true", help="Force native FP32 mode on GPU")
    ps.add_argument("--precision", default="auto", choices=list(VALID_PRECISIONS), help="GPU precision: auto|fp64|mixed|fp32")
    ps.add_argument("--vtk-out", default="", help="Optional .vti output path")
    ps.add_argument("--zarr-out", default="", help="Optional Zarr v3 output dir")
    ps.set_defaults(func=_cmd_solve)

    pb = sub.add_parser("bench", help="Run honest 1:1 benchmark tiers")
    pb.add_argument("--suite", default="tier1", help="Comma list: tier1,tier2,tier3,tier4,tier5,all")
    pb.add_argument("--device", default="auto", choices=list(SUPPORTED_DEVICES))
    pb.add_argument("--log-path", default="", help="Optional atomic JSONL log path")
    pb.add_argument("--full", action="store_true", help="Enable full 64^3 Tier 5 crossover sweep")
    pb.add_argument("--fp32", action="store_true", help="Force native FP32 mode on GPU")
    pb.add_argument("--precision", default="auto", choices=list(VALID_PRECISIONS), help="GPU precision: auto|fp64|mixed|fp32")
    pb.set_defaults(func=_cmd_bench)

    pf = sub.add_parser("full-bench", help="Run universal GPU parity/roofline + Tier 1-5 + external summary")
    pf.add_argument("--device", default="auto", choices=list(SUPPORTED_DEVICES))
    pf.add_argument("--quick", action="store_true", help="Fast smoke subset (Tier 1 + Tier 5 8..32)")
    pf.add_argument("--gpu-only", action="store_true", help="Run only GPU parity & 64^3/128^3 throughput")
    pf.add_argument("--fp32", action="store_true", help="Force native FP32 mode on GPU")
    pf.add_argument("--precision", default="auto", choices=list(VALID_PRECISIONS), help="GPU precision: auto|fp64|mixed|fp32")
    pf.add_argument("--log-path", default="", help="Optional atomic JSONL log path")
    pf.add_argument("--json", action="store_true", help="Emit full JSON instead of summary table")
    pf.set_defaults(func=_cmd_full_bench)

    pe = sub.add_parser("ext", help="Run external published NASA TGV Re=1600 & CBC-1971 benchmarks")
    pe.add_argument("--n", type=int, default=16, help="Cubic grid resolution N (16 or 32)")
    pe.add_argument("--device", default="auto", choices=list(SUPPORTED_DEVICES))
    pe.add_argument("--precision", default="auto", choices=list(VALID_PRECISIONS))
    pe.add_argument("--closure-json", default="", help="Optional SHA-256 calibrated closure JSON path")
    pe.set_defaults(func=_cmd_ext)

    pc = sub.add_parser("calibrate", help="Run zero-leakage 8-param closure calibration (CBC t42->98 only)")
    pc.add_argument("--n-train", type=int, default=16, help="Training grid resolution N")
    pc.add_argument("--n-eval", type=int, default=16, help="Blind evaluation grid resolution N")
    pc.add_argument("--device", default="cpu", choices=list(SUPPORTED_DEVICES))
    pc.add_argument("--out", default="configs/calibrated_closure.json", help="Output SHA-256 closure JSON")
    pc.add_argument("--json", action="store_true", help="Emit full JSON instead of summary table")
    pc.set_defaults(func=_cmd_calibrate)

    pv = sub.add_parser("serve", help="Run real local TCP binary RTNS streaming server")
    pv.add_argument("--protocol", default="rtns-tcp", choices=["rtns-tcp"])
    pv.add_argument("--host", default="127.0.0.1")
    pv.add_argument("--port", type=int, default=8815)
    pv.add_argument("--max-requests", type=int, default=0, help="Stop after N requests (0=forever)")
    pv.set_defaults(func=_cmd_serve)

    px = sub.add_parser("verify", help="Run all falsifiable oracles O1-O10 + SymPy/Z3 proofs")
    px.set_defaults(func=_cmd_verify)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
