#!/usr/bin/env python3
"""Universal 1-command runner for RT-TURB-NS (macOS / Linux / Windows / Colab, all GPUs & CPUs).
Zero external dependencies (stdlib-only): auto-bootstraps venv or preserves Colab CUDA PyTorch."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HELP_TEXT = """RT-TURB-NS Universal 1-Command Runner (`python3 run.py [options]`)

Default (no args): builds release core if needed and runs full benchmark summary table.
  --quick            Fast smoke benchmark (Tier 1 + Tier 5 8^3..32^3)
  --gpu              GPU parity (16^3/32^3) & throughput (64^3/128^3) only
  --fp32             Force native FP32 mode on GPU (60+ FPS at 128^3 on L4)
  --precision <p>    GPU precision mode: auto|fp64|mixed|fp32 (default: auto)
  --device <dev>     auto|cpu|cuda|rocm|xpu|mps|dml|vulkan (default: auto)
  --json             Print full JSON payload instead of summary table
  --verify           Run all falsifiable oracles O1-O10 + SymPy/Z3 proofs
  --calibrate [args] Run zero-leakage 8-param closure calibration (CBC t42->98)
  --external [args]  Run external NASA TGV Re=1600 & CBC-1971 benchmarks
  --solve [args...]  Forward to `rt-turb-ns solve ...`
  --serve [args...]  Forward to `rt-turb-ns serve ...`
  --bench [args...]  Forward to `rt-turb-ns bench ...`
  --rebuild          Force Rust release rebuild before running
  -h, --help         Show this help and exit
"""


def _is_colab() -> bool:
    return "COLAB_RELEASE_TAG" in os.environ or Path("/content").is_dir()


def _venv_python() -> Path:
    return ROOT / (".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python")


def _in_local_venv() -> bool:
    vp = _venv_python()
    try:
        return vp.exists() and Path(sys.executable).resolve() == vp.resolve()
    except OSError:
        return False


def _extend_path() -> None:
    extra = [str(Path.home() / ".cargo" / "bin"), str(Path.home() / ".local" / "bin")]
    cur = os.environ.get("PATH", "")
    os.environ["PATH"] = os.pathsep.join([p for p in extra if p not in cur] + [cur])


def _ensure_local_venv_and_reexec(argv: list[str]) -> None:
    if _is_colab() or _in_local_venv():
        return
    vp = _venv_python()
    if not vp.exists():
        uv = shutil.which("uv")
        if uv is None:
            return
        subprocess.run([uv, "venv", "--python", "3.12", str(ROOT / ".venv")], cwd=ROOT, check=True)
        subprocess.run([uv, "pip", "install", "--python", str(vp), "-e", ".[dev]"], cwd=ROOT, check=True)
    cmd = [str(vp), str(Path(__file__).resolve()), *argv]
    if os.name == "nt":
        raise SystemExit(subprocess.call(cmd, cwd=ROOT))
    os.execv(str(vp), cmd)


def _core_ready() -> bool:
    importlib.invalidate_caches()
    if importlib.util.find_spec("rt_turb_ns._core") is not None:
        return True
    pkg_dir = ROOT / "python" / "rt_turb_ns"
    if any(pkg_dir.glob("_core*.so")) or any(pkg_dir.glob("_core*.pyd")):
        if str(ROOT / "python") not in sys.path:
            sys.path.insert(0, str(ROOT / "python"))
        importlib.invalidate_caches()
        return importlib.util.find_spec("rt_turb_ns._core") is not None
    return False


def _ensure_rust_and_build(force_rebuild: bool) -> None:
    if not force_rebuild and _core_ready():
        return
    _extend_path()
    if shutil.which("cargo") is None:
        if os.name == "nt":
            raise RuntimeError("Rust cargo not found; install via https://rustup.rs and re-run.")
        subprocess.run(["sh", "-c", "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y"], check=True)
        _extend_path()
    if _is_colab() or not _in_local_venv():
        for pkg in ("numpy", "sympy", "maturin"):
            if importlib.util.find_spec(pkg) is None:
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)
        with tempfile.TemporaryDirectory() as td:
            subprocess.run([sys.executable, "-m", "maturin", "build", "--release", "-i", sys.executable, "-o", td], cwd=ROOT, check=True)
            wheels = sorted(Path(td).glob("*.whl"))
            if not wheels:
                raise RuntimeError("maturin build produced no wheel")
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--force-reinstall", "--no-deps", str(wheels[0])], check=True)
    else:
        uv = shutil.which("uv")
        if uv is not None:
            subprocess.run([uv, "run", "maturin", "develop", "--release"], cwd=ROOT, check=True)
        else:
            subprocess.run([sys.executable, "-m", "maturin", "develop", "--release"], cwd=ROOT, check=True)


def _parse_dispatch(argv: list[str]) -> tuple[bool, list[str]]:
    rebuild = "--rebuild" in argv
    clean = [tok for tok in argv if tok != "--rebuild"]
    if not clean:
        return rebuild, ["full-bench", "--device", "auto"]
    head = clean[0]
    if head in {"--solve", "--serve", "--bench", "--calibrate"}:
        return rebuild, [head.lstrip("-"), *clean[1:]]
    if head == "--external":
        return rebuild, ["ext", *clean[1:]]
    if head in {"solve", "serve", "bench", "verify", "full-bench", "ext", "calibrate"}:
        return rebuild, clean
    if head == "--verify":
        return rebuild, ["verify"]
    return rebuild, ["full-bench", *("--gpu-only" if tok == "--gpu" else tok for tok in clean)]


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if any(tok in {"-h", "--help"} for tok in raw[:1]):
        print(HELP_TEXT.rstrip())
        return 0
    _ensure_local_venv_and_reexec(raw)
    os.chdir(ROOT)
    rebuild, cli_args = _parse_dispatch(raw)
    _ensure_rust_and_build(rebuild)
    _core_ready()
    from rt_turb_ns.cli import main as cli_main

    return int(cli_main(cli_args))


if __name__ == "__main__":
    raise SystemExit(main())
