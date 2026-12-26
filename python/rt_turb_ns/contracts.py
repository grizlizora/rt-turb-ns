"""Typed contracts and atomic experiment logging for RT-TURB-NS."""

from __future__ import annotations

import json
import platform
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from rt_turb_ns.gpu_device import SUPPORTED_DEVICES


@dataclass(frozen=True)
class SimConfig:
    """Immutable producer-consumer simulation contract shared across all solver stages."""

    nx: int
    ny: int
    nz: int
    reynolds: float
    seed: int = 42
    device: str = "auto"
    dtype: str = "float64"
    bc: str = "periodic"

    def validate(self) -> None:
        if min(self.nx, self.ny, self.nz) < 2:
            raise ValueError("Grid dimensions must be >= 2")
        if not np.isfinite(self.reynolds) or self.reynolds <= 0.0:
            raise ValueError("Reynolds number must be finite and > 0")
        if self.device not in SUPPORTED_DEVICES:
            raise ValueError(f"Unsupported device: {self.device}")


@dataclass(frozen=True)
class FieldContract:
    """Explicit (B, C, Nx, Ny, Nz) velocity tensor contract with NaN/Inf guard."""

    data: NDArray[np.float64]
    reynolds: float
    dt: float
    seed: int
    bc: str = "periodic"

    def validate(self) -> None:
        if self.data.ndim != 5 or self.data.shape[1] != 3:
            raise ValueError(f"Expected shape (B, 3, Nx, Ny, Nz), got {self.data.shape}")
        if not np.all(np.isfinite(self.data)):
            raise ValueError("FieldContract contains NaN or Inf values")
        if self.dt <= 0.0 or not np.isfinite(self.dt):
            raise ValueError("dt must be positive and finite")


@dataclass
class RunLog:
    """Atomic experiment record capturing full wall-clock, memory, spectrum, and baseline."""

    suite: str
    case: str
    solver: str
    grid: tuple[int, int, int]
    reynolds: float
    dt: float
    dtype: str
    seed: int
    device: str
    wall_clock_s: float
    step_ms: float
    fps: float
    peak_mem_mb: float
    l2_error: float
    spectrum_error: float
    div_inf: float
    enstrophy_drift: float
    rollout_steps: int
    obstacle_force: tuple[float, float, float] = (0.0, 0.0, 0.0)
    baseline_comparison: dict[str, Any] = field(default_factory=dict)
    git_sha: str = ""
    hardware: str = ""
    timestamp_utc: float = field(default_factory=time.time)

    def finalize_metadata(self) -> RunLog:
        if not self.hardware:
            self.hardware = f"{platform.system()}/{platform.machine()}"
        if not self.git_sha:
            try:
                out = subprocess.check_output(
                    ["git", "rev-parse", "--short", "HEAD"],
                    stderr=subprocess.DEVNULL,
                    text=True,
                )
                self.git_sha = out.strip()
            except (OSError, subprocess.SubprocessError):
                self.git_sha = "uncommitted"
        return self


def write_atomic_log(log: RunLog, path: Path) -> Path:
    """Append one atomic JSONL record via write+flush."""
    log.finalize_metadata()
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(asdict(log), sort_keys=True) + "\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
    return path
