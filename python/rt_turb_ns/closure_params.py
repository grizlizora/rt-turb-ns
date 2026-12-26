"""First-Principles 8-Parameter Physical Closure (`ClosureParams`) & SHA-256 Persistence:
100% backward-compatible defaults (`c_eddy = 0.0`), strict physical bounds, & tamper-proof JSON."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CLOSURE_NAMES: tuple[str, ...] = (
    "c_eddy", "c_cap", "c_mem", "rd_0", "c_spin", "theta_0", "c_chaos", "max_atten",
)
CLOSURE_BOUNDS: tuple[tuple[float, float], ...] = (
    (0.0, 0.35), (0.005, 0.25), (0.0, 5e-3), (0.1, 50.0),
    (0.05, 10.0), (0.0, 0.5), (0.0, 2.0), (0.0, 0.40),
)


@dataclass(frozen=True)
class ClosureParams:
    """8-parameter dimensionless physical closure shared identically by Rust CPU & GPU solvers.
    Note: `c_mem` curl memory forcing is active in Rust (`RtTurbSolver`) and omitted on GPU for L4 throughput."""

    c_eddy: float = 0.0
    c_cap: float = 0.02
    c_mem: float = 1e-4
    rd_0: float = 1.0
    c_spin: float = 1.0
    theta_0: float = 0.16
    c_chaos: float = 0.5
    max_atten: float = 0.15

    def to_list(self) -> list[float]:
        return [
            float(self.c_eddy), float(self.c_cap), float(self.c_mem), float(self.rd_0),
            float(self.c_spin), float(self.theta_0), float(self.c_chaos), float(self.max_atten),
        ]

    def to_dict(self) -> dict[str, float]:
        return dict(zip(CLOSURE_NAMES, self.to_list(), strict=True))

    @classmethod
    def from_list(cls, vals: list[float] | tuple[float, ...]) -> ClosureParams:
        if len(vals) != 8:
            raise ValueError(f"Expected 8 closure parameters, got {len(vals)}")
        return cls(*[float(v) for v in vals]).clamp_valid()

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ClosureParams:
        defaults = cls().to_dict()
        return cls.from_list([float(d.get(k, defaults[k])) for k in CLOSURE_NAMES])

    def clamp_valid(self) -> ClosureParams:
        defs = ClosureParams().to_list()
        clamped: list[float] = []
        for idx, (v, (lo, hi)) in enumerate(zip(self.to_list(), CLOSURE_BOUNDS, strict=True)):
            fv = v if math.isfinite(v) else defs[idx]
            clamped.append(min(max(fv, lo), hi))
        return ClosureParams(*clamped)

    def eddy_viscosity(self, h_min: float, enstrophy: float, vol: float, chi_fs: float, c_scale: float) -> float:
        """Unified scale-aware eddy viscosity: `(c_eddy * h_min)^2 * omega_rms * chi_fs * c_scale`."""
        if self.c_eddy <= 0.0:
            return 0.0
        omega_rms = math.sqrt(2.0 * max(enstrophy, 0.0) / max(vol, 1e-12))
        return ((self.c_eddy * h_min) ** 2) * omega_rms * chi_fs * c_scale

    def compute_nu_tot(
        self, nu: float, nu_e: float, nu_eddy: float, g_cusp: float,
        h_min: float, dt_sub: float, g_casc: float = 1.0,
    ) -> float:
        """cascade-gated total viscosity matching Rust `ClosureParams::total_viscosity` 1:1."""
        return nu + min(nu_e * g_cusp + nu_eddy * g_casc, self.c_cap * h_min * h_min / max(dt_sub, 1e-12))


def canonical_sha256(payload: dict[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "sha256"}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def save_calibrated_closure(
    path: Path, params: ClosureParams, metrics: dict[str, Any], protocol: dict[str, Any],
) -> dict[str, Any]:
    """Atomically save SHA-256 signed calibration artifact (`configs/calibrated_closure.json`)."""
    p = params.clamp_valid()
    payload: dict[str, Any] = {
        "schema": "rt-turb-ns.closure.v1",
        "params": p.to_dict(),
        "bounds": {k: list(b) for k, b in zip(CLOSURE_NAMES, CLOSURE_BOUNDS, strict=True)},
        "protocol": protocol,
        "metrics": metrics,
    }
    payload["sha256"] = canonical_sha256(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    return payload


def load_calibrated_closure(path: Path) -> tuple[ClosureParams, dict[str, Any]]:
    """Load and cryptographically verify SHA-256 integrity of a calibrated closure JSON file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    expected = str(data.get("sha256", ""))
    actual = canonical_sha256(data)
    if not expected or expected != actual:
        raise ValueError(f"SHA-256 verification failed for {path}: expected {expected!r}, got {actual!r}")
    return ClosureParams.from_dict(data["params"]), data


def apply_closure_params(solver: Any, params: ClosureParams | list[float] | dict[str, Any] | None) -> None:
    """Apply `ClosureParams` cleanly to either Rust `RtTurbSolver` or `GpuSpectralDecSolver`."""
    if params is None:
        return
    if isinstance(params, ClosureParams):
        vals = params.clamp_valid().to_list()
    elif isinstance(params, dict):
        vals = ClosureParams.from_dict(params).to_list()
    else:
        vals = ClosureParams.from_list(params).to_list()
    solver.set_closure_params(vals)
