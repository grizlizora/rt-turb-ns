"""Verification Suite for External Published CFD Benchmarks & 8-Param Closure Calibration."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from rt_turb_ns import _core
from rt_turb_ns.benchmarks.calibrate_closure import run_closure_calibration
from rt_turb_ns.benchmarks.ext_cbc_bench import run_ext_cbc_1971
from rt_turb_ns.benchmarks.ext_tgv_bench import run_ext_tgv_re1600
from rt_turb_ns.benchmarks.ref_cbc_1971 import (
    CBC_1971_TABLE3,
    CBC_DT_12_SIM,
    CBC_DT_23_SIM,
    CBC_RE_SIM,
    synthesize_cbc_t42_field,
)
from rt_turb_ns.benchmarks.ref_tgv_re1600 import (
    TGV_RE1600_512_PEAK,
    TGV_RE1600_512_TABLE,
    interp_tgv_ref,
)
from rt_turb_ns.closure_params import (
    CLOSURE_BOUNDS,
    ClosureParams,
    load_calibrated_closure,
    save_calibrated_closure,
)


def test_published_reference_tables_and_cbc_div_free_ic() -> None:
    assert len(TGV_RE1600_512_TABLE) == 41
    assert math.isclose(TGV_RE1600_512_TABLE[0][1], 0.125, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(TGV_RE1600_512_PEAK[0], 8.97, abs_tol=1e-9)
    assert math.isclose(TGV_RE1600_512_PEAK[2], 0.0128575282, rel_tol=1e-7)
    ek_i, eps_i, _ = interp_tgv_ref(np.array([0.0, 9.0, 19.99]))
    assert math.isclose(float(ek_i[0]), 0.125, abs_tol=1e-12)
    assert float(eps_i[1]) > 0.0125 and float(ek_i[2]) < 0.025

    assert len(CBC_1971_TABLE3) == 20
    assert math.isclose(CBC_RE_SIM, 1316.249577, rel_tol=1e-5)
    assert 0.70 < CBC_DT_12_SIM < 0.72 and 0.91 < CBC_DT_23_SIM < 0.94

    n = 16
    u0 = synthesize_cbc_t42_field(n, seed=42)
    assert u0.shape == (3, n, n, n) and np.all(np.isfinite(u0))
    kf = np.fft.fftfreq(n, d=1.0 / n)
    kx, ky, kz = np.meshgrid(kf, kf, kf, indexing="ij")
    uh = np.fft.fftn(u0, axes=(1, 2, 3))
    div_inf = float(np.max(np.abs(np.fft.ifftn(1j * (kx * uh[0] + ky * uh[1] + kz * uh[2])).real)))
    assert div_inf < 1e-12, f"CBC t*=42 IC not divergence-free: {div_inf}"


def test_closure_params_bounds_rust_roundtrip_and_sha256_tamper(tmp_path: Path) -> None:
    clamped = ClosureParams(c_eddy=9.0, c_cap=-1.0, c_mem=1.0, rd_0=0.0, c_spin=99.0, theta_0=-2.0, c_chaos=5.0, max_atten=0.9).clamp_valid()
    for val, (lo, hi) in zip(clamped.to_list(), CLOSURE_BOUNDS, strict=True):
        assert lo <= val <= hi

    solver = _core.RtTurbSolver(8, 8, 8, 1600.0, 42)
    assert solver.closure_params() == ClosureParams().to_list()
    custom = ClosureParams(c_eddy=0.14, c_cap=0.05, c_mem=2e-4, rd_0=2.0, c_spin=1.2, theta_0=0.18, c_chaos=0.6, max_atten=0.12)
    solver.set_closure_params(custom.to_list())
    assert np.allclose(solver.closure_params(), custom.to_list(), atol=1e-15)

    p = tmp_path / "closure.json"
    saved = save_calibrated_closure(p, custom, {"no_gain": False}, {"zero_posthoc_offset": True})
    assert len(str(saved["sha256"])) == 64
    loaded, data = load_calibrated_closure(p)
    assert loaded == custom and data["protocol"]["zero_posthoc_offset"] is True

    raw = json.loads(p.read_text(encoding="utf-8"))
    raw["params"]["c_eddy"] = 0.25
    p.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        load_calibrated_closure(p)


def test_external_cfd_smoke_and_zero_leakage_calibration(tmp_path: Path) -> None:
    tgv = run_ext_tgv_re1600(n=16, dt=0.05, device="cpu", t_end=2.0, eval_baselines=True)
    assert tgv["zero_posthoc_offset"] is True
    for key in ("rt_turb_ns", "smagorinsky_les_cs016", "underresolved_dns_cs0"):
        assert math.isfinite(tgv[key]["ek_rel_l2"]) and tgv[key]["zero_posthoc_offset"] is True

    cbc = run_ext_cbc_1971(n=16, device="cpu", n_steps_12=12, n_steps_23=14, eval_baselines=True)
    assert cbc["zero_posthoc_offset"] is True
    for key in ("rt_turb_ns", "smagorinsky_les_cs016", "underresolved_dns_cs0"):
        assert math.isfinite(cbc[key]["spec_log10_rmse_t98"]) and math.isfinite(cbc[key]["spec_log10_rmse_t171"])

    cal_path = tmp_path / "calibrated_closure.json"
    rep = run_closure_calibration(
        n_train=8, n_eval=8, device="cpu", out_path=cal_path, rounds=1,
        n_steps_12=8, n_steps_23=10, print_table=False,
    )
    assert cal_path.exists() and len(rep["sha256"]) == 64
    assert rep["zero_posthoc_offset"] is True and isinstance(rep["no_gain"], bool)
    assert rep["shuffle_canary"]["canary_degraded"] is True
    loaded, _ = load_calibrated_closure(cal_path)
    assert loaded.to_dict() == rep["calibrated_params"]
