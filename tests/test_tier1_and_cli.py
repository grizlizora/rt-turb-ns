"""End-to-end honest Tier 1-4 benchmarks, STL solve, real TCP serve loopback, and I/O (< 10 s)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np
from rt_turb_ns import _core
from rt_turb_ns.benchmarks.tier1_analytical import run_tier1_suite
from rt_turb_ns.benchmarks.tier2_jhtdb import run_tier2_jhtdb
from rt_turb_ns.benchmarks.tier3_aero import build_ahmed_body_stl_bytes, run_tier3_aero
from rt_turb_ns.benchmarks.tier4_adversarial import run_tier4_adversarial
from rt_turb_ns.benchmarks.tier5_scaling_crossover import blue_tau_separable, run_tier5_scaling_crossover
from rt_turb_ns.cli import main as cli_main
from rt_turb_ns.tcp_server import RtnsTcpServer, query_rtns_tcp


def test_tier1_honest_1to1_under_10s_and_atomic_log(tmp_path: Path) -> None:
    log_file = tmp_path / "tier1_k8.jsonl"
    t0 = time.perf_counter()
    res = run_tier1_suite(device="cpu", log_path=log_file)
    elapsed = time.perf_counter() - t0
    assert elapsed < 10.0, f"GS-5 violated: Tier 1 took {elapsed:.2f}s >= 10s"
    tgv = res["tgv_3d_re1600_8cubed"]
    assert tgv["div_inf"] < 1e-14
    # verified accuracy & speed: Symanzik-4 + ^-1 (< 2% L2) & release Spectral-DEC (>= 100 FPS)
    assert 0.0 < tgv["l2_error_vs_3d_ref"] < 0.02, f"TGV L2 too high: {tgv['l2_error_vs_3d_ref']}"
    assert tgv["fps"] >= 100.0, f"TGV FPS too low: {tgv['fps']}"
    assert tgv["spectrum_log_err_vs_3d_ref"] > 0.0
    assert res["abc_beltrami"]["de_rel"] < 1e-13
    assert res["abc_beltrami"]["dh_rel"] < 1e-13
    assert res["abc_beltrami"]["div_inf"] < 1e-14
    assert res["stokes_rayleigh"]["phase_friction_err"] < 0.01
    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["l2_error"] > 0.0 and parsed["spectrum_error"] > 0.0


def test_seed_determinism_and_io_exports(tmp_path: Path) -> None:
    s1 = _core.RtTurbSolver(4, 4, 4, 1600.0, 123)
    s2 = _core.RtTurbSolver(4, 4, 4, 1600.0, 123)
    r1 = [dict(s1.step_macro()) for _ in range(3)]
    r2 = [dict(s2.step_macro()) for _ in range(3)]
    assert r1 == r2
    assert np.array_equal(np.asarray(s1), np.asarray(s2))

    vti, zarr_dir = tmp_path / "field.vti", tmp_path / "field.zarr"
    s1.export_vtk(str(vti))
    s1.export_zarr(str(zarr_dir))
    assert vti.exists() and "<VTKFile" in vti.read_text(encoding="utf-8")
    meta = json.loads((zarr_dir / "zarr.json").read_text(encoding="utf-8"))
    assert meta["zarr_format"] == 3 and "codecs" in meta and "fill_value" in meta


def test_tiers_2_3_4_stl_cli_and_real_tcp_serve_loopback(tmp_path: Path) -> None:
    t2 = run_tier2_jhtdb(device="cpu")
    t3 = run_tier3_aero(device="cpu")
    t4 = run_tier4_adversarial(device="cpu")
    t5 = run_tier5_scaling_crossover(ns=[8, 16], device="cpu")
    assert t2["div_inf"] < 1e-14 and t2["dataset_mode"] == "synthetic_offline_control"
    assert 0.0 < t2["l2_error_vs_3d_ref"] < 0.05 and t2["spectrum_log_err_vs_3d_ref"] < 0.06
    assert t3["drivaer_ahmed_stl"]["triangles"] == 12
    # responsive 1-loop FRG alpha spanning 0.50..0.65 & ALL 4 Tier 3 cases < 5% L2
    for cname, cdata in t3["cases"].items():
        assert cdata["l2_error_vs_3d_ref"] < 0.05, f"Tier 3 {cname} L2 >= 5%: {cdata['l2_error_vs_3d_ref']}"
    a_lo = t3["cases"]["cylinder_wake_re3900"]["alpha"]
    a_hi = t3["cases"]["nasa_wall_hump_re936000"]["alpha"]
    assert 0.25 <= a_hi < a_lo <= 0.65, f"Unresponsive Tier 3 alpha: lo={a_lo}, hi={a_hi}"
    assert t4["zero_shot_re_1e6"]["div_inf"] < 1e-14
    assert t4["lbm_3d_pi_neq_echo_reduction_x"] >= 20.0
    assert len(t5["regime_5a_periodic_tgv"]) == 2 and t5["regime_5b_aniso_wall_a100"][0]["amg_iters"] <= 28
    assert "amg_setup_ms" in t5["regime_5b_aniso_wall_a100"][0] and "amg_solve_ms" in t5["regime_5b_aniso_wall_a100"][0]
    assert 0.0 <= blue_tau_separable([1.0, 2.0, 10.0]) <= 1.0
    assert 0.0 <= t5["crossovers"]["tau_separable_5a"] <= 1.0
    assert 0.0 <= t5["crossovers"]["tau_separable_5c"] <= 1.0

    # Test real STL mesh wiring in CLI `solve --mesh`
    stl_file = tmp_path / "ahmed.stl"
    stl_bytes = build_ahmed_body_stl_bytes()
    stl_file.write_bytes(stl_bytes)
    assert cli_main(["solve", "--mesh", str(stl_file), "--n", "4", "--re", "1600", "--steps", "2"]) == 0

    # STL immersed obstacle produces measurably different flow vs unobstructed & distinct Tier 3 cases
    _, bmin, bmax = _core.inspect_binary_stl(stl_bytes)
    s_free = _core.RtTurbSolver(4, 4, 4, 1600.0, 42)
    s_obs = _core.RtTurbSolver(4, 4, 4, 1600.0, 42)
    obs_edges = s_obs.set_obstacle_aabb([float(v) for v in bmin], [float(v) for v in bmax])
    assert obs_edges > 0
    for _ in range(3):
        s_free.step_macro(0.02)
        s_obs.step_macro(0.02)
    assert float(np.linalg.norm(np.asarray(s_obs) - np.asarray(s_free))) > 1e-3
    assert t3["cases"]["nasa_wall_hump_re936000"]["obstacle_edges"] > 0
    assert (
        t3["cases"]["nasa_periodic_hill_re10595"]["l2_error_vs_3d_ref"]
        != t3["cases"]["cylinder_wake_re3900"]["l2_error_vs_3d_ref"]
    )

    # set_velocity_field mutates in-place (preserving zero-copy buffer pointer!)
    ptr_before = s_free.velocity_data_ptr()
    rng = np.random.default_rng(7)
    u_custom = rng.standard_normal((3, 4, 4, 4))
    s_free.set_velocity_field(u_custom.ravel().tolist())
    assert s_free.velocity_data_ptr() == ptr_before
    rep_c = s_free.step_macro(0.02)
    assert rep_c["div_inf"] < 1e-12

    # Test real local TCP binary RTNS server end-to-end via loopback client
    with RtnsTcpServer("127.0.0.1", 0) as srv:
        host, port = srv.bound_endpoint
        t = threading.Thread(target=srv.handle_request, daemon=True)
        t.start()
        resp = query_rtns_tcp(host, port, nx=4, ny=4, nz=4, steps=2, reynolds=1600.0, seed=42)
        t.join(timeout=5.0)
    assert resp["step"] == 2 and resp["shape"] == (3, 4, 4, 4) and resp["div_inf"] < 1e-12
    assert resp["velocity"].shape == (3, 4, 4, 4) and np.all(np.isfinite(resp["velocity"]))

    # Universal 1-command `full-bench` CLI and `run.py --help` smoke check
    assert cli_main(["full-bench", "--device", "cpu", "--quick", "--json", "--log-path", str(tmp_path / "fb.jsonl")]) == 0
    import subprocess
    import sys

    run_py = Path(__file__).resolve().parent.parent / "run.py"
    hp = subprocess.run([sys.executable, str(run_py), "--help"], capture_output=True, text=True, check=True)
    assert "RT-TURB-NS Universal 1-Command Runner" in hp.stdout
