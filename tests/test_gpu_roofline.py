"""Unit Tests: PicardGovernor, CUDAGraph guards/invalidation/fallback, GpuLambWorkspace
views, Parseval diagnostics, FSAL Strang 1:1 Rust parity, & 3-step FSAL mixed defect correction."""

from __future__ import annotations

import importlib.util
import sys
import types
from typing import Any

import numpy as np
import pytest
from rt_turb_ns import _core
from rt_turb_ns.benchmarks.baselines import relative_l2_error
from rt_turb_ns.gpu_chaos_governor import PicardGovernor, compute_chaos_atten_gpu
from rt_turb_ns.gpu_cuda_graph import GpuCudaGraphRunner
from rt_turb_ns.gpu_dec_ops import avg2h_gpu, gpu_b1_m1, gpu_k_curl_sym4
from rt_turb_ns.gpu_lamb_workspace import GpuLambWorkspace
from rt_turb_ns.gpu_solver import GpuSpectralDecSolver
from rt_turb_ns.spectral_diag_ops import build_diag_1d_tables, spectral_frg_diagnostics

HAS_TORCH = importlib.util.find_spec("torch") is not None


def test_picard_governor_cold_start_attack_and_hysteretic_release() -> None:
    gov = PicardGovernor(is_fp64=True)
    assert gov.next_k(has_aspc_hist=False) == 5
    assert gov.next_k(has_aspc_hist=True) == 3
    gov.update(1e-10)
    assert gov.next_k(has_aspc_hist=True) == 4
    gov.update(5e-3)
    assert gov.next_k(has_aspc_hist=True) == 6
    for _ in range(3):
        gov.update(1e-16)
    assert gov.next_k(has_aspc_hist=True) == 6
    gov.update(1e-16)
    assert gov.next_k(has_aspc_hist=True) == 5


def test_cuda_graph_runner_guards_invalidation_and_runtime_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify CUDAGraph N<=64 warm-start guards, eviction, invalidation, & RuntimeError fallback."""
    runner = GpuCudaGraphRunner(max_cached=2)

    def _mock_solver(**kw: Any) -> Any:
        base: dict[str, Any] = {
            "device": "cuda", "use_triton": True, "n": 64, "obstacle_mask": None,
            "precision": "fp64", "_pending_visc": (0.01, 1e-3), "step_idx": 4,
            "ws": types.SimpleNamespace(aspc_count=3),
        }
        base.update(kw)
        return types.SimpleNamespace(**base)

    assert runner.can_use(_mock_solver(), flush=False) is True
    assert runner.can_use(_mock_solver(step_idx=3), flush=False) is False
    assert runner.can_use(_mock_solver(n=128), flush=False) is False
    assert runner.can_use(_mock_solver(device="mps"), flush=False) is False
    assert runner.can_use(_mock_solver(use_triton=False), flush=False) is False
    assert runner.can_use(_mock_solver(obstacle_mask=object()), flush=False) is False
    assert runner.can_use(_mock_solver(), flush=True) is False
    assert runner.can_use(_mock_solver(ws=types.SimpleNamespace(aspc_count=2)), flush=False) is False
    assert runner.can_use(_mock_solver(_pending_visc=None, precision="fp64"), flush=False) is False
    assert runner.can_use(_mock_solver(_pending_visc=None, precision="mixed"), flush=True) is False
    assert runner.can_use(_mock_solver(_pending_visc=None, precision="mixed"), flush=False) is True

    # Simulate RuntimeError during capture -> disables runner & falls back cleanly
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(graph_pool_handle=lambda: (_ for _ in ()).throw(RuntimeError("capture denied"))) # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert runner.run_or_capture(_mock_solver(), (3, "fp64"), lambda: None) is False
    assert runner.disabled is True and runner.can_use(_mock_solver(), flush=False) is False
    runner.graphs[(3, "fp64")] = object()
    runner.order.append((3, "fp64"))
    runner.invalidate()
    assert not runner.graphs and not runner.order


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in local CPU venv")
def test_gpu_workspace_aliasing_parseval_diag_fsal_parity_and_mixed_mode() -> None:
    import torch

    # 1) 4-slot workspace aliasing (fft_buf_view, fft_buf3_view, rhs64_view, fft64_buf_view)
    ws = GpuLambWorkspace(8, "cpu", torch.float64, "cpu", use_triton=False, has_fp64=True)
    assert ws.fft_buf_view().data_ptr() == ws.s2.data_ptr()
    assert ws.fft_buf3_view().data_ptr() == ws._s12.data_ptr()
    assert ws.s1_f32_view().data_ptr() == ws.s1.data_ptr()
    assert ws.u_work is None and ws.aspc_hist.dtype == torch.float32 and ws.prev_du.dtype == torch.float32
    ws_m = GpuLambWorkspace(8, "cpu", torch.float32, "cpu", use_triton=False, has_fp64=True, need_u_work=True)
    assert ws_m.u_work is not None and ws_m.rhs64_view().data_ptr() == ws_m.s3.data_ptr() and ws_m.fft64_buf_view().data_ptr() == ws_m.s2.data_ptr()

    # 2) Cold-start branchless chaos attenuation is exact 0.0 and updates prev_du
    u0 = torch.randn((3, 8, 8, 8), dtype=torch.float64)
    u1 = u0 + 0.1 * torch.randn_like(u0)
    att0 = compute_chaos_atten_gpu(u1, u0, ws.prev_du, ws.s1_f32_view(), has_fp64=True, ws=ws)
    assert float(att0.item()) == 0.0 and float(ws.prev_du.abs().max().item()) > 0.0

    # 3) Exact Parseval diagnostics match spatial DEC ops to < 1e-13
    n, h = 8, 2.0 * np.pi / 8
    star1, star2 = h, 1.0 / h
    tables = build_diag_1d_tables(n, "cpu", torch.float64)
    uh = torch.fft.rfftn(u0, dim=(-3, -2, -1))
    e_s, h_s, z_s, div_s, d1_s, d2_s, lt_s, ui_s = spectral_frg_diagnostics(u0, uh, h, star1, star2, tables)
    ku, w = gpu_k_curl_sym4(u0, False, return_d1=True)
    e_r, h_r, z_r = 0.5 * star1 * (u0 * u0).sum(), (u0 * ku).sum(), 0.5 * star2 * (w * w).sum()
    div_r = gpu_b1_m1(u0, star1, False).abs().max()
    d1_r = torch.stack([(torch.roll(u0, -1, dims=ax) - u0).pow(2).sum() for ax in (1, 2, 3)]).sum()
    d2_r = torch.stack([(torch.roll(u0, -2, dims=ax) - u0).pow(2).sum() for ax in (1, 2, 3)]).sum()
    up = u0 / h
    lt_r = (avg2h_gpu(up * up) - avg2h_gpu(up).pow(2)).sum(dim=0).mean()
    for a, b in [(e_s, e_r), (h_s, h_r), (z_s, z_r), (div_s, div_r), (d1_s, d1_r), (d2_s, d2_r), (lt_s, lt_r), (ui_s, u0.abs().max())]:
        assert abs(float(a.item()) - float(b.item())) / max(abs(float(b.item())), 1.0) < 1e-13

    # 4) 3-step FSAL Strang parity vs Rust RtTurbSolver (FP64)
    cpu_s = _core.RtTurbSolver(8, 8, 8, 1600.0, 42)
    gpu_s = GpuSpectralDecSolver(8, 1600.0, seed=42, device="cpu", precision="fp64")
    r_c1, r_g1 = dict(cpu_s.step_macro(0.02)), dict(gpu_s.step_macro(0.02, flush=True))
    assert relative_l2_error(np.asarray(cpu_s, dtype=np.float64), gpu_s.sync_to_cpu()) < 1e-12
    assert abs(float(r_g1["energy"]) - float(r_c1["energy"])) / float(r_c1["energy"]) < 1e-13
    cpu_s.step_macro(0.02); gpu_s.step_macro(0.02, flush=False)
    r_c3, r_g3 = dict(cpu_s.step_macro(0.02)), dict(gpu_s.step_macro(0.02, flush=True))
    assert relative_l2_error(np.asarray(cpu_s, dtype=np.float64), gpu_s.sync_to_cpu()) < 1e-11
    assert abs(float(r_g3["energy"]) - float(r_c3["energy"])) / float(r_c3["energy"]) < 1e-12

    # 5) 3-step FSAL mixed-precision defect correction: exact FP64 div_inf < 1e-14 & tight L2
    mix_s = GpuSpectralDecSolver(8, 1600.0, seed=42, device="cpu", precision="mixed")
    assert mix_s.dtype_label == "mixed-fp32/64" and mix_s.u.dtype == torch.float64 and mix_s.ws.s0.dtype == torch.float32
    r_m1 = dict(mix_s.step_macro(0.02, flush=True))
    assert float(r_m1["div_inf"]) < 1e-14
    mix_s.step_macro(0.02, flush=False)
    r_m3 = dict(mix_s.step_macro(0.02, flush=True))
    assert float(r_m3["div_inf"]) < 1e-14
    assert relative_l2_error(np.asarray(cpu_s, dtype=np.float64), mix_s.sync_to_cpu()) < 1e-5
