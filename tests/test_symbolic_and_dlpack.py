"""Formal SymPy/Z3 invariant proofs, zero-copy DLPack, multi-vendor GPU routing, & CFD I/O tests."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from rt_turb_ns import _core
from rt_turb_ns.contracts import FieldContract, SimConfig
from rt_turb_ns.dlpack_bridge import to_dlpack_tensor
from rt_turb_ns.gpu_device import (
    GPU_CROSSOVER_CELLS,
    SUPPORTED_DEVICES,
    adaptive_gpu_crossover_cells,
    select_device,
)
from rt_turb_ns.gpu_kernels import SuperLeafBackend
from rt_turb_ns.gpu_solver import (
    GpuSpectralDecSolver,
    create_solver,
    frg_kolmogorov_h_eff,
    frg_ward_alpha,
    landau_cusp_gate,
)
from rt_turb_ns.symbolic_proofs import verify_all_symbolic_invariants


def test_sympy_and_z3_formal_proofs() -> None:
    rep = verify_all_symbolic_invariants()
    assert rep.dec_exact_b1b2_zero is True and rep.dec_exact_d2d1_zero is True
    assert rep.p12_exact_one_eighth is True
    assert abs(rep.star1_kappa_exact - 9.0) < 1e-12 and rep.star1_kappa_exact <= 36.0
    assert abs(rep.star2_kappa_exact - 3.0) < 1e-12 and rep.star2_kappa_exact <= 12.0
    assert abs(rep.frg_alpha_laminar - 1.0) < 1e-15
    assert abs(rep.frg_alpha_k41 - 0.5) < 1e-15
    assert rep.z3_lyapunov_passivity_proved is True
    assert rep.z3_bdnk_causal_proved is True


def test_true_zero_copy_rust_buffer_dlpack_and_superleaf_kernel() -> None:
    solver = _core.RtTurbSolver(4, 4, 4, 1600.0, 42)
    solver.step_macro()
    rust_ptr = solver.velocity_data_ptr()
    dl = to_dlpack_tensor(solver)
    view = dl.to_numpy()
    assert view.shape == (1, 3, 4, 4, 4)
    assert dl.data_ptr == rust_ptr and int(view.ctypes.data) == rust_ptr
    FieldContract(data=view, reynolds=1600.0, dt=0.01, seed=42).validate()
    bad = view.copy()
    bad[0, 0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        FieldContract(data=bad, reynolds=1600.0, dt=0.01, seed=42).validate()
    for dev in SUPPORTED_DEVICES:
        SimConfig(nx=4, ny=4, nz=4, reynolds=1600.0, device=dev).validate()
    with pytest.raises(ValueError):
        SimConfig(nx=1, ny=4, nz=4, reynolds=1600.0).validate()

    rng = np.random.default_rng(7)
    u_leaf, w_leaf = rng.standard_normal((8, 64, 3)), rng.standard_normal((8, 64, 3))
    backend = SuperLeafBackend("auto")
    f_lamb = backend.fused_beltrami_lamb_superleaf(u_leaf, w_leaf, gate_strength=0.3)
    assert f_lamb.shape == (8, 64, 3)
    assert float(np.max(np.abs(np.sum(f_lamb * u_leaf, axis=-1)))) < 1e-12
    assert float(np.max(np.abs(np.sum(f_lamb * w_leaf, axis=-1)))) < 1e-12


def test_create_solver_governor_cfd_outputs_and_ascii_stl(tmp_path: Path) -> None:
    s_small = create_solver(8, 1600.0, seed=42, device="auto")
    assert s_small.solver_engine == "rust-cpu-fp64" and s_small.dtype_label == "fp64"
    assert s_small.peak_vram_mb() == 0.0 and s_small.rust_heap_bytes() > 0
    assert s_small.set_obstacle_aabb([2.0, 2.0, 2.0], [4.0, 4.0, 4.0]) > 0
    rep = dict(s_small.step_macro(0.02))
    assert rep["div_inf"] < 1e-14
    f_obs = rep["obstacle_force"]
    assert len(f_obs) == 3 and float(np.linalg.norm(f_obs)) > 0.0
    assert len(s_small.pressure_field()) == 512 and len(s_small.vorticity_field()) == 1536
    assert len(s_small.physical_velocity()) == 1536
    # Anisotropic box [Lx, Ly, Lz] + full VTK & 4D Zarr export
    s_box = create_solver(4, 1600.0, seed=42, device="cpu", lx=8.0, ly=4.0, lz=2.0)
    assert dict(s_box.step_macro(0.01))["div_inf"] < 1e-13
    vti_p, zarr_p = tmp_path / "full.vti", tmp_path / "vel4d.zarr"
    s_box.export_vtk(str(vti_p))
    s_box.export_zarr(str(zarr_p))
    vti_txt = vti_p.read_text(encoding="utf-8")
    assert 'Name="velocity" NumberOfComponents="3"' in vti_txt and 'Name="pressure"' in vti_txt
    assert (zarr_p / "c" / "0" / "0" / "0" / "0").exists()
    # ASCII STL parsing + empty STL rejection
    ascii_stl = b"solid tri\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid tri\n"
    n_tri, bmin, bmax = _core.inspect_stl(ascii_stl)
    assert n_tri == 1 and bmin == [0.0, 0.0, 0.0] and bmax == [1.0, 1.0, 0.0]
    with pytest.raises(ValueError):
        _core.inspect_stl(b"solid empty\nendsolid empty\n")
    # FRG/Cusp parity
    assert abs(frg_ward_alpha(frg_kolmogorov_h_eff(1.0, 0.0, 0.0)) - 1.0) < 1e-15
    assert 0.50 < frg_ward_alpha(frg_kolmogorov_h_eff(0.95, 0.0, 367_000.0)) < frg_ward_alpha(frg_kolmogorov_h_eff(0.95, 0.0, 1500.0)) < 0.65
    assert abs(landau_cusp_gate(0.5, 0.0)) < 1e-15 and 0.9 < landau_cusp_gate(0.5, 1.0) < 1.0
    assert not isinstance(create_solver(8, 1600.0, seed=42, device="cpu"), GpuSpectralDecSolver)


def test_multivendor_gpu_detection_all_vendors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify NVIDIA CUDA, AMD ROCm, Intel XPU, Apple MPS, Qualcomm DirectML, Vulkan, and CPU."""
    import rt_turb_ns.gpu_device as gd

    def _fake_torch(cuda: bool = False, hip: str | None = None, xpu: bool = False, mps: bool = False) -> Any:
        mod = types.ModuleType("torch")
        mod.cuda = types.SimpleNamespace(is_available=lambda: cuda) # type: ignore[attr-defined]
        mod.version = types.SimpleNamespace(hip=hip) # type: ignore[attr-defined]
        mod.xpu = types.SimpleNamespace(is_available=lambda: xpu) # type: ignore[attr-defined]
        mod.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps)) # type: ignore[attr-defined]
        return mod

    for expected, mods, ft in [
        ("cuda", {"torch"}, _fake_torch(cuda=True, hip=None)),
        ("rocm", {"torch"}, _fake_torch(cuda=True, hip="6.2.0")),
        ("xpu", {"torch"}, _fake_torch(xpu=True)),
        ("mps", {"torch"}, _fake_torch(mps=True)),
        ("cpu", set(), None),
    ]:
        monkeypatch.setattr(gd, "has_module", lambda name, m=mods: name in m)
        if ft is not None:
            monkeypatch.setitem(sys.modules, "torch", ft)
        assert select_device("auto") == expected

    fake_dml = types.ModuleType("torch_directml")
    fake_dml.is_available = lambda: True # type: ignore[attr-defined]
    monkeypatch.setattr(gd, "has_module", lambda name: name == "torch_directml")
    monkeypatch.setitem(sys.modules, "torch_directml", fake_dml)
    assert select_device("auto") == "dml"

    fake_wgpu = types.ModuleType("wgpu")
    fake_wgpu.gpu = types.SimpleNamespace(request_adapter_sync=lambda **_kw: object()) # type: ignore[attr-defined]
    monkeypatch.setattr(gd, "has_module", lambda name: name == "wgpu")
    monkeypatch.setitem(sys.modules, "wgpu", fake_wgpu)
    assert select_device("auto") == "vulkan"


def test_adaptive_gpu_crossover_l4_vs_mps_and_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """2-vCPU + 58-SM CUDA yields 16^3 < M* <= 32^3; MPS/CPU stays at 64^3."""
    import os

    import rt_turb_ns.gpu_device as gd

    assert adaptive_gpu_crossover_cells("mps") == GPU_CROSSOVER_CELLS
    assert adaptive_gpu_crossover_cells("cpu") == GPU_CROSSOVER_CELLS

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace( # type: ignore[attr-defined]
        is_available=lambda: True,
        get_device_properties=lambda _idx: types.SimpleNamespace(multi_processor_count=58),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(gd, "has_module", lambda name: name in {"torch", "triton"})
    monkeypatch.setattr(os, "cpu_count", lambda: 2)
    m_l4 = adaptive_gpu_crossover_cells("cuda")
    assert 16**3 < m_l4 <= 32**3, f"Expected 16^3 < M* <= 32^3 on L4, got {m_l4}"
