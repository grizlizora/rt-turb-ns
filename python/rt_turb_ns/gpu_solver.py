"""Multi-Vendor Zero-Sync GPU-Resident Spectral-DEC Solver:
Native-dtype diag, FSAL Strang (fp64/mixed/fp32), fused AA3/Chaos/CN, & safe `N<=64` CUDAGraph."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from rt_turb_ns import _core
from rt_turb_ns import gpu_chaos_governor as gcg
from rt_turb_ns import gpu_device as gd
from rt_turb_ns import gpu_kernels as gk
from rt_turb_ns import gpu_mixed_ops as gmo
from rt_turb_ns import gpu_solver_ops as gso
from rt_turb_ns.closure_params import ClosureParams
from rt_turb_ns.gpu_cuda_graph import GpuCudaGraphRunner, run_periodic_graph_body, sync_step_params_gpu
from rt_turb_ns.gpu_lamb_workspace import GpuLambWorkspace
from rt_turb_ns.gpu_solver_ops import frg_kolmogorov_h_eff, frg_ward_alpha, landau_cusp_gate
from rt_turb_ns.spectral_diag_ops import build_diag_1d_tables

VALID_PRECISIONS: tuple[str, ...] = ("auto", "fp64", "mixed", "fp32")
__all__ = ["VALID_PRECISIONS", "GpuSpectralDecSolver", "create_solver", "frg_kolmogorov_h_eff", "frg_ward_alpha", "landau_cusp_gate"]


class GpuSpectralDecSolver:
    """Persistent GPU-resident 3D Symanzik-4 Spectral-DEC solver (1 D2H sync/step, 0 alloc churn)."""

    def __init__(self, n: int, reynolds: float, seed: int = 42, device: str = "auto", force_fp32: bool = False, precision: str = "auto") -> None:
        import torch

        if precision not in VALID_PRECISIONS:
            raise ValueError(f"Unsupported precision '{precision}'; expected one of {VALID_PRECISIONS}")
        self.n, self.reynolds, self.nu, self.seed = int(n), float(reynolds), 1.0 / float(reynolds), int(seed)
        dev = gd.select_device(device)
        self.device = dev if (dev in gd.GPU_VENDORS - {"vulkan"} and not (dev == "dml" and not gd.has_module("torch_directml"))) else "cpu"
        self.torch_device, self.backend = gd.resolve_torch_device(self.device), gk.SuperLeafBackend(self.device)
        self.has_fp64 = gd.device_supports_fp64(self.device)
        self.use_triton = self.backend.has_triton and (self.device == "cuda" or (self.device == "rocm" and self.has_fp64))
        eff = "fp32" if force_fp32 else (("fp64" if self.has_fp64 else "fp32") if precision == "auto" else ("fp32" if (precision == "fp64" and not self.has_fp64) else precision))
        self.precision, self.dtype = eff, (torch.float64 if eff == "fp64" else torch.float32)
        self.state_dtype = torch.float64 if (eff in {"fp64", "mixed"} and self.has_fp64) else torch.float32
        self.dtype_label = "fp64" if eff == "fp64" else (("mixed-fp32/64" if self.has_fp64 else "mixed-kbn") if eff == "mixed" else ("fp32" if force_fp32 or precision == "fp32" else "fp32+kbn"))
        tag = "mixed" if eff == "mixed" else self.dtype_label
        self.solver_engine = f"gpu-triton-{tag}" if (self.use_triton and self.device == "cuda") else (f"gpu-{self.device}-{tag}" if self.device != "cpu" else f"torch-cpu-{tag}")
        self.h, self.star1, self.star2, self.vol, self.obstacle_mask, self._cp = math.tau / self.n, math.tau / self.n, self.n / math.tau, math.tau**3, None, ClosureParams()
        self.ws = GpuLambWorkspace(self.n, self.torch_device, self.dtype, self.device, self.use_triton, self.has_fp64, need_u_work=(eff == "mixed"))
        self.picard_gov, self._graph_runner = gcg.PicardGovernor(is_fp64=(self.dtype == torch.float64)), GpuCudaGraphRunner()
        self.lam0_inv, self.lam_c4, self._high_k_mask = gso.build_spectral_tables(self.n, self.h, self.star1, self.torch_device, self.dtype)
        self.lam0_inv_64 = gmo.build_lam0_inv_64(self.n, self.star1, self.torch_device) if (eff == "mixed" and self.has_fp64) else None
        self.diag_tables = None if self.use_triton else build_diag_1d_tables(self.n, self.torch_device, self.state_dtype)
        self.reset_tgv()

    def _proj_state(self, u: Any) -> Any: return gmo.project_div_free_fp64(self, u) if (self.precision == "mixed" and self.has_fp64) else self._project_div_free(u)
    def _project_div_free(self, u: Any) -> Any: return gmo.project_div_free_ws(self, u)

    def reset_tgv(self) -> None:
        import torch
        self._graph_runner.invalidate()
        with torch.no_grad():
            self.alpha, self.g_cusp, self.g_casc, self.theta0, self._frg_init, self.step_idx = 1.0, 0.0, 0.0, self._cp.theta_0, False, 0
            self._last_inv: tuple[float, float, float] | None = None
            self._pending_visc: tuple[float, float] | None = None
            self._pending_chaos_atten: Any = None
            self._last_u_max = 0.0
            self.ws.reset(); self.picard_gov.reset()
            self.u = gso.init_tgv_field(self.n, self.h, self.torch_device, self.state_dtype, self._proj_state)
            self._u_lo = torch.zeros_like(self.u) if (self.precision == "mixed" and not self.has_fp64) else None

    def _rfftn(self, x: Any) -> Any:
        import torch
        return torch.fft.rfftn(x, dim=(-3, -2, -1)) if self.ws.can_out_fft else torch.fft.fft(torch.fft.fft(torch.fft.rfft(x, dim=-1), dim=-2), dim=-3)
    def _irfftn(self, xh: Any) -> Any:
        import torch
        return torch.fft.irfftn(xh, s=(self.n, self.n, self.n), dim=(-3, -2, -1)) if self.ws.can_out_fft else torch.fft.irfft(torch.fft.ifft(torch.fft.ifft(xh, dim=-3), dim=-2), n=self.n, dim=-1)
    def flush_fsal(self) -> None:
        import torch
        if self._pending_visc is None: return
        if self.precision == "mixed": gmo.flush_fsal_mixed(self); return
        with torch.no_grad():
            dt_p, nu_p = self._pending_visc
            gmo.viscous_cn_inplace(self, self.u, [0.5 * dt_p * nu_p], atten=self._pending_chaos_atten)
            self._pending_visc, self._pending_chaos_atten = None, None; self.ws.chaos_atten.zero_()

    def set_velocity_field(self, u_phys: NDArray[np.float64] | list[float]) -> None:
        import torch
        arr = np.asarray(u_phys, dtype=np.float64)
        if arr.ndim == 1 and arr.size == 3 * (self.n**3): arr = arr.reshape(3, self.n, self.n, self.n)
        if arr.shape != (3, self.n, self.n, self.n) or not np.all(np.isfinite(arr)):
            raise ValueError(f"Expected finite (3,{self.n},{self.n},{self.n}) or flat {3 * self.n**3}, got {arr.shape}")
        self.flush_fsal(); self._graph_runner.invalidate()
        with torch.no_grad():
            self.u = self._proj_state(torch.as_tensor(arr * self.h, dtype=self.state_dtype, device=self.torch_device))
            if self._u_lo is not None: self._u_lo.zero_()
            self.ws.reset(); self.picard_gov.reset(); self._last_inv = None
    def set_obstacle_aabb(self, bmin: list[float], bmax: list[float]) -> int:
        import torch
        self.flush_fsal(); self._graph_runner.invalidate()
        with torch.no_grad():
            self.obstacle_mask = gso.build_gpu_aabb_mask(self.n, self.h, bmin, bmax, self.torch_device, self.dtype)
            self._last_inv = None; return int(self.obstacle_mask.sum().item())

    def step_macro(self, dt: float | None = None, flush: bool = False) -> dict[str, Any]:
        import torch
        with torch.no_grad():
            if self._last_inv is None:
                e0, h0, z0, _, _, _, _, u_inf0 = gso.compute_diag_scalars(self, self.u)
                acc = torch.float64 if self.has_fp64 else torch.float32
                v0 = torch.stack([t.to(acc) for t in (e0, h0, z0, u_inf0)]).to("cpu", dtype=torch.float64).tolist()
                self._last_inv, self._last_u_max = (v0[0], v0[1], v0[2]), v0[3] / self.h
            e0, h0, z0 = self._last_inv
            dt = min((1.0 / math.sqrt(3.0)) * self.h / (self._last_u_max + 0.5), 0.05) if dt is None else dt
            re_delta = max(math.sqrt(max(2.0 * e0 / self.vol, 0.0)) * self.h / max(self.nu, 1e-12), 0.0)
            live_gate = math.tanh(max(1.0 - self.alpha, 0.0) + abs(h0) / (2.0 * math.sqrt(max(e0 * z0, 0.0)) + 1e-18))
            chi_fs, c_scale = z0 / (z0 + h0 * h0 + 1e-24), min(max(2.0 - self.alpha, 0.5), 1.8) * (1.0 + abs(self.theta0))
            nu_e_leg = 2.1 * self.nu * z0 * c_scale * chi_fs / max(z0, 1e-6)
            nu_tot = self._cp.compute_nu_tot(self.nu, nu_e_leg, self._cp.eddy_viscosity(self.h, z0, self.vol, chi_fs, c_scale), self.g_cusp, self.h, dt, g_casc=self.g_casc)
            k_pic = self.picard_gov.next_k(self.ws.aspc_count >= 2)
            if self.use_triton and self.u.is_cuda:
                sync_step_params_gpu(self, dt, live_gate, nu_tot)
            if self._graph_runner.can_use(self, flush) and self._graph_runner.run_or_capture(self, (k_pic, self.precision), lambda: run_periodic_graph_body(self, dt, live_gate, k_pic)):
                self._pending_visc, self._pending_chaos_atten, self.step_idx = (dt, nu_tot), self.ws.chaos_atten, self.step_idx + 1
                out12: Any = self.ws.diag_out12
                return gso.finalize_frg_from_host12(self, dt, re_delta, out12.to("cpu").tolist())
            if self.precision == "mixed":
                return gmo.step_mixed_defect_correction(self, dt, nu_tot, live_gate, k_pic, re_delta, flush, gso.cayley_aspc_step, gso.frg_step_diagnostics)
            return gmo.step_standard_fsal(self, dt, nu_tot, live_gate, k_pic, re_delta, flush, gso.cayley_aspc_step, gso.frg_step_diagnostics)

    def sync_to_cpu(self, rust_solver: Any | None = None) -> NDArray[np.float64]:
        import torch
        self.flush_fsal()
        arr = np.asarray(self.u.to("cpu", dtype=torch.float64).numpy(), dtype=np.float64)
        if rust_solver is not None: np.asarray(rust_solver, dtype=np.float64)[...] = arr
        return arr
    def set_closure_params(self, params: ClosureParams | list[float]) -> None:
        self._cp = params.clamp_valid() if isinstance(params, ClosureParams) else ClosureParams.from_list(params)
        self.theta0 = self._cp.theta_0; self._graph_runner.invalidate()
    def closure_params(self) -> list[float]: return self._cp.to_list()
    def rust_heap_bytes(self) -> int: return 0
    def peak_vram_mb(self) -> float: return gd.peak_vram_mb_for(self.device)


def create_solver(n: int, reynolds: float, seed: int = 42, device: str = "auto", force_gpu: bool = False, lx: float | None = None, ly: float | None = None, lz: float | None = None, force_fp32: bool = False, precision: str = "auto") -> Any:
    resolved = gd.select_device(device)
    aniso = any(v is not None for v in (lx, ly, lz))
    if not aniso and gk.SuperLeafBackend(resolved).has_torch and resolved in gd.GPU_VENDORS - {"vulkan"} and (force_gpu or int(n) ** 3 >= gd.adaptive_gpu_crossover_cells(resolved)):
        return GpuSpectralDecSolver(n, reynolds, seed=seed, device=resolved, force_fp32=force_fp32, precision=precision)
    return _core.RtTurbSolver(int(n), int(n), int(n), float(reynolds), int(seed), lx, ly, lz)
