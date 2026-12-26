"""Cross-OS multi-vendor GPU/CPU kernel dispatcher:
cached 2D-grid Triton CUDA/ROCm kernels + vectorized PyTorch/KBN fallback (XPU/MPS/DML/CPU)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from rt_turb_ns.gpu_dec_ops import (
    _kbn_add,
    aa3_cramer_gpu,
    aa3_cramer_ws_gpu,
    avg2h_gpu,
    gpu_b1_m1,
    gpu_d1,
    gpu_k_curl_sym4,
    gpu_lift4_beltrami_lamb,
)
from rt_turb_ns.gpu_device import (
    GPU_CROSSOVER_CELLS,
    GPU_VENDORS,
    MIN_GPU_CROSSOVER_CELLS,
    SUPPORTED_DEVICES,
    adaptive_gpu_crossover_cells,
    device_supports_fp64,
    has_module,
    peak_vram_mb_for,
    release_and_reset_vram,
    reset_peak_vram_for,
    resolve_torch_device,
    select_device,
    sync_device,
)
from rt_turb_ns.triton_dec_kernels import (
    triton_aa3_combine,
    triton_delta_add_f32_to_f64,
    triton_l4_lamb_and_adj,
    triton_sub_d0,
    triton_sub_d0_cand_res,
)

__all__ = [
    "GPU_CROSSOVER_CELLS", "GPU_VENDORS", "MIN_GPU_CROSSOVER_CELLS", "SUPPORTED_DEVICES",
    "BackendInfo", "SuperLeafBackend", "aa3_cramer_gpu", "aa3_cramer_ws_gpu",
    "adaptive_gpu_crossover_cells", "avg2h_gpu", "device_supports_fp64", "gpu_b1_m1", "gpu_d1",
    "gpu_k_curl_sym4", "gpu_lift4_beltrami_lamb", "peak_vram_mb_for", "release_and_reset_vram",
    "reset_peak_vram_for", "resolve_torch_device", "select_device", "sync_device",
    "triton_aa3_combine", "triton_delta_add_f32_to_f64", "triton_l4_lamb_and_adj",
    "triton_sub_d0", "triton_sub_d0_cand_res",
]


@dataclass(frozen=True)
class BackendInfo:
    device: str
    kernel_engine: str
    has_triton: bool
    has_torch: bool
    has_jax: bool


class SuperLeafBackend:
    """Fused 6-bit super-leaf operator with honest multi-vendor GPU / NumPy CPU dispatch."""

    def __init__(self, device: str = "auto") -> None:
        self.device = select_device(device)
        self.has_triton = has_module("triton") and self.device in {"cuda", "rocm"}
        self.has_torch = has_module("torch")
        self.has_jax = has_module("jax")
        if self.has_triton and self.device == "cuda":
            self.kernel_engine = "triton-cuda"
        elif self.has_triton and self.device == "rocm":
            self.kernel_engine = "triton-rocm"
        elif self.has_torch and self.device in GPU_VENDORS - {"vulkan"}:
            self.kernel_engine = f"torch-{self.device}"
        elif self.device == "vulkan":
            self.kernel_engine = "vulkan-wgpu"
        else:
            self.kernel_engine = "numpy-cpu"

    def info(self) -> BackendInfo:
        return BackendInfo(self.device, self.kernel_engine, self.has_triton, self.has_torch, self.has_jax)

    def should_use_gpu(self, n_cells: int) -> bool:
        return (
            n_cells >= adaptive_gpu_crossover_cells(self.device)
            and self.device in GPU_VENDORS - {"vulkan"}
            and (self.has_triton or self.has_torch)
        )

    def fused_beltrami_lamb_superleaf(self, u_leaf: NDArray[np.float64], omega_leaf: NDArray[np.float64], gate_strength: float = 0.25) -> NDArray[np.float64]:
        if u_leaf.shape != omega_leaf.shape or u_leaf.shape[-2:] != (64, 3):
            raise ValueError(f"Expected (..., 64, 3) super-leaf tensors, got {u_leaf.shape}")
        if self.should_use_gpu(int(u_leaf.size // 3)) and self.has_torch:
            import torch

            tdev = resolve_torch_device(self.device)
            dtype = torch.float64 if device_supports_fp64(self.device) else torch.float32
            u, w = torch.as_tensor(u_leaf, dtype=dtype, device=tdev), torch.as_tensor(omega_leaf, dtype=dtype, device=tdev)
            if dtype == torch.float32:
                s_uw, c_uw = _kbn_add(u[..., 0:1] * w[..., 0:1], u[..., 1:2] * w[..., 1:2], torch.zeros_like(u[..., :1]))
                s_uw, c_uw = _kbn_add(s_uw, u[..., 2:3] * w[..., 2:3], c_uw)
                uw = s_uw + c_uw
                chi = 1.0 - float(np.tanh(max(gate_strength, 0.0))) * (uw * uw) / ((u * u).sum(-1, keepdim=True) * (w * w).sum(-1, keepdim=True) + 1e-30)
                cx_s, cx_c = _kbn_add(w[..., 1] * u[..., 2], -(w[..., 2] * u[..., 1]), torch.zeros_like(u[..., 0]))
                cy_s, cy_c = _kbn_add(w[..., 2] * u[..., 0], -(w[..., 0] * u[..., 2]), torch.zeros_like(u[..., 0]))
                cz_s, cz_c = _kbn_add(w[..., 0] * u[..., 1], -(w[..., 1] * u[..., 0]), torch.zeros_like(u[..., 0]))
                out = -chi * torch.stack([cx_s + cx_c, cy_s + cy_c, cz_s + cz_c], dim=-1)
            else:
                uw = (u * w).sum(dim=-1, keepdim=True)
                chi = 1.0 - float(np.tanh(max(gate_strength, 0.0))) * (uw * uw) / ((u * u).sum(-1, keepdim=True) * (w * w).sum(-1, keepdim=True) + 1e-30)
                out = -chi * torch.linalg.cross(w, u, dim=-1)
            return np.asarray(out.to("cpu", dtype=torch.float64).numpy(), dtype=np.float64)
        uw_np = np.sum(u_leaf * omega_leaf, axis=-1, keepdims=True)
        chi_np = 1.0 - float(np.tanh(max(gate_strength, 0.0))) * (uw_np * uw_np) / (np.sum(u_leaf * u_leaf, axis=-1, keepdims=True) * np.sum(omega_leaf * omega_leaf, axis=-1, keepdims=True) + 1e-30)
        return -chi_np * np.cross(omega_leaf, u_leaf)
