"""Multi-vendor GPU detection, adaptive roofline crossover & runtime bridge."""

from __future__ import annotations

import importlib.util
import math
import os
from typing import Any

from rt_turb_ns.gpu_vram import (
    device_supports_fp64,
    peak_vram_mb_for,
    release_and_reset_vram,
    reset_peak_vram_for,
    sync_device,
)

SUPPORTED_DEVICES: tuple[str, ...] = ("auto", "cpu", "cuda", "rocm", "xpu", "mps", "dml", "vulkan")
GPU_VENDORS: frozenset[str] = frozenset({"cuda", "rocm", "xpu", "mps", "dml", "vulkan"})
GPU_CROSSOVER_CELLS = 64**3
MIN_GPU_CROSSOVER_CELLS = 20**3

__all__ = [
    "GPU_CROSSOVER_CELLS", "GPU_VENDORS", "MIN_GPU_CROSSOVER_CELLS", "SUPPORTED_DEVICES",
    "adaptive_gpu_crossover_cells", "device_supports_fp64", "gpu_device_name", "has_module",
    "peak_vram_mb_for", "release_and_reset_vram", "reset_peak_vram_for", "resolve_torch_device",
    "select_device", "sync_device",
]


def has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def select_device(requested: str = "auto") -> str:
    """Detect best available multi-vendor GPU cleanly (never maps JAX GPU to CUDA without torch)."""
    if requested not in SUPPORTED_DEVICES:
        raise ValueError(f"Unsupported device '{requested}'; expected one of {SUPPORTED_DEVICES}")
    if requested != "auto":
        if requested == "dml" and not has_module("torch_directml"):
            return "cpu"
        return requested
    if has_module("torch"):
        import torch

        if torch.cuda.is_available():
            return "rocm" if getattr(torch.version, "hip", None) is not None else "cuda"
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return "xpu"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    if has_module("torch_directml"):
        import torch_directml

        if hasattr(torch_directml, "is_available") and torch_directml.is_available():
            return "dml"
    if has_module("wgpu"):
        try:
            import wgpu

            adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
            if adapter is not None:
                return "vulkan"
        except (ImportError, OSError, RuntimeError, AttributeError):
            return "cpu"
    return "cpu"


def adaptive_gpu_crossover_cells(vendor_device: str) -> int:
    """Hardware-aware roofline crossover `M* in [20^3, 64^3]` (non-CUDA/MPS stays `64^3`)."""
    if vendor_device not in {"cuda", "rocm"} or not has_module("torch"):
        return GPU_CROSSOVER_CELLS
    import torch

    if not torch.cuda.is_available():
        return GPU_CROSSOVER_CELLS
    props = torch.cuda.get_device_properties(0)
    sm_count = max(int(getattr(props, "multi_processor_count", 0)), 1)
    n_cpus = min(max(int(os.cpu_count() or 1), 1), 32)
    has_triton = has_module("triton")
    r_cpu = 0.80e6 * (n_cpus**0.65)
    r_gpu = 0.50e6 * sm_count * (1.0 if has_triton else 0.65)
    l_eff = 0.0040 if has_triton else 0.0065
    if r_gpu <= r_cpu:
        return GPU_CROSSOVER_CELLS
    m_star = math.ceil((l_eff * r_cpu) / (1.0 - r_cpu / r_gpu))
    return max(MIN_GPU_CROSSOVER_CELLS, min(m_star, GPU_CROSSOVER_CELLS))


def resolve_torch_device(vendor_device: str) -> Any:
    """Map honest vendor tag (`cuda|rocm|xpu|mps|dml|vulkan|cpu`) to PyTorch device target."""
    if vendor_device in {"cuda", "rocm"}:
        return "cuda:0"
    if vendor_device == "xpu":
        return "xpu:0"
    if vendor_device == "mps":
        return "mps"
    if vendor_device == "dml" and has_module("torch_directml"):
        import torch_directml

        return torch_directml.device()
    return "cpu"


def gpu_device_name(vendor_device: str) -> str:
    """Return human-readable active GPU hardware name + VRAM capacity when available."""
    if vendor_device == "cpu" or not has_module("torch"):
        return "CPU"
    import torch

    if vendor_device in {"cuda", "rocm"} and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gb = float(getattr(props, "total_memory", 0)) / (1024.0**3)
        return f"{props.name} ({gb:.1f} GB)"
    if vendor_device == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
        props = torch.xpu.get_device_properties(0)
        return str(getattr(props, "name", "Intel XPU"))
    if vendor_device == "mps":
        return "Apple Silicon MPS"
    return vendor_device.upper()
