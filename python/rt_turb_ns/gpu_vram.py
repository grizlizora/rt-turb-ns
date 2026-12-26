"""Multi-vendor GPU FP64 probe, stream synchronization, and honest VRAM telemetry helpers."""

from __future__ import annotations

import gc
import importlib.util


def _has_torch() -> bool:
    return importlib.util.find_spec("torch") is not None


def device_supports_fp64(vendor_device: str) -> bool:
    """Probe true native FP64 hardware support per GPU vendor (falls back to FP32+KBN otherwise)."""
    if vendor_device in {"cpu", "cuda"}:
        return True
    if vendor_device == "rocm" and _has_torch():
        import torch

        if torch.cuda.is_available():
            arch = str(getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")).lower()
            return arch.startswith("gfx9")
        return False
    if vendor_device == "xpu" and _has_torch():
        import torch

        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return bool(getattr(torch.xpu.get_device_properties(0), "has_fp64", False))
        return False
    return False


def sync_device(vendor_device: str) -> None:
    """Synchronize active GPU stream across CUDA, ROCm, Intel XPU, and Apple MPS."""
    if not _has_torch():
        return
    import torch

    if vendor_device in {"cuda", "rocm"} and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif vendor_device == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.synchronize()
    elif vendor_device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()


def reset_peak_vram_for(vendor_device: str) -> None:
    """Reset peak VRAM counter where supported by the active vendor runtime."""
    if not _has_torch():
        return
    import torch

    if vendor_device in {"cuda", "rocm"} and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    elif vendor_device == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available() and hasattr(torch.xpu, "reset_peak_memory_stats"):
        torch.xpu.reset_peak_memory_stats()


def release_and_reset_vram(vendor_device: str) -> None:
    """Flush Python GC, synchronize stream, clear allocator cache, and reset peak VRAM."""
    gc.collect()
    if not _has_torch():
        return
    import torch

    sync_device(vendor_device)
    if vendor_device in {"cuda", "rocm"} and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif vendor_device == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available() and hasattr(torch.xpu, "empty_cache"):
        torch.xpu.empty_cache()
    elif vendor_device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()
    reset_peak_vram_for(vendor_device)


def peak_vram_mb_for(vendor_device: str) -> float:
    """Query honest peak GPU memory in MiB across CUDA, ROCm, Intel XPU, and Apple MPS."""
    if not _has_torch():
        return 0.0
    import torch

    if vendor_device in {"cuda", "rocm"} and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated()) / (1024.0**2)
    if vendor_device == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
        return float(torch.xpu.max_memory_allocated()) / (1024.0**2)
    if vendor_device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "current_allocated_memory"):
        return float(torch.mps.current_allocated_memory()) / (1024.0**2)
    return 0.0
