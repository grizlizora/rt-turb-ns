"""Zero-copy DLPack bridge for PyTorch, JAX, and PhysicsNeMo over Rust PEP 3118 & GPU tensors."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from rt_turb_ns import _core


class ZeroCopyDLPackTensor:
    """Lightweight __dlpack__ wrapper exposing contiguous Rust/NumPy field buffers zero-copy."""

    def __init__(self, array: NDArray[np.float64]) -> None:
        if not array.flags["C_CONTIGUOUS"]:
            array = np.ascontiguousarray(array)
        if not np.all(np.isfinite(array)):
            raise ValueError("Cannot export non-finite buffer via DLPack")
        self._array = array

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._array.shape)

    @property
    def data_ptr(self) -> int:
        return int(self._array.ctypes.data)

    def __dlpack__(self, stream: int | None = None) -> Any:
        return self._array.__dlpack__(stream=stream)

    def __dlpack_device__(self) -> tuple[int, int]:
        return self._array.__dlpack_device__()

    def to_numpy(self) -> NDArray[np.float64]:
        return cast(NDArray[np.float64], np.from_dlpack(self))

    def to_torch(self) -> Any:
        import torch

        return torch.from_dlpack(self)

    def to_jax(self) -> Any:
        import jax.dlpack

        return jax.dlpack.from_dlpack(self)


class ZeroCopyTorchDLPackTensor:
    """Consistent DLPack wrapper over GPU-resident PyTorch tensors (matches `ZeroCopyDLPackTensor`)."""

    def __init__(self, tensor: Any) -> None:
        self._tensor = tensor.contiguous()

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(d) for d in self._tensor.shape)

    @property
    def data_ptr(self) -> int:
        return int(self._tensor.data_ptr())

    def __dlpack__(self, stream: int | None = None) -> Any:
        return self._tensor.__dlpack__(stream=stream)

    def __dlpack_device__(self) -> tuple[int, int]:
        return tuple(self._tensor.__dlpack_device__())

    def to_torch(self) -> Any:
        return self._tensor

    def to_numpy(self) -> NDArray[np.float64]:
        return np.asarray(self._tensor.detach().to("cpu").numpy(), dtype=np.float64)

    def to_jax(self) -> Any:
        import jax.dlpack

        return jax.dlpack.from_dlpack(self)


def to_dlpack_tensor(
    source: Any,
    nx: int | None = None,
    ny: int | None = None,
    nz: int | None = None,
) -> ZeroCopyDLPackTensor | ZeroCopyTorchDLPackTensor:
    """Export Rust `RtTurbSolver` (PEP 3118), `GpuSpectralDecSolver` (GPU DLPack), or ndarray."""
    if isinstance(source, _core.RtTurbSolver):
        raw_view = np.asarray(source, dtype=np.float64)
        gx, gy, gz = source.grid_shape()
        return ZeroCopyDLPackTensor(raw_view.reshape(1, 3, gx, gy, gz))
    if hasattr(source, "u") and hasattr(source, "sync_to_cpu"):
        if hasattr(source, "flush_fsal"):
            source.flush_fsal()
        return ZeroCopyTorchDLPackTensor(source.u.unsqueeze(0))
    arr = np.asarray(source, dtype=np.float64)
    if nx is not None and ny is not None and nz is not None:
        expected = 3 * nx * ny * nz
        if arr.size != expected:
            raise ValueError(f"Expected {expected} edge values, got {arr.size}")
        arr = arr.reshape(1, 3, nx, ny, nz)
    return ZeroCopyDLPackTensor(arr)
