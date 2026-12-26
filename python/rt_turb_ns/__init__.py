"""RT-TURB-NS: Real-Time 3D Navier-Stokes Turbulence (structure-preserving DEC-Lamb-Cayley AD-QTT-DEC Hybrid Solver)."""

from rt_turb_ns import _core
from rt_turb_ns.contracts import FieldContract, RunLog, SimConfig, write_atomic_log
from rt_turb_ns.dlpack_bridge import ZeroCopyDLPackTensor, to_dlpack_tensor
from rt_turb_ns.gpu_kernels import SuperLeafBackend, select_device

__all__ = [
    "FieldContract",
    "RunLog",
    "SimConfig",
    "SuperLeafBackend",
    "ZeroCopyDLPackTensor",
    "_core",
    "select_device",
    "to_dlpack_tensor",
    "write_atomic_log",
]
