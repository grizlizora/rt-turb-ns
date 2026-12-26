# Integration Guide (`docs/INTEGRATION.md`)

`rt-turb-ns` exposes four native interfaces — Python/CLI + DLPack, Rust crate, C-ABI, and C++20 co-simulation adapters — all sharing the same structure-preserving 3D DEC solver.

---

## 1. Python API, CLI & Zero-Copy DLPack Bridge

```python
import numpy as np
from rt_turb_ns.gpu_solver import create_solver
from rt_turb_ns.dlpack_bridge import to_dlpack_tensor

# Automatically selects Rust CPU (< crossover) or multi-vendor GPU (CUDA/ROCm/XPU/MPS/DML)
solver = create_solver(n=32, reynolds=1600.0, seed=42, device="auto", precision="auto")
solver.set_obstacle_aabb([2.0, 2.0, 2.0], [3.5, 3.5, 3.5])

metrics = dict(solver.step_macro(0.01))
print(metrics["energy"], metrics["div_inf"], metrics["obstacle_force"])

# Zero-copy DLPack export (auto-flushes deferred FSAL step on GPU)
dl = to_dlpack_tensor(solver)          # supports __dlpack__, .shape, .data_ptr
u_np = dl.to_numpy()                   # shape (1, 3, N, N, N)
```

### CLI & Binary TCP Server
```bash
rt-turb-ns solve --n 32 --reynolds 1600 --steps 20 --vtk-out out/flow.vti --zarr-out out/vel.zarr
rt-turb-ns serve --host 127.0.0.1 --port 7788 --protocol rtns-tcp
```
- **VTK XML ImageData (`.vti`):** Exports 3D physical velocity vectors + kinematic pressure (`crates/rt-turb-core/src/io_vtk_zarr.rs`).
- **Zarr v3 (`.zarr`):** Exports 4D `(3, Nx, Ny, Nz)` float64 arrays.
- **STL Obstacles:** Both Binary and ASCII STL files are parsed natively via `_core.inspect_stl(bytes)`.

---

## 2. Rust Crate (`rt-turb-core`)

Add `rt-turb-core` from `crates/rt-turb-core` in your `Cargo.toml`:

```rust
use rt_turb_core::{GridShape, SimConfig, closure_params::ClosureParams, macro_step::RtTurbEngine};

let cfg = SimConfig {
    grid: GridShape::new_box(32, 32, 32, 6.283185307179586, 6.283185307179586, 6.283185307179586),
    reynolds: 1600.0,
    seed: 42,
    ..SimConfig::default()
};
let mut engine = RtTurbEngine::new_tgv(cfg);
engine.set_closure_params(ClosureParams::default());
let rep = engine.step_macro_with_dt(Some(0.01));
assert!(rep.div_inf < 1e-14);
```

---

## 3. C-ABI (`crates/rt-turb-cabi/include/rt_turb.h`)

Build the shared/static library with `cargo build --release -p rt-turb-cabi` (`target/release/librt_turb.{so,dylib,dll}`):

```c
#include "rt_turb.h"

RtTurbHandle* h = rt_turb_create_box(32, 32, 32, 6.2831853, 6.2831853, 6.2831853, 1600.0, 42);
if (!h) return 1; // NULL returned on invalid nx < 2, reynolds <= 0, or NaN

rt_turb_set_obstacle_aabb(h, 2.0, 2.0, 2.0, 3.5, 3.5, 3.5);
RtTurbStepMetrics m = rt_turb_step_dt(h, 0.01);

const double* vel = rt_turb_velocity_ptr(h);   // zero-copy edge 1-cochain buffer
const double* prs = rt_turb_pressure_ptr(h);   // zero-copy kinematic pressure buffer
rt_turb_write_vti(h, "snapshot.vti");
rt_turb_destroy(h);
```

---

## 4. C++20 Co-Simulation Adapters (`cpp/`)

Build with CMake (`cpp/CMakeLists.txt`, automatically links `librt_turb`):
- **preCICE Fluid–Structure Interaction (`cpp/precice_adapter.cpp`):** Converts edge 1-cochains to physical velocity (`u_ptr * inv_h`), computes traction forces, and steps `rt_turb_step_dt` inside the preCICE coupling loop.
- **ParaView Catalyst 2 In-Situ (`cpp/catalyst2_adapter.cpp`):** Publishes zero-copy Conduit mesh/field views (`velocity`, `velocity_speed`, `pressure`) and writes `.vti` snapshots without disk staging.
