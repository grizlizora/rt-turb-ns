"""Layer B Safe `CUDAGraph` Capture/Replay for `N <= 64` CUDA+Triton Periodic Steps:
Side-stream capture, shared `graph_pool_handle`, max 2 cached graphs, & automatic fallback."""

from __future__ import annotations

import math
from typing import Any

from rt_turb_ns import gpu_chaos_governor as gcg
from rt_turb_ns import gpu_mixed_ops as gmo
from rt_turb_ns import gpu_solver_ops as gso


def sync_step_params_gpu(solver: Any, dt: float, live_gate: float, nu_tot: float) -> None:
    """Async 32-byte H2D DMA updating `[dt, g_eff, h0, h1]` in `ws.params_gpu`."""
    hp = 0.25 * solver._pending_visc[0] * solver._pending_visc[1] if solver._pending_visc is not None else 0.0
    ws = solver.ws
    ws.params_cpu[0] = float(dt)
    ws.params_cpu[1] = float(math.tanh(max(live_gate, 0.0)))
    ws.params_cpu[2] = float(hp)
    ws.params_cpu[3] = float(0.25 * dt * nu_tot)
    ws.params_gpu.copy_(ws.params_cpu, non_blocking=True)


def run_periodic_graph_body(solver: Any, dt: float, live_gate: float, k_pic: int) -> None:
    """Fixed-address GPU step body captured once per `(k_pic, precision)` for `N <= 64`."""
    ws = solver.ws
    if solver.precision == "mixed":
        ws.u_work.copy_(solver.u)
        gmo.viscous_cn_inplace(solver, ws.u_work, [], atten=ws.chaos_atten, from_params=True, has_h1=True)
        u_cay, res_inf = gso.cayley_aspc_step(solver, ws.u_work, dt, live_gate, k_pic)
        gcg.compute_chaos_atten_gpu(u_cay, ws.u_work, ws.prev_du, ws.s1_f32_view(), has_fp64=solver.has_fp64, ws=ws, c_chaos=solver._cp.c_chaos, max_atten=solver._cp.max_atten)
        gmo._apply_mixed_delta(solver, u_cay)
        gmo.project_div_free_fp64(solver, solver.u)
    else:
        gmo.viscous_cn_inplace(solver, solver.u, [], atten=ws.chaos_atten, from_params=True, has_h1=True)
        u_cay, res_inf = gso.cayley_aspc_step(solver, solver.u, dt, live_gate, k_pic)
        gcg.compute_chaos_atten_gpu(u_cay, solver.u, ws.prev_du, ws.s1_f32_view(), has_fp64=solver.has_fp64, ws=ws, c_chaos=solver._cp.c_chaos, max_atten=solver._cp.max_atten)
        solver.u.copy_(u_cay)
    gso.run_triton_diag_into_out12(solver, ws.zero3, res_inf)


class GpuCudaGraphRunner:
    """Safe, bounded `CUDAGraph` manager (`N <= 64`, warm-start guarded, automatic Layer A fallback)."""

    def __init__(self, max_cached: int = 2) -> None:
        self.max_cached = int(max_cached)
        self.graphs: dict[tuple[int, str], Any] = {}
        self.order: list[tuple[int, str]] = []
        self.pool: Any = None
        self.disabled = False

    def invalidate(self) -> None:
        self.graphs.clear()
        self.order.clear()

    def can_use(self, solver: Any, flush: bool) -> bool:
        """Strictly require warm CUDA+Triton `N <= 64` periodic state (`step_idx >= 4`, ASPC ORDER=3 warm)."""
        return (
            (not self.disabled)
            and solver.device == "cuda"
            and solver.use_triton
            and solver.n <= 64
            and solver.obstacle_mask is None
            and (not flush)
            and solver.step_idx >= 4
            and solver.ws.aspc_count == 3
            and (solver.precision == "mixed" or solver._pending_visc is not None)
        )

    def run_or_capture(self, solver: Any, key: tuple[int, str], body_fn: Any) -> bool:
        """Replay cached graph or capture on side stream; on `RuntimeError`, disable & fall back."""
        if self.disabled:
            return False
        try:
            import torch

            if key in self.graphs:
                self.graphs[key].replay()
                return True
            if len(self.order) >= self.max_cached:
                old = self.order.pop(0)
                self.graphs.pop(old, None)
            if self.pool is None:
                self.pool = torch.cuda.graph_pool_handle()
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=self.pool):
                    body_fn()
            torch.cuda.current_stream().wait_stream(side)
            self.graphs[key] = graph
            self.order.append(key)
            graph.replay()
            return True
        except RuntimeError:
            self.disabled = True
            self.invalidate()
            return False
