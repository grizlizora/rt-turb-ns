"""Pre-Allocated 4-Slot `GpuLambWorkspace`:
Contiguous `_s12` backing `s1/s2` + `fft_buf3_view()`, FP64 `rhs64_view()`/`fft64_buf_view()`,
fixed-age ASPC ring (`CUDAGraph`-safe), `u_work` (mixed-only), & pre-allocated GPU scalar buffers."""

from __future__ import annotations

from typing import Any

from rt_turb_ns.triton_step_fusion import triton_aspc_predict_into


class GpuLambWorkspace:
    """Zero-allocation per-step GPU workspace matching Rust's 4-color liveness layout."""

    def __init__(
        self, n: int, device: Any, dtype: Any, vendor_device: str,
        use_triton: bool, has_fp64: bool, need_u_work: bool = False,
    ) -> None:
        import torch

        self.n, self.device, self.dtype = int(n), device, dtype
        self.vendor_device, self.use_triton, self.has_fp64 = vendor_device, use_triton, has_fp64
        self.can_out_fft = vendor_device not in {"mps", "dml"}
        self.cdtype = torch.complex128 if dtype == torch.float64 else torch.complex64
        self.acc_dtype = torch.float64 if has_fp64 else torch.float32
        shape3 = (3, self.n, self.n, self.n)

        # 4 scratch slots (`s1, s2` contiguous in `_s12` for 0-VRAM batched-3 FFT) + scalar `rhs`
        self.s0 = torch.empty(shape3, dtype=dtype, device=device)
        self._s12 = torch.empty((2, 3, self.n, self.n, self.n), dtype=dtype, device=device)
        self.s1, self.s2 = self._s12[0], self._s12[1]
        self.s3 = torch.empty(shape3, dtype=dtype, device=device)
        self.rhs = torch.empty((self.n, self.n, self.n), dtype=dtype, device=device)
        self.u_work = torch.empty(shape3, dtype=torch.float32, device=device) if need_u_work else None

        # Fixed-age FP32 ASPC ring (0=newest, 1=prev, 2=oldest; CUDAGraph-safe!) + FP32 prev_du
        self.aspc_hist = torch.zeros((3, 3, self.n, self.n, self.n), dtype=torch.float32, device=device)
        self.prev_du = torch.zeros(shape3, dtype=torch.float32, device=device)
        self.aspc_count = 0

        # Pre-allocated Anderson AA(3) + GPU Gram/scale/reduction buffers
        self.aa_g = [torch.empty(shape3, dtype=dtype, device=device) for _ in range(3)]
        self.aa_f = [torch.empty(shape3, dtype=torch.float32, device=device) for _ in range(3)]
        self.aa_f_scale = [torch.ones((), dtype=self.acc_dtype, device=device) for _ in range(3)]
        self.aa_w = torch.zeros((4,), dtype=dtype, device=device)
        self.aa_ff: list[list[Any]] = []
        self.aa_len = 0
        self.aa_ff_gpu = torch.zeros((3, 3), dtype=self.acc_dtype, device=device)
        self.aa_scale_gpu = torch.ones((3,), dtype=self.acc_dtype, device=device)
        self.aa_sc_cur = torch.ones((), dtype=dtype, device=device)

        # CUDAGraph-safe step params & reduction/diagnostic scratch (tiny KB buffers)
        pin = vendor_device in {"cuda", "rocm"} and torch.cuda.is_available()
        self.params_gpu = torch.zeros((4,), dtype=self.acc_dtype, device=device)
        self.params_cpu = torch.zeros((4,), dtype=torch.float64, pin_memory=pin)
        self.zero3 = torch.zeros((3,), dtype=self.acc_dtype, device=device)
        self.mu3, self.mo3 = torch.zeros((3,), dtype=dtype, device=device), torch.zeros((3,), dtype=dtype, device=device)
        self.res_inf = torch.zeros((), dtype=dtype, device=device)
        self.chaos_atten = torch.zeros((), dtype=self.acc_dtype, device=device)
        self.red_blocks = 64 if self.n <= 32 else 128
        self.red_part = torch.zeros((self.red_blocks, 4), dtype=self.acc_dtype, device=device)
        self.aspc_flag = torch.zeros((1,), dtype=torch.int32, device=device)
        self.diag_sum = torch.empty((self.n * self.n, 6), dtype=self.acc_dtype, device=device) if use_triton else None
        self.diag_max = torch.empty((self.n * self.n, 2), dtype=self.acc_dtype, device=device) if use_triton else None
        self.diag_e64 = torch.empty((self.n * self.n,), dtype=torch.float64, device=device) if (use_triton and need_u_work) else None
        self.diag_max64 = torch.empty((self.n * self.n, 2), dtype=torch.float64, device=device) if (use_triton and need_u_work) else None
        self.diag_out12 = torch.zeros((12,), dtype=self.acc_dtype, device=device) if use_triton else None

    def reset(self) -> None:
        self.prev_du.zero_()
        self.chaos_atten.zero_()
        self.aspc_count = 0
        self.aa_reset()

    def aa_reset(self) -> None:
        self.aa_len = 0
        self.aa_ff.clear()

    def fft_buf_view(self) -> Any:
        nz_h = self.n // 2 + 1
        return self.s2.view(-1)[: 2 * self.n * self.n * nz_h].view(self.cdtype).view(self.n, self.n, nz_h)

    def fft_buf3_view(self) -> Any:
        """Zero-alloc batched 3-component complex view `(3, n, n, n//2+1)` aliasing `_s12`."""
        nz_h = self.n // 2 + 1
        return self._s12.view(-1)[: 6 * self.n * self.n * nz_h].view(self.cdtype).view(3, self.n, self.n, nz_h)

    def rhs64_view(self) -> Any:
        """Zero-alloc scalar FP64 `(n, n, n)` Helmholtz buffer aliasing `s3`."""
        import torch

        return self.s3.view(torch.uint8).view(-1)[: 8 * (self.n**3)].view(torch.float64).view(self.n, self.n, self.n)

    def fft64_buf_view(self) -> Any:
        """Zero-alloc scalar complex128 `(n, n, n//2+1)` FFT buffer aliasing `s2` (`n >= 4`)."""
        import torch

        nz_h = self.n // 2 + 1
        return self.s2.view(torch.uint8).view(-1)[: 16 * self.n * self.n * nz_h].view(torch.complex128).view(self.n, self.n, nz_h)

    def s1_f32_view(self) -> Any:
        import torch

        if self.dtype == torch.float32:
            return self.s1
        return self.s1.view(torch.float32).view(-1)[: 3 * (self.n**3)].view(3, self.n, self.n, self.n)

    def aspc_predict_into(self, u: Any, dst: Any) -> None:
        import torch

        if self.aspc_count < 2:
            dst.copy_(u)
            return
        if self.use_triton and u.is_cuda:
            triton_aspc_predict_into(u, self, dst, 3 if self.aspc_count >= 3 else 2)
            return
        if self.aspc_count >= 3:
            dst.copy_(self.aspc_hist[0]).mul_(2.5).add_(self.aspc_hist[1], alpha=-2.0).add_(self.aspc_hist[2], alpha=0.5)
        else:
            dst.copy_(self.aspc_hist[0]).mul_(2.0).add_(self.aspc_hist[1], alpha=-1.0)
        torch.where((dst - u).abs().max() > 0.5 * u.abs().max().clamp(min=1e-6), u, dst, out=dst)

    def aspc_push(self, u_next: Any) -> None:
        """Fixed-age shift (`hist[2] <- hist[1] <- hist[0] <- u_next`) for CUDAGraph pointer stability."""
        self.aspc_hist[2].copy_(self.aspc_hist[1])
        self.aspc_hist[1].copy_(self.aspc_hist[0])
        self.aspc_hist[0].copy_(u_next)
        self.aspc_count = min(self.aspc_count + 1, 3)

    def aa_push(self, cand: Any, res_f32: Any, res_scale: Any, rr: Any, rf: list[Any]) -> None:
        """Fixed-slot push into 3-slot Anderson history (zero pointer rotation, zero allocs)."""
        if self.aa_len < 3:
            idx = self.aa_len
            self.aa_g[idx].copy_(cand); self.aa_f[idx].copy_(res_f32); self.aa_f_scale[idx].copy_(res_scale)
            for row, rfi in zip(self.aa_ff, rf, strict=True):
                row.append(rfi)
            self.aa_ff.append([*rf, rr])
            self.aa_len += 1
        else:
            self.aa_g[0].copy_(self.aa_g[1]); self.aa_g[1].copy_(self.aa_g[2]); self.aa_g[2].copy_(cand)
            self.aa_f[0].copy_(self.aa_f[1]); self.aa_f[1].copy_(self.aa_f[2]); self.aa_f[2].copy_(res_f32)
            self.aa_f_scale[0].copy_(self.aa_f_scale[1]); self.aa_f_scale[1].copy_(self.aa_f_scale[2]); self.aa_f_scale[2].copy_(res_scale)
            self.aa_ff = [row[1:] + [rfi] for row, rfi in zip(self.aa_ff[1:], rf[1:], strict=True)]
            self.aa_ff.append([rf[1], rf[2], rr])
