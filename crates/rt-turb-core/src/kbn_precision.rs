//! #12: Anti-swamping mixed precision (`FP32 Kahan-Neumaier` + FP64 `-expm1`)
//! with periodic compensation folding, plus exact IEEE BF16 quantizer for falsification.

/// IEEE-754 bfloat16 round-to-nearest-even quantization (7 mantissa bits, u_mach = 2^-8).
#[inline]
pub fn bf16_round(x: f32) -> f32 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    f32::from_bits(bits.wrapping_add(0x7FFF + lsb) & 0xFFFF_0000)
}

/// FP32 Kahan-Neumaier (KBN) compensated accumulator with periodic comp->sum folding.
#[derive(Debug, Clone, Copy, Default)]
pub struct KbnF32 {
    pub sum: f32,
    pub comp: f32,
    steps: u32,
}

impl KbnF32 {
    pub fn new(initial: f64) -> Self {
        let sum = initial as f32;
        let comp = (initial - sum as f64) as f32;
        Self { sum, comp, steps: 0 }
    }

    /// Add incremental delta in f64 with Kahan-Neumaier compensation in FP32 storage.
    #[inline]
    pub fn add_delta(&mut self, delta: f64) {
        let x = delta as f32;
        let t = self.sum + x;
        if self.sum.abs() >= x.abs() {
            self.comp += (self.sum - t) + x;
        } else {
            self.comp += (x - t) + self.sum;
        }
        self.sum = t;
        self.steps = self.steps.wrapping_add(1);
        if self.steps & 0x3FF == 0 || self.comp.abs() > 1e-4 * self.sum.abs().max(1.0) {
            self.fold_comp();
        }
    }

    #[inline]
    pub fn fold_comp(&mut self) {
        let next = self.sum + self.comp;
        self.comp += self.sum - next;
        self.sum = next;
    }

    #[inline]
    pub fn value_f64(&self) -> f64 {
        self.sum as f64 + self.comp as f64
    }
}

/// Slow Oustaloup / SoG memory pole evolved via incremental `-expm1` (FP64) + `FP32 KBN`.
#[derive(Debug, Clone, Copy)]
pub struct MemoryPoleKbn {
    pub lambda: f64,
    pub state: KbnF32,
}

impl MemoryPoleKbn {
    pub fn new(lambda: f64, init: f64) -> Self {
        assert!(lambda > 0.0, "Pole decay rate lambda must be > 0");
        Self { lambda, state: KbnF32::new(init) }
    }

    /// Exact FDT-preserving Ornstein-Uhlenbeck step:
    /// Z_{n+1} = Z_n + (-alpha * Z_n + beta * sqrt(target_var) * xi_n).
    #[inline]
    pub fn step_fdt(&mut self, dt: f64, target_var: f64, unit_normal: f64) -> f64 {
        let x = self.lambda * dt;
        let alpha = -(-x).exp_m1();
        let beta = (-(-2.0 * x).exp_m1()).max(0.0).sqrt();
        let z = self.state.value_f64();
        let delta = -alpha * z + beta * target_var.max(0.0).sqrt() * unit_normal;
        self.state.add_delta(delta);
        self.state.value_f64()
    }

    #[inline]
    pub fn step_deterministic(&mut self, dt: f64, forcing: f64) -> f64 {
        let alpha = -(-self.lambda * dt).exp_m1();
        let z = self.state.value_f64();
        let delta = -alpha * z + (alpha / self.lambda) * forcing;
        self.state.add_delta(delta);
        self.state.value_f64()
    }
}

/// Naive BF16 evolution of the same pole (demonstrates swamping/freezing when lambda*dt < u_mach/2).
pub fn step_pole_bf16_naive(z_bf16: f32, lambda: f64, dt: f64) -> f32 {
    let alpha = (-(-lambda * dt).exp_m1()) as f32;
    let delta = bf16_round(-alpha * z_bf16);
    bf16_round(z_bf16 + delta)
}
