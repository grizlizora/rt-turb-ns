//! Magic-free `FuelMeter` tracking log-cost ratio y_n = ln(C_sparse / C_dense) around y* = 0.0
//! with Landau Cusp hysteresis +-2*sigma_n via Welford online variance.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionMode {
    Sparse,
    Dense,
}

/// Magic-free FuelMeter tracking log-cost ratio y_n = ln(C_sparse / C_dense) around y* = 0.0.
#[derive(Debug, Clone)]
pub struct FuelMeter {
    pub mode: ExecutionMode,
    pub count: u64,
    pub mean_y: f64,
    m2_y: f64,
    pub switches: u64,
}

impl FuelMeter {
    pub fn new(initial_mode: ExecutionMode) -> Self {
        Self { mode: initial_mode, count: 0, mean_y: 0.0, m2_y: 0.0, switches: 0 }
    }

    pub fn sigma(&self) -> f64 {
        if self.count < 2 { 0.0 } else { (self.m2_y / (self.count - 1) as f64).sqrt() }
    }

    /// Observe (c_sparse, c_dense) at macro-step boundary; Landau Cusp hysteresis +-2*sigma_n
    /// strictly around exact equilibrium y* = 0.0 (zero chattering inside |y_n| < 2*sigma_n).
    pub fn observe(&mut self, c_sparse: f64, c_dense: f64) -> bool {
        let y = (c_sparse.max(1e-18) / c_dense.max(1e-18)).ln();
        self.count += 1;
        let delta = y - self.mean_y;
        self.mean_y += delta / self.count as f64;
        self.m2_y += delta * (y - self.mean_y);
        let band = 2.0 * self.sigma();
        let next = match self.mode {
            ExecutionMode::Sparse if self.count >= 3 && y > band => ExecutionMode::Dense,
            ExecutionMode::Dense if self.count >= 3 && y < -band => ExecutionMode::Sparse,
            other => other,
        };
        if next != self.mode { self.mode = next; self.switches += 1; true } else { false }
    }
}
