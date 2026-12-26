//! First-Principles 8-Parameter Physical Closure (`ClosureParams`):
//! 100% backward-compatible defaults (`c_eddy = 0.0`) with strict physical bounds & unified eddy law.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClosureParams {
    pub c_eddy: f64,
    pub c_cap: f64,
    pub c_mem: f64,
    pub rd_0: f64,
    pub c_spin: f64,
    pub theta_0: f64,
    pub c_chaos: f64,
    pub max_atten: f64,
}

pub const CLOSURE_BOUNDS: [(f64, f64); 8] = [
    (0.0, 0.35), // c_eddy
    (0.005, 0.25), // c_cap
    (0.0, 5e-3), // c_mem
    (0.1, 50.0), // rd_0
    (0.05, 10.0), // c_spin
    (0.0, 0.5), // theta_0
    (0.0, 2.0), // c_chaos
    (0.0, 0.40), // max_atten
];

impl Default for ClosureParams {
    fn default() -> Self {
        Self {
            c_eddy: 0.0,
            c_cap: 0.02,
            c_mem: 1e-4,
            rd_0: 1.0,
            c_spin: 1.0,
            theta_0: 0.16,
            c_chaos: 0.5,
            max_atten: 0.15,
        }
    }
}

impl ClosureParams {
    #[inline]
    pub fn clamp_valid(self) -> Self {
        let arr = self.to_array();
        let mut out = [0.0; 8];
        for i in 0..8 {
            let (lo, hi) = CLOSURE_BOUNDS[i];
            let v = if arr[i].is_finite() { arr[i] } else { Self::default().to_array()[i] };
            out[i] = v.clamp(lo, hi);
        }
        Self::from_array(out)
    }

    #[inline]
    pub fn to_array(self) -> [f64; 8] {
        [self.c_eddy, self.c_cap, self.c_mem, self.rd_0, self.c_spin, self.theta_0, self.c_chaos, self.max_atten]
    }

    #[inline]
    pub fn from_array(a: [f64; 8]) -> Self {
        Self { c_eddy: a[0], c_cap: a[1], c_mem: a[2], rd_0: a[3], c_spin: a[4], theta_0: a[5], c_chaos: a[6], max_atten: a[7] }
    }

    /// Unified scale-aware eddy viscosity: `(c_eddy * h_min)^2 * omega_rms * chi_fs * c_scale`.
    #[inline]
    pub fn eddy_viscosity(self, h_min: f64, enstrophy: f64, vol: f64, chi_fs: f64, c_scale: f64) -> f64 {
        if self.c_eddy <= 0.0 { return 0.0; }
        let omega_rms = (2.0 * enstrophy.max(0.0) / vol.max(1e-12)).sqrt();
        (self.c_eddy * h_min).powi(2) * omega_rms * chi_fs * c_scale
    }

    /// cascade-gated total viscosity: `g_cusp` gates legacy `nu_e`; `g_casc(h_res)` gates `nu_eddy`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn total_viscosity(self, nu: f64, nu_e: f64, nu_eddy: f64, g_cusp: f64, g_casc: f64, h_min: f64, dt_sub: f64) -> f64 {
        nu + (nu_e * g_cusp + nu_eddy * g_casc).min(self.c_cap * h_min * h_min / dt_sub.max(1e-12))
    }
}
