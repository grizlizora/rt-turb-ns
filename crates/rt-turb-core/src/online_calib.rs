//! Zero-pretraining online self-calibration directly on 3D fields:
//! 1-loop FRG Kolmogorov scale flow h_eff(Re_Delta, chi_EP3), Ward alpha = 2*h/(1+h),
//! spinodal Landau Cusp (1/729), kernel projection, & smooth tanh Lyapunov guard.

pub use crate::calib_metrics::{
    compute_germano_residual_3d, estimate_field_holder_h, estimate_local_holder,
};

/// Exact FRG + Ward scale exponent: alpha = 2*h / (1 + h).
#[inline]
pub fn frg_ward_alpha(h_loc: f64) -> f64 {
    let h = if h_loc.is_finite() { h_loc.clamp(0.05, 1.0) } else { 0.5 };
    (2.0 * h) / (1.0 + h)
}

#[inline]
pub fn frg_kolmogorov_h_eff_with(h_res: f64, chi_ep3: f64, re_delta: f64, rd_0: f64) -> f64 {
    let chi = if chi_ep3.is_finite() { chi_ep3.clamp(0.0, 0.9) } else { 0.0 };
    let h_inf = ((1.0 / 3.0) * (1.0 - chi * chi)).max(0.05);
    let rd = if re_delta.is_finite() { re_delta.max(0.0) } else { 0.0 };
    let hr = if h_res.is_finite() { h_res.clamp(0.05, 1.0) } else { 0.5 };
    let rg_weight = (1.0 + rd / rd_0.max(0.1)).powf(-0.25);
    (h_inf + (hr - h_inf) * rg_weight).clamp(0.05, 1.0)
}

#[inline]
pub fn frg_kolmogorov_h_eff(h_res: f64, chi_ep3: f64, re_delta: f64) -> f64 {
    frg_kolmogorov_h_eff_with(h_res, chi_ep3, re_delta, 1.0)
}

/// Smooth Landau Cusp gate using exact cubic spinodal constant `c_spin / 729`.
#[inline]
pub fn landau_cusp_gate_with(alpha: f64, turb_intensity: f64, c_spin: f64) -> f64 {
    let x = (1.0 - alpha).max(0.0) * turb_intensity.max(0.0);
    let x4 = x * x * x * x;
    x4 / (x4 + c_spin.max(0.05) / 729.0)
}

#[inline]
pub fn landau_cusp_gate(alpha: f64, turb_intensity: f64) -> f64 {
    landau_cusp_gate_with(alpha, turb_intensity, 1.0)
}

pub use landau_cusp_gate_with as landau_cusp_gate_scaled;

/// CoWFastLinear orthogonal projection of parameter update delta_theta into ker(A) (||A*d|| = 0).
pub fn project_into_kernel(a_rows: &[[f64; 3]], mut delta_theta: [f64; 3]) -> [f64; 3] {
    let mut basis: Vec<[f64; 3]> = Vec::with_capacity(a_rows.len());
    for &row in a_rows {
        let mut q = row;
        for b in &basis {
            let proj = q[0] * b[0] + q[1] * b[1] + q[2] * b[2];
            for k in 0..3 { q[k] -= proj * b[k]; }
        }
        let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt();
        if norm > 1e-14 {
            for v in &mut q { *v /= norm; }
            basis.push(q);
        }
    }
    for b in &basis {
        let proj = delta_theta[0] * b[0] + delta_theta[1] * b[1] + delta_theta[2] * b[2];
        for k in 0..3 { delta_theta[k] -= proj * b[k]; }
    }
    delta_theta
}

/// Online self-calibrator driven by live 1-loop FRG flow & smooth tanh Lyapunov barrier.
#[derive(Debug, Clone)]
pub struct OnlineCalibrator {
    pub alpha: f64, pub theta: [f64; 3], pub g_cusp: f64, pub g_casc: f64,
    pub inv_tau_homeo: f64, pub omega_b: f64, initialized: bool,
}

impl OnlineCalibrator {
    pub fn new(omega_b: f64) -> Self {
        Self { alpha: 1.0, theta: [0.16, 0.0, 0.0], g_cusp: 0.0, g_casc: 0.0, inv_tau_homeo: 0.0, omega_b: omega_b.max(1e-6), initialized: false }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update_frg_with(
        &mut self, h_res: f64, chi_ep3: f64, re_delta: f64, omega_eddy: f64,
        turb_intensity: f64, germano_residual: [f64; 3], constraints: &[[f64; 3]],
        dt: f64, rd_0: f64, c_spin: f64,
    ) -> f64 {
        let h_eff = frg_kolmogorov_h_eff_with(h_res, chi_ep3, re_delta, rd_0);
        let alpha_target = frg_ward_alpha(h_eff);
        self.omega_b = 1.0 / (3.0_f64.sqrt() * dt.max(1e-9));
        let limit = 2.0 * self.omega_b;
        self.inv_tau_homeo = limit * (omega_eddy.max(1e-4) / limit).tanh();
        let blend = -(-self.inv_tau_homeo * dt).exp_m1();
        if !self.initialized { self.alpha = alpha_target; self.initialized = true; }
        else { self.alpha += blend * (alpha_target - self.alpha); }
        self.g_cusp = landau_cusp_gate_with(self.alpha, turb_intensity, c_spin);
        self.g_casc = landau_cusp_gate_with(frg_ward_alpha(h_res), turb_intensity, c_spin);
        let raw = std::array::from_fn(|k| blend * self.g_cusp * germano_residual[k]);
        for (th, ds) in self.theta.iter_mut().zip(project_into_kernel(constraints, raw)) { *th += ds; }
        self.alpha
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update_frg(
        &mut self, h_res: f64, chi_ep3: f64, re_delta: f64, omega_eddy: f64,
        turb_intensity: f64, germano_residual: [f64; 3], constraints: &[[f64; 3]], dt: f64,
    ) -> f64 {
        self.update_frg_with(h_res, chi_ep3, re_delta, omega_eddy, turb_intensity, germano_residual, constraints, dt, 1.0, 1.0)
    }

    pub fn update(
        &mut self, h_loc: f64, omega_eddy: f64, turb_intensity: f64,
        germano_residual: [f64; 3], constraints: &[[f64; 3]], dt: f64,
    ) -> f64 {
        self.update_frg(h_loc, 0.0, 0.0, omega_eddy, turb_intensity, germano_residual, constraints, dt)
    }
}
