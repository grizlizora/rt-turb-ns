//! Wall-layer boundary operator B_L (y+ < 30):
//! non-singular u_star, 1D Oustaloup D_t^{1/2}, Lighthill vorticity flux,
//! unmasked Sheaf Dual-Slack s_dual (I1-I4), and real EP3 nonnormality sensor chi_EP3.

use crate::kbn_precision::KbnF32;

/// Non-singular wall velocity scale u_star = (u_tau^4 + u_p^4 + u_t^4)^{1/4} (> 0 even at tau_w = 0).
#[inline]
pub fn non_singular_u_star(tau_w: f64, grad_p_par: f64, du_ext_dt: f64, rho: f64, nu: f64) -> f64 {
    let u_tau = (tau_w.abs() / rho).sqrt();
    let u_p = (nu * grad_p_par.abs() / rho).cbrt();
    let u_t = (nu * du_ext_dt.abs()).cbrt();
    (u_tau.powi(4) + u_p.powi(4) + u_t.powi(4)).powf(0.25)
}

/// Exact Lighthill wall vorticity flux J_omega^wall = +(1/rho) * (n_inward x grad_par p_w).
#[inline]
pub fn lighthill_vorticity_flux(n_inward: [f64; 3], grad_p_par: [f64; 3], rho: f64) -> [f64; 3] {
    let inv = 1.0 / rho;
    [
        inv * (n_inward[1] * grad_p_par[2] - n_inward[2] * grad_p_par[1]),
        inv * (n_inward[2] * grad_p_par[0] - n_inward[0] * grad_p_par[2]),
        inv * (n_inward[0] * grad_p_par[1] - n_inward[1] * grad_p_par[0]),
    ]
}

/// Real EP3 velocity-gradient nonnormality sensor chi_EP3 = ||G^T G - G G^T||_F / (2 ||G||_F^2 + eps).
/// Strictly 0 for normal/symmetric/pure-rotation flows; > 0 in separated shear layers.
pub fn ep3_nonnormality(g: [[f64; 3]; 3]) -> f64 {
    let mut norm2 = 0.0;
    let (mut gtg, mut ggt) = ([[0.0; 3]; 3], [[0.0; 3]; 3]);
    for i in 0..3 {
        for j in 0..3 {
            norm2 += g[i][j] * g[i][j];
            for (k, gk) in g.iter().enumerate() {
                gtg[i][j] += gk[i] * gk[j];
                ggt[i][j] += g[i][k] * g[j][k];
            }
        }
    }
    let mut comm2 = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            let d = gtg[i][j] - ggt[i][j];
            comm2 += d * d;
        }
    }
    comm2.sqrt() / (2.0 * norm2 + 1e-24)
}

/// 1D Oustaloup rational approximation of D_t^{1/2} in exact partial fractions with FP32 KBN states.
#[derive(Debug, Clone)]
pub struct OustaloupHalfDerivative {
    pub c_inf: f64,
    pub poles: Vec<f64>,
    pub residues: Vec<f64>,
    pub states: Vec<KbnF32>,
    prev_u: f64,
}

impl OustaloupHalfDerivative {
    pub fn new(w_min: f64, w_max: f64, n_poles: usize) -> Self {
        assert!(w_min > 0.0 && w_max > w_min && n_poles >= 5);
        let ratio = w_max / w_min;
        let (mut zeros, mut poles) = (Vec::with_capacity(n_poles), Vec::with_capacity(n_poles));
        for k in 0..n_poles {
            let (kf, nf) = (k as f64, n_poles as f64);
            zeros.push(w_min * ratio.powf((kf + 0.25) / nf));
            poles.push(w_min * ratio.powf((kf + 0.75) / nf));
        }
        let wg = (w_min * w_max).sqrt();
        let mag: f64 = zeros.iter().zip(&poles)
            .map(|(z, p)| ((wg * wg + z * z) / (wg * wg + p * p)).sqrt())
            .product();
        let c_inf = wg.sqrt() / mag;
        let mut residues = Vec::with_capacity(n_poles);
        for j in 0..n_poles {
            let mut r = c_inf * (zeros[j] - poles[j]);
            for k in 0..n_poles {
                if k != j { r *= (zeros[k] - poles[j]) / (poles[k] - poles[j]); }
            }
            residues.push(r);
        }
        Self { c_inf, poles, residues, states: vec![KbnF32::new(0.0); n_poles], prev_u: 0.0 }
    }

    pub fn step(&mut self, u_curr: f64, dt: f64) -> f64 {
        let du = u_curr - self.prev_u;
        let mut out = self.c_inf * u_curr;
        for j in 0..self.poles.len() {
            let p = self.poles[j];
            let pdt = p * dt;
            let alpha = -(-pdt).exp_m1();
            let w1 = if pdt > 1e-6 { (pdt - alpha) / (p * pdt) } else { 0.5 * dt * (1.0 - pdt / 3.0) };
            let z = self.states[j].value_f64();
            self.states[j].add_delta(-alpha * z + (alpha / p) * self.prev_u + w1 * du);
            out += self.residues[j] * self.states[j].value_f64();
        }
        self.prev_u = u_curr;
        out
    }

    pub fn wall_shear_stress(&mut self, u_ext: f64, dt: f64, rho: f64, nu: f64) -> f64 {
        rho * nu.sqrt() * self.step(u_ext, dt)
    }
}

/// Unmasked Sheaf Dual-Slack passivity guard (s_dual < 0 exposes passivity violation!).
#[derive(Debug, Clone, Copy)]
pub struct WallSeamAudit {
    pub s_dual: f64,
    pub chi_ep3: f64,
    pub separated_fraction: f64,
    pub handoff_to_puzzle8: bool,
    pub caustic_warning: bool,
}

pub fn audit_wall_seam(
    seam_power_in: f64,
    wall_dissipation: f64,
    grad_u: [[f64; 3]; 3],
    separated_fraction: f64,
    mean_curvature_h: f64,
    delta_star: f64,
) -> WallSeamAudit {
    let s_dual = wall_dissipation - seam_power_in;
    let chi_ep3 = ep3_nonnormality(grad_u);
    let pi_pass = s_dual / (wall_dissipation + seam_power_in.abs() + 1e-18);
    WallSeamAudit {
        s_dual,
        chi_ep3,
        separated_fraction,
        handoff_to_puzzle8: pi_pass < 0.0 || (2.0 * chi_ep3 * chi_ep3) > pi_pass,
        caustic_warning: mean_curvature_h.abs() * delta_star >= 1.0,
    }
}
