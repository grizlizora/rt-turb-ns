//! #12: Unified measure-preserving GENERIC + GKSL + SALT closure:
//! Frenet-Serret mask chi_FS, anisotropic 3x3 Log-SPD R = exp(S_log) > 0 coupled to strain S_0,
//! independent seeded PRNG streams per SALT pole, absorbing ball, and thermal entropy s_th.

use crate::kbn_precision::MemoryPoleKbn;
use crate::linalg_small::symmetric_eigen_full;
use crate::SplitMix64;

/// Symmetric 3x3 log-tensor S_log representing strictly SPD Reynolds stress R = exp(S_log) > 0.
#[derive(Debug, Clone, Copy)]
pub struct LogSpdStress {
    pub s: [f64; 6],
}

impl LogSpdStress {
    pub fn isotropic(e_sgs: f64) -> Self {
        let diag = ((2.0 / 3.0) * e_sgs.max(1e-18)).ln();
        Self { s: [diag, diag, diag, 0.0, 0.0, 0.0] }
    }

    fn to_dense(self) -> Vec<f64> {
        let [s00, s11, s22, s01, s02, s12] = self.s;
        vec![s00, s01, s02, s01, s11, s12, s02, s12, s22]
    }

    fn from_spectral(vals: &[f64], vecs: &[f64]) -> Self {
        let mut m = [0.0; 9];
        for r in 0..3 {
            for c in 0..3 {
                m[r * 3 + c] = (0..3).map(|k| vecs[r * 3 + k] * vals[k] * vecs[c * 3 + k]).sum();
            }
        }
        Self { s: [m[0], m[4], m[8], m[1], m[2], m[5]] }
    }

    pub fn exp_spd(&self) -> ([f64; 3], [f64; 6]) {
        let (eigs, vecs) = symmetric_eigen_full(self.to_dense(), 3);
        let exp_e = [eigs[0].exp(), eigs[1].exp(), eigs[2].exp()];
        (exp_e, Self::from_spectral(&exp_e, &vecs).s)
    }

    pub fn subgrid_energy(&self) -> f64 {
        let (exp_e, _) = self.exp_spd();
        0.5 * (exp_e[0] + exp_e[1] + exp_e[2])
    }

    /// Exact tail/adaptation energy injection: S_log^+ = log(exp(S_log^-) + (2/3) * dE * I).
    pub fn inject_energy(&mut self, delta_e: f64) {
        let (eigs, vecs) = symmetric_eigen_full(self.to_dense(), 3);
        let shift = (2.0 / 3.0) * delta_e;
        let new_log: Vec<f64> = eigs.iter().map(|&l| (l.exp() + shift).max(1e-30).ln()).collect();
        *self = Self::from_spectral(&new_log, &vecs);
    }

    /// Anisotropic strain-rate coupling updating S_log via symmetric tensor production.
    pub fn couple_strain(&mut self, strain_sym0: [f64; 5], dt: f64, c_aniso: f64) {
        let [sxx, syy, sxy, sxz, syz] = strain_sym0;
        let szz = -(sxx + syy);
        let prod = [sxx, syy, szz, sxy, sxz, syz];
        let (_, mut r_mat) = self.exp_spd();
        let tr = (r_mat[0] + r_mat[1] + r_mat[2]).max(1e-18);
        for (rk, pk) in r_mat.iter_mut().zip(prod) { *rk += dt * c_aniso * tr * pk; }
        let dense = vec![
            r_mat[0], r_mat[3], r_mat[4],
            r_mat[3], r_mat[1], r_mat[5],
            r_mat[4], r_mat[5], r_mat[2],
        ];
        let (eigs, vecs) = symmetric_eigen_full(dense, 3);
        let new_log: Vec<f64> = eigs.iter().map(|&l| l.max(1e-24).ln()).collect();
        *self = Self::from_spectral(&new_log, &vecs);
    }
}

/// Frenet-Serret surgical mask chi_FS = kappa_u^2 / (kappa_u^2 + tau_u^2 + eps).
#[inline]
pub fn frenet_serret_mask(curvature: f64, torsion: f64) -> f64 {
    let k2 = curvature * curvature;
    k2 / (k2 + torsion * torsion + 1e-24)
}

/// Complete GENERIC + GKSL + SALT closure state with independent PRNG per pole.
#[derive(Debug, Clone)]
pub struct GenericClosureState {
    pub s_log: LogSpdStress,
    pub s_th: f64,
    pub poles: Vec<MemoryPoleKbn>,
    pole_rngs: Vec<SplitMix64>,
}

impl GenericClosureState {
    pub fn new(initial_e_sgs: f64, lambdas: &[f64], seed: u64) -> Self {
        let poles = lambdas.iter().map(|&l| MemoryPoleKbn::new(l, 0.0)).collect();
        let pole_rngs = (0..lambdas.len())
            .map(|k| SplitMix64::new(seed.wrapping_add((k as u64 + 1).wrapping_mul(0x9E37_79B9))))
            .collect();
        Self { s_log: LogSpdStress::isotropic(initial_e_sgs), s_th: 0.0, poles, pole_rngs }
    }

    /// Evolve one GENERIC+GKSL step returning (effective_nu_e, absorbing_rho, mem_force_3d).
    pub fn step_closure(
        &mut self,
        dt: f64,
        grad_u_sq: f64,
        eps_phys: f64,
        p_backscatter: f64,
        chi_fs: f64,
        strain_sym0: [f64; 5],
    ) -> (f64, f64, [f64; 3]) {
        let nu_e = (eps_phys + p_backscatter.max(0.0)) * chi_fs / grad_u_sq.max(1e-18);
        let gamma_min = self.poles.iter().map(|p| p.lambda).fold(f64::INFINITY, f64::min).max(1e-6);
        let rho = (-0.5 * gamma_min * dt).exp();
        let e_sgs = self.s_log.subgrid_energy();
        let mut mem_force = [0.0; 3];
        for (idx, (pole, rng)) in self.poles.iter_mut().zip(&mut self.pole_rngs).enumerate() {
            let z = pole.step_fdt(dt, e_sgs.max(1e-12), rng.next_normal());
            mem_force[idx % 3] += z;
        }
        self.s_th += (eps_phys * dt).max(0.0);
        let net_sgs = (p_backscatter * dt).clamp(-0.5 * e_sgs, 10.0 * (e_sgs + 1e-6));
        if net_sgs != 0.0 { self.s_log.inject_energy(net_sgs); }
        self.s_log.couple_strain(strain_sym0, dt, 0.15);
        (nu_e, rho, mem_force)
    }
}
