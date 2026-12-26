//! Fused 1-pass parallel multi-scale MERA cutoff statistics & QTT-PDF.

use crate::dec_topology::PeriodicDecComplex;
use rayon::prelude::*;

pub use crate::mera_disentangler::{
    lagrangian_desweep, mat3_mul, mat3_transpose, remez3_polar_ortho, spin3_align_rotation,
};

/// Fused 1-pass parallel multi-scale (j_cut, tau_sep, flatness F_j) across all 3 strides & axes.
pub fn scale_statistics_from_field(dec: &PeriodicDecComplex, u: &[f64]) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let (nx, ny, nz, nv) = (dec.grid.nx, dec.grid.ny, dec.grid.nz, dec.grid.num_vertices());
    let slab = ny * nz;
    let st = [1usize, 2.min(nx.max(2) - 1), 3.min(nx.max(2) - 1)];
    let wrap_st = |i: usize, s: usize| if i + s < nx { i + s } else { i + s - nx };
    let slab_stats = |i: usize| -> ([f64; 3], [f64; 3]) {
        let (mut m2, mut m4) = ([0.0_f64; 3], [0.0_f64; 3]);
        let (i1, i2, i3) = (wrap_st(i, st[0]) * slab, wrap_st(i, st[1]) * slab, wrap_st(i, st[2]) * slab);
        let i0 = i * slab;
        for a in 0..3 {
            let ua = &u[a * nv..(a + 1) * nv];
            let (s0, s1, s2, s3) = (&ua[i0..i0 + slab], &ua[i1..i1 + slab], &ua[i2..i2 + slab], &ua[i3..i3 + slab]);
            for m in 0..slab {
                let v0 = s0[m];
                let d1 = s1[m] - v0; let q1 = d1 * d1; m2[0] += q1; m4[0] += q1 * q1;
                let d2 = s2[m] - v0; let q2 = d2 * d2; m2[1] += q2; m4[1] += q2 * q2;
                let d3 = s3[m] - v0; let q3 = d3 * d3; m2[2] += q3; m4[2] += q3 * q3;
            }
        }
        (m2, m4)
    };
    let parts: Vec<([f64; 3], [f64; 3])> = if nv >= 16384 {
        (0..nx).into_par_iter().with_min_len(4).map(slab_stats).collect()
    } else { (0..nx).map(slab_stats).collect() };
    let (mut m2, mut m4) = ([0.0_f64; 3], [0.0_f64; 3]);
    for (p2, p4) in parts { for s in 0..3 { m2[s] += p2[s]; m4[s] += p4[s]; } }
    let (mut j_cut, mut tau_sep, mut flatness, mut e_prev) = ([1.0; 3], [1.0; 3], [3.0; 3], 1e-12_f64);
    let inv_nv = 1.0 / (3 * nv).max(1) as f64;
    for s in 0..3 {
        let v2 = (m2[s] * inv_nv).max(1e-18);
        flatness[s] = (m4[s] * inv_nv) / (v2 * v2);
        j_cut[s] = if s == 0 { 0.5 } else { (v2 / e_prev).min(2.0) };
        tau_sep[s] = 1.0 + (flatness[s] - 3.0).abs() * 0.5;
        e_prev = v2;
    }
    (j_cut, tau_sep, flatness)
}

pub fn adaptive_mera_cutoff(j_cut: &[f64], tau_sep: &[f64], flatness: &[f64], tau_gauss: f64) -> usize {
    let n = j_cut.len().min(tau_sep.len()).min(flatness.len());
    let (sig_tau, sig_f) = (0.15 * tau_gauss.max(1e-6), 0.25);
    let mut kc = 0usize;
    for j in 0..n {
        if j_cut[j] <= 1.0 && tau_sep[j] > tau_gauss + sig_tau && flatness[j] > 3.0 + sig_f { kc = j; }
    }
    kc
}

/// Map MERA scale index to physical wavenumber shell `k_c >= N/4` so inertial cascade is never damped.
pub fn mera_physical_cutoff(grid: crate::GridShape, j_cut: &[f64], tau_sep: &[f64], flatness: &[f64], tau_gauss: f64) -> usize {
    let n_min = grid.nx.min(grid.ny).min(grid.nz);
    let stride_c = adaptive_mera_cutoff(j_cut, tau_sep, flatness, tau_gauss) + 1;
    (n_min / (2 * stride_c)).max(n_min / 4).max(1)
}

#[derive(Debug, Clone)]
pub struct QttSubgridPdf { pub grid_v: Vec<f64>, pub probs: Vec<f64> }

impl QttSubgridPdf {
    pub fn from_subgrid_energy(e_sgs: f64, n_bins: usize) -> Self {
        let sigma = ((2.0 / 3.0) * e_sgs.max(1e-16)).sqrt();
        let vmax = 5.0 * sigma;
        let dv = (2.0 * vmax) / (n_bins - 1).max(1) as f64;
        let grid_v: Vec<f64> = (0..n_bins).map(|i| -vmax + i as f64 * dv).collect();
        let raw: Vec<f64> = grid_v.iter().map(|v| (-0.5 * (v / sigma).powi(2)).exp()).collect();
        let z = raw.iter().sum::<f64>().max(1e-30);
        Self { grid_v, probs: raw.into_iter().map(|p| p / z).collect() }
    }
    pub fn implied_energy(&self) -> f64 {
        1.5 * self.grid_v.iter().zip(&self.probs).map(|(v, p)| v * v * p).sum::<f64>()
    }
}
