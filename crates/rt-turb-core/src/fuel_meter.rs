//! True Sparse <-> Dense `BumplessField` storage with live i128 momentum from Psi,
//! re-exporting `FuelMeter`, `ExecutionMode`, and prime-moduli CRT `ozaki_ii_crt_dot`.

use crate::dec_topology::PeriodicDecComplex;
use crate::generic_closure::LogSpdStress;

pub use crate::fuel_hysteresis::{ExecutionMode, FuelMeter};
pub use crate::ozaki_crt::ozaki_ii_crt_dot;

/// Real Sparse vs Dense representation of 2-form potential Psi (no fake enum flag!).
#[derive(Debug, Clone)]
pub enum PsiStorage {
    Sparse { len: usize, entries: Vec<(usize, f64)> },
    Dense(Vec<f64>),
}

impl PsiStorage {
    pub fn to_dense_vec(&self) -> Vec<f64> {
        match self {
            Self::Dense(v) => v.clone(),
            Self::Sparse { len, entries } => {
                let mut v = vec![0.0; *len];
                for &(idx, val) in entries { v[idx] = val; }
                v
            }
        }
    }
}

/// Bumpless Sparse <-> Dense transfer via 2-form Psi + live i128 0-mode momentum + single E_tot.
#[derive(Debug, Clone)]
pub struct BumplessField {
    pub psi: PsiStorage,
    pub harmonic_mom_i128: [i128; 3],
    pub s_log: LogSpdStress,
    pub s_th: f64,
}

impl BumplessField {
    pub fn new(psi_dense: Vec<f64>, momentum_zero: [f64; 3], e_sgs: f64) -> Self {
        let scale = (1_u128 << 40) as f64;
        let harmonic_mom_i128 = std::array::from_fn(|a| (momentum_zero[a] * scale).round() as i128);
        let entries: Vec<(usize, f64)> = psi_dense.iter().enumerate()
            .filter(|(_, &v)| v.abs() > 1e-15).map(|(i, &v)| (i, v)).collect();
        Self {
            psi: PsiStorage::Sparse { len: psi_dense.len(), entries },
            harmonic_mom_i128,
            s_log: LogSpdStress::isotropic(e_sgs),
            s_th: 0.0,
        }
    }

    /// Zero-RAM lazy constructor for `RtTurbEngine` (`entries: Vec::new()`, `0 B/DOF` until switch!).
    pub fn new_lazy(len: usize, momentum_zero: [f64; 3], e_sgs: f64) -> Self {
        let scale = (1_u128 << 40) as f64;
        Self {
            psi: PsiStorage::Sparse { len, entries: Vec::new() },
            harmonic_mom_i128: std::array::from_fn(|a| (momentum_zero[a] * scale).round() as i128),
            s_log: LogSpdStress::isotropic(e_sgs),
            s_th: 0.0,
        }
    }

    /// Release cached `psi` payload after write-back to `u` while preserving active `ExecutionMode`.
    pub fn clear_psi_payload(&mut self) {
        self.psi = match &self.psi {
            PsiStorage::Sparse { len, .. } => PsiStorage::Sparse { len: *len, entries: Vec::new() },
            PsiStorage::Dense(_) => PsiStorage::Dense(Vec::new()),
        };
    }

    pub fn mode(&self) -> ExecutionMode {
        match self.psi {
            PsiStorage::Sparse { .. } => ExecutionMode::Sparse,
            PsiStorage::Dense(_) => ExecutionMode::Dense,
        }
    }

    pub fn reconstruct_u(&self, dec: &PeriodicDecComplex, star1: &[f64], star2: &[f64]) -> Vec<f64> {
        let psi_vec = self.psi.to_dense_vec();
        let s2p: Vec<f64> = psi_vec.iter().zip(star2).map(|(p, s)| p * s).collect();
        let mut out = vec![0.0; s2p.len()];
        crate::matrix_free_dec::apply_b2(dec.grid, &s2p, &mut out);
        for (v, &s) in out.iter_mut().zip(star1) { *v /= s; }
        out
    }

    /// Recompute actual 3D net momentum directly from `reconstruct_u` + harmonic zero-mode lock.
    pub fn net_momentum_i128(&self, dec: &PeriodicDecComplex, star1: &[f64], star2: &[f64]) -> [i128; 3] {
        let u = self.reconstruct_u(dec, star1, star2);
        let nv = dec.grid.num_vertices();
        let scale = (1_u128 << 40) as f64;
        std::array::from_fn(|a| {
            let coex_sum: f64 = u[(a * nv)..((a + 1) * nv)].iter().zip(&star1[(a * nv)..((a + 1) * nv)])
                .map(|(ui, si)| ui * si).sum();
            self.harmonic_mom_i128[a] + (coex_sum * scale).round() as i128
        })
    }

    pub fn total_energy(&self, dec: &PeriodicDecComplex, star1: &[f64], star2: &[f64]) -> f64 {
        let u = self.reconstruct_u(dec, star1, star2);
        let e_res = 0.5 * u.iter().zip(star1).map(|(ui, si)| ui * ui * si).sum::<f64>();
        e_res + self.s_log.subgrid_energy() + self.s_th
    }

    pub fn heap_bytes(&self) -> usize {
        match &self.psi {
            PsiStorage::Dense(v) => v.capacity() * 8,
            PsiStorage::Sparse { entries, .. } => entries.capacity() * std::mem::size_of::<(usize, f64)>(),
        }
    }

    /// Genuine Sparse <-> Dense representation switch transferring truncated tail energy into S_log.
    /// Returns `true` if mode switched, `false` if rolled back to preserve thermodynamic passivity.
    pub fn switch_mode(&mut self, dec: &PeriodicDecComplex, star1: &[f64], star2: &[f64], drop_tol: f64) -> bool {
        let prev_mode = self.mode();
        let e_before = self.total_energy(dec, star1, star2);
        let next_psi = match &self.psi {
            PsiStorage::Sparse { .. } => PsiStorage::Dense(self.psi.to_dense_vec()),
            PsiStorage::Dense(v) => {
                let entries: Vec<(usize, f64)> = v.iter().enumerate()
                    .filter(|(_, &val)| val.abs() >= drop_tol).map(|(i, &val)| (i, val)).collect();
                PsiStorage::Sparse { len: v.len(), entries }
            }
        };
        let prev_psi = std::mem::replace(&mut self.psi, next_psi);
        let delta_e = e_before - self.total_energy(dec, star1, star2);
        if delta_e > 0.0 || self.s_log.subgrid_energy() > -delta_e + 1e-12 {
            self.s_log.inject_energy(delta_e);
            self.mode() != prev_mode
        } else {
            self.psi = prev_psi;
            false
        }
    }
}
