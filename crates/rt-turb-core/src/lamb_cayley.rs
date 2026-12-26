//! 4-color liveness-aliased Symanzik O(h^4) Beltrami-Lamb + midpoint
//! Cayley/ASPC/AA(3), zero-RAM `HodgeDiag`, fused diagnostics, & automatic AMG fallback.

use crate::dec_topology::PeriodicDecComplex;
use crate::lamb_kernels::fused_beltrami_lamb_passes;
use crate::lamb_workspace::{compute_invariants_and_diag, is_translation_invariant_diag, viscous_cg_fallback};
use crate::matrix_free_dec::{apply_b1_m1_hodge, apply_sub_d0_fused};
use crate::matrix_free_stencils::apply_k_curl_sym4;
use crate::semi_coarsening_amg::{AmgWorkspace, SemiCoarseningAmg};
use crate::solver_accel::{eisenstat_walker_tol, FischerSubspace};
use crate::spectral_dec::{SpectralDec, SpectralWorkspace};
use crate::{max_abs_finite, GridShape, HodgeDiag};
use rayon::prelude::*;

pub use crate::lamb_workspace::{Invariants3D, LambWorkspace};

pub struct LambCayleyCore {
    pub dec: PeriodicDecComplex, pub star1: HodgeDiag, pub star2: HodgeDiag,
    pub amg: Option<SemiCoarseningAmg>, pub spectral: SpectralDec, pub use_spectral: bool,
}

impl LambCayleyCore {
    pub fn new(dec: PeriodicDecComplex) -> Self { Self::build_with_mode(dec, true, false) }
    pub fn new_spectral_fast(grid: GridShape) -> Self { Self::build_with_mode(PeriodicDecComplex::build_lightweight(grid), true, false) }

    pub fn from_metric(dec: PeriodicDecComplex, star1: Vec<f64>, star2: Vec<f64>) -> Self {
        let (g, nv) = (dec.grid, dec.grid.num_vertices());
        let s2 = match is_translation_invariant_diag(g, &star2) { Some(w2) => HodgeDiag::Uniform(w2, nv), None => HodgeDiag::Variable(star2) };
        if let Some(w) = is_translation_invariant_diag(g, &star1) {
            Self { dec, star1: HodgeDiag::Uniform(w, nv), star2: s2, amg: None, spectral: SpectralDec::new(g, w), use_spectral: true }
        } else {
            let amg = SemiCoarseningAmg::build_variable(g, &star1, 8);
            let w_avg = [star1[0], star1[nv], star1[2 * nv]];
            Self { dec, star1: HodgeDiag::Variable(star1), star2: s2, amg: Some(amg), spectral: SpectralDec::new(g, w_avg), use_spectral: false }
        }
    }

    pub fn build_with_mode(dec: PeriodicDecComplex, use_spectral: bool, build_amg: bool) -> Self {
        let (g, nv) = (dec.grid, dec.grid.num_vertices());
        let (hx, hy, hz) = (g.hx(), g.hy(), g.hz());
        let (w, s2) = ([hy * hz / hx, hx * hz / hy, hx * hy / hz], [hx / (hy * hz), hy / (hx * hz), hz / (hx * hy)]);
        let amg = if build_amg || !use_spectral { Some(SemiCoarseningAmg::build_structured(g, w, 12)) } else { None };
        Self { dec, star1: HodgeDiag::Uniform(w, nv), star2: HodgeDiag::Uniform(s2, nv), amg, spectral: SpectralDec::new(g, w), use_spectral }
    }

    pub fn heap_bytes(&self) -> usize { self.star1.heap_bytes() + self.star2.heap_bytes() + self.spectral.heap_bytes() }

    /// Fused invariants + `(peak_enstrophy_vertex, f_coh, mom_sum)` leaving `ws.s2 = omega = d1(u)`.
    #[inline]
    pub fn invariants_and_diag_ws(&self, u: &[f64], ws: &mut LambWorkspace) -> (Invariants3D, (usize, usize, usize), f64, f64) {
        compute_invariants_and_diag(self.dec.grid, &self.star1, &self.star2, u, ws)
    }

    pub fn invariants_ws(&self, u: &[f64], ws: &mut LambWorkspace) -> Invariants3D { self.invariants_and_diag_ws(u, ws).0 }
    pub fn invariants(&self, u: &[f64]) -> Invariants3D { self.invariants_ws(u, &mut LambWorkspace::new_for_grid(self.dec.grid)) }
    pub fn divergence(&self, u: &[f64]) -> Vec<f64> { let mut out = vec![0.0; self.dec.grid.num_vertices()]; apply_b1_m1_hodge(self.dec.grid, u, &self.star1, &mut out); out }

    #[allow(clippy::too_many_arguments)]
    fn project_amg_or_spec(&self, u: &[f64], f_bar: [f64; 3], out: &mut [f64], rhs: &mut [f64], scratch: &mut [f64], sws: &mut SpectralWorkspace, fischer: &mut FischerSubspace, amg_ws: &mut Option<AmgWorkspace>, tol: f64) {
        if self.use_spectral || self.amg.is_none() { self.spectral.project_div_free_fused_into_ws(u, &self.star1, f_bar, out, rhs, scratch, sws); return; }
        apply_b1_m1_hodge(self.dec.grid, u, &self.star1, rhs);
        let rhs_max = max_abs_finite(rhs);
        if !rhs_max.is_finite() { out.fill(f64::NAN); return; }
        if rhs_max < 1e-15 { rhs.fill(0.0); out.copy_from_slice(u); return; }
        let amg = self.amg.as_ref().unwrap();
        let aws = amg_ws.get_or_insert_with(|| amg.make_workspace());
        let mut x0 = vec![0.0; rhs.len()];
        fischer.project_initial(rhs, &mut x0);
        let (phi, _, _) = amg.solve_pcg_ws(rhs, Some(&x0), tol, 120, aws);
        fischer.update(&phi, |v| amg.matvec_f64(v));
        rhs.copy_from_slice(&phi);
        apply_sub_d0_fused(self.dec.grid, u, rhs, [0.0; 3], out);
    }

    pub fn project_div_free_into(&self, u: &[f64], out: &mut [f64], ws: &mut LambWorkspace, tol: f64) {
        self.project_amg_or_spec(u, [0.0; 3], out, &mut ws.rhs, &mut ws.s1, &mut ws.sws, &mut ws.fischer, &mut ws.amg_ws, tol);
    }
    pub fn project_div_free_from_s0(&self, out: &mut [f64], ws: &mut LambWorkspace, tol: f64) {
        self.project_amg_or_spec(&ws.s0, [0.0; 3], out, &mut ws.rhs, &mut ws.s1, &mut ws.sws, &mut ws.fischer, &mut ws.amg_ws, tol);
    }
    pub fn project_div_free(&self, u: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; u.len()]; self.project_div_free_into(u, &mut out, &mut LambWorkspace::new_for_grid(self.dec.grid), 1e-14); out
    }

    /// Zero-alloc 4-color implicit midpoint Cayley step writing result into `ws.s0`.
    pub fn step_inviscid_cayley_into_s0(&self, u: &[f64], dt: f64, gate: f64, max_picard: usize, ws: &mut LambWorkspace) {
        ws.aa.reset();
        let (g, nv, stride, g_eff) = (self.dec.grid, self.dec.grid.num_vertices(), self.dec.grid.ny * self.dec.grid.nz, gate.max(0.0).tanh());
        let u_norm = max_abs_finite(u);
        if !u_norm.is_finite() { ws.s0.fill(f64::NAN); return; }
        if !ws.aspc.predict(&mut ws.s0) || ws.s0.iter().zip(u).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max) > 0.5 * u_norm.max(1e-6) { ws.s0.copy_from_slice(u); }
        let mut tol = 1e-14;
        for _ in 0..max_picard {
            if nv >= 16384 {
                ws.s1.par_chunks_mut(stride).with_min_len(4).enumerate().for_each(|(c, ms)| { let off = c * stride; for t in 0..stride { ms[t] = 0.5 * (u[off + t] + ws.s0[off + t]); } });
            } else { for ((m, &ui), &un) in ws.s1.iter_mut().zip(u).zip(&ws.s0) { *m = 0.5 * (ui + un); } }
            apply_k_curl_sym4(g, &ws.s1, &mut ws.s2, &mut ws.s3);
            let f_bar = fused_beltrami_lamb_passes(g, &ws.s1, &self.star1, g_eff, &mut ws.s3, &mut ws.s2);
            if !self.use_spectral && self.amg.is_some() { for (a, &fb) in f_bar.iter().enumerate() { for v in &mut ws.s2[a * nv..(a + 1) * nv] { *v -= fb; } } }
            self.project_amg_or_spec(&ws.s2, f_bar, &mut ws.s3, &mut ws.rhs, &mut ws.s1, &mut ws.sws, &mut ws.fischer, &mut ws.amg_ws, tol);
            let (max_diff, nan_acc) = if nv >= 16384 {
                let s0_ref: &[f64] = &ws.s0;
                ws.s3.par_chunks_mut(stride).with_min_len(4).enumerate().map(|(c, cs)| {
                    let (off, mut dm, mut na) = (c * stride, 0.0_f64, 0.0_f64);
                    for t in 0..stride { let cv = u[off + t] + dt * cs[t]; cs[t] = cv; dm = dm.max((cv - s0_ref[off + t]).abs()); na += cv; }
                    (dm, na)
                }).reduce(|| (0.0, 0.0), |(a, b), (c, d)| (a.max(c), b + d))
            } else {
                let (mut dm, mut na) = (0.0_f64, 0.0_f64);
                for ((c, &ui), &un) in ws.s3.iter_mut().zip(u).zip(&ws.s0) { let cv = ui + dt * *c; *c = cv; dm = dm.max((cv - un).abs()); na += cv; }
                (dm, na)
            };
            if !max_diff.is_finite() || !nan_acc.is_finite() { ws.s0.fill(f64::NAN); return; }
            if max_diff <= 1e-13 * u_norm.max(1.0) { std::mem::swap(&mut ws.s0, &mut ws.s3); break; }
            tol = eisenstat_walker_tol(max_diff, u_norm);
            ws.aa.step(g, &ws.s0, &ws.s3, &mut ws.s2, &mut ws.s1);
            std::mem::swap(&mut ws.s0, &mut ws.s1);
        }
        ws.aspc.push(&ws.s0);
    }

    pub fn step_inviscid_cayley_into(&self, u: &[f64], dt: f64, gate: f64, max_picard: usize, ws: &mut LambWorkspace, out: &mut [f64]) { self.step_inviscid_cayley_into_s0(u, dt, gate, max_picard, ws); out.copy_from_slice(&ws.s0); }
    pub fn step_inviscid_cayley(&self, u: &[f64], dt: f64, gate: f64, max_picard: usize) -> Vec<f64> { let mut ws = LambWorkspace::new_for_grid(self.dec.grid); self.step_inviscid_cayley_into_s0(u, dt, gate, max_picard, &mut ws); ws.s0 }
    pub fn apply_viscous_diffusion_into_s0(&self, u: &[f64], dt: f64, nu: f64, ws: &mut LambWorkspace) {
        if nu <= 0.0 { ws.s0.copy_from_slice(u); } else if self.use_spectral { self.spectral.apply_viscous_cn_into_ws(u, dt, nu, &mut ws.s0, &mut ws.s1, &mut ws.s2, &mut ws.s3, &mut ws.sws); } else { ws.s0.copy_from_slice(&viscous_cg_fallback(self.dec.grid, &self.star1, &self.star2, u, dt, nu)); }
    }
    pub fn apply_viscous_diffusion_from_s0(&self, out: &mut [f64], dt: f64, nu: f64, ws: &mut LambWorkspace) {
        if nu <= 0.0 { out.copy_from_slice(&ws.s0); } else if self.use_spectral { self.spectral.apply_viscous_cn_into_ws(&ws.s0, dt, nu, out, &mut ws.s1, &mut ws.s2, &mut ws.s3, &mut ws.sws); } else { out.copy_from_slice(&viscous_cg_fallback(self.dec.grid, &self.star1, &self.star2, &ws.s0, dt, nu)); }
    }
    pub fn apply_viscous_diffusion(&self, u: &[f64], dt: f64, nu: f64) -> Vec<f64> { let mut ws = LambWorkspace::new_for_grid(self.dec.grid); self.apply_viscous_diffusion_into_s0(u, dt, nu, &mut ws); ws.s0 }
}
