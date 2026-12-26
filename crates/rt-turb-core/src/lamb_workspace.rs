//! Compact 4-color `LambWorkspace`, `Invariants3D`, metric uniformity check, & CG viscous fallback.

use crate::matrix_free_dec::{apply_b1_m1_hodge, apply_b2, apply_d1, det_dot};
use crate::matrix_free_stencils::apply_k_curl_sym4;
use crate::semi_coarsening_amg::AmgWorkspace;
use crate::solver_accel::{AndersonAccel, FischerSubspace, KolafaAspcPredictor};
use crate::spectral_dec::SpectralWorkspace;
use crate::{GridShape, HodgeDiag};
use rayon::prelude::*;

#[derive(Debug, Clone, Copy)]
pub struct Invariants3D {
    pub energy: f64,
    pub helicity: f64,
    pub enstrophy: f64,
    pub div_inf: f64,
}

/// Compact 4-color liveness-aliased workspace (`34.67 B/DOF` scratch + `48 B/DOF` ASPC/AA(3)).
pub struct LambWorkspace {
    pub s0: Vec<f64>,
    pub s1: Vec<f64>,
    pub s2: Vec<f64>,
    pub s3: Vec<f64>,
    pub rhs: Vec<f64>,
    pub sws: SpectralWorkspace,
    pub aa: AndersonAccel,
    pub aspc: KolafaAspcPredictor,
    pub fischer: FischerSubspace,
    pub amg_ws: Option<AmgWorkspace>,
}

impl LambWorkspace {
    pub fn new_for_grid(g: GridShape) -> Self {
        let (nv, ne) = (g.num_vertices(), g.num_edges());
        Self {
            s0: vec![0.0; ne], s1: vec![0.0; ne], s2: vec![0.0; ne], s3: vec![0.0; ne], rhs: vec![0.0; nv],
            sws: SpectralWorkspace::new(g), aa: AndersonAccel::new_prealloc(ne),
            aspc: KolafaAspcPredictor::new(ne), fischer: FischerSubspace::new(6), amg_ws: None,
        }
    }

    pub fn heap_bytes(&self) -> usize {
        (self.s0.capacity() + self.s1.capacity() + self.s2.capacity() + self.s3.capacity() + self.rhs.capacity()) * 8
            + self.sws.heap_bytes() + self.aa.heap_bytes() + self.aspc.heap_bytes() + self.fischer.heap_bytes()
    }
}

pub(crate) fn is_translation_invariant_diag(g: GridShape, d: &[f64]) -> Option<[f64; 3]> {
    let nv = g.num_vertices();
    let mut w = [0.0; 3];
    for (a, wa) in w.iter_mut().enumerate() {
        let base = d[a * nv];
        if d[a * nv..(a + 1) * nv].iter().any(|&v| (v - base).abs() > 1e-12 * base.abs().max(1.0)) { return None; }
        *wa = base;
    }
    Some(w)
}

#[inline]
pub(crate) fn weighted_dot_hodge(g: GridShape, a: &[f64], b: &[f64], w: &HodgeDiag) -> f64 {
    let (nv, stride) = (g.num_vertices(), g.ny * g.nz);
    if nv < 16384 { return (0..a.len()).map(|i| a[i] * b[i] * w[i]).sum(); }
    let slabs: Vec<f64> = (0..g.nx).into_par_iter().with_min_len(4).map(|i| {
        let mut s = 0.0;
        for c in 0..3 { let off = c * nv + i * stride; for t in 0..stride { let k = off + t; s += a[k] * b[k] * w[k]; } }
        s
    }).collect();
    slabs.into_iter().sum()
}

pub(crate) fn viscous_cg_fallback(g: GridShape, star1: &HodgeDiag, star2: &HodgeDiag, u: &[f64], dt: f64, nu: f64) -> Vec<f64> {
    let (hmin2_12, half) = (g.hx().min(g.hy()).min(g.hz()).powi(2) / 12.0, 0.5 * dt * nu);
    let cc = |v: &[f64]| -> Vec<f64> {
        let (mut d1v, mut b2v) = (vec![0.0; v.len()], vec![0.0; v.len()]);
        apply_d1(g, v, &mut d1v); for (i, w) in d1v.iter_mut().enumerate() { *w *= star2[i]; }
        apply_b2(g, &d1v, &mut b2v); for (i, c) in b2v.iter_mut().enumerate() { *c /= star1[i]; } b2v
    };
    let sym4 = |v: &[f64]| -> Vec<f64> { let c1 = cc(v); c1.iter().zip(cc(&c1)).map(|(a, b)| a + hmin2_12 * b).collect() };
    let (mut x, mut r): (Vec<f64>, Vec<f64>) = (u.to_vec(), sym4(u).iter().map(|&li| -2.0 * half * li).collect());
    let (mut p, mut rr) = (r.clone(), weighted_dot_hodge(g, &r, &r, star1));
    for _ in 0..32 {
        if rr.sqrt() < 1e-14 { break; }
        let ap: Vec<f64> = p.iter().zip(sym4(&p)).map(|(pi, li)| pi + half * li).collect();
        let pap = weighted_dot_hodge(g, &p, &ap, star1); if pap <= 1e-30 { break; }
        let alpha = rr / pap;
        for ((xi, ri), (pi, api)) in x.iter_mut().zip(&mut r).zip(p.iter().zip(&ap)) { *xi += alpha * pi; *ri -= alpha * api; }
        let rr_new = weighted_dot_hodge(g, &r, &r, star1);
        for (pi, &ri) in p.iter_mut().zip(&r) { *pi = ri + (rr_new / rr.max(1e-30)) * *pi; }
        rr = rr_new;
    }
    x
}

#[inline]
pub(crate) fn compute_invariants_and_diag(
    g: GridShape, star1: &HodgeDiag, star2: &HodgeDiag, u: &[f64], ws: &mut LambWorkspace,
) -> (Invariants3D, (usize, usize, usize), f64, f64) {
    let (nv, stride) = (g.num_vertices(), g.ny * g.nz);
    apply_k_curl_sym4(g, u, &mut ws.s2, &mut ws.s3);
    let helicity = det_dot(g, u, &ws.s2);
    apply_d1(g, u, &mut ws.s2);
    apply_b1_m1_hodge(g, u, star1, &mut ws.rhs);
    let (ia0, ia1, ia2) = (1.0 / (g.hy() * g.hz()), 1.0 / (g.hx() * g.hz()), 1.0 / (g.hx() * g.hy()));
    let (u1w, u2w, omega, rhs) = (star1.uniform_vals(), star2.uniform_vals(), &ws.s2[..], &ws.rhs[..]);
    let slab_diag = |i: usize| {
        let (mut e, mut ens, mut mom, mut dm, mut dn, mut sw2, mut sw4, mut bw2, mut bv) =
            (0.0, 0.0, 0.0, 0.0_f64, 0.0_f64, 0.0, 0.0, -1.0_f64, 0usize);
        for t in 0..stride {
            let v = i * stride + t;
            let (u0, u1, u2) = (u[v], u[nv + v], u[2 * nv + v]);
            let [s10, s11, s12] = u1w.unwrap_or_else(|| [star1[v], star1[nv + v], star1[2 * nv + v]]);
            let [s20, s21, s22] = u2w.unwrap_or_else(|| [star2[v], star2[nv + v], star2[2 * nv + v]]);
            e += s10 * u0 * u0 + s11 * u1 * u1 + s12 * u2 * u2;
            mom += s10 * u0 + s11 * u1 + s12 * u2;
            let (o0, o1, o2) = (omega[v], omega[nv + v], omega[2 * nv + v]);
            ens += s20 * o0 * o0 + s21 * o1 * o1 + s22 * o2 * o2;
            let (q0, q1, q2) = ((o0 * ia0).powi(2), (o1 * ia1).powi(2), (o2 * ia2).powi(2));
            let wt = q0 + q1 + q2;
            sw2 += wt; sw4 += q0 * q0 + q1 * q1 + q2 * q2;
            if wt > bw2 { bw2 = wt; bv = v; }
            let rv = rhs[v]; dm = dm.max(rv.abs()); dn += rv;
        }
        (e, ens, mom, dm, dn, sw2, sw4, bw2, bv)
    };
    let parts: Vec<_> = if nv >= 16384 {
        (0..g.nx).into_par_iter().with_min_len(4).map(slab_diag).collect()
    } else {
        (0..g.nx).map(slab_diag).collect()
    };
    let (mut e, mut ens, mut mom, mut dm, mut dn, mut sw2, mut sw4, mut bw2, mut bv) =
        (0.0, 0.0, 0.0, 0.0_f64, 0.0_f64, 0.0, 0.0, -1.0_f64, 0usize);
    for (pe, pens, pm, pdm, pdn, psw2, psw4, pbw2, pbv) in parts {
        e += pe; ens += pens; mom += pm; dm = dm.max(pdm); dn += pdn; sw2 += psw2; sw4 += psw4;
        if pbw2 > bw2 { bw2 = pbw2; bv = pbv; }
    }
    let div_inf = if dm.is_finite() && dn.is_finite() { dm } else { f64::NAN };
    let f_coh = (1.0 - (sw2 * sw2) / ((3 * nv) as f64 * sw4).max(1e-30)).clamp(0.0, 1.0);
    (Invariants3D { energy: 0.5 * e, helicity, enstrophy: 0.5 * ens, div_inf }, (bv / stride, (bv % stride) / g.nz, bv % g.nz), f_coh, mom)
}
