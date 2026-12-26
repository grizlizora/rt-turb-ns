//! #10: Commutative-conservative G_stitch with Malvar-Wilson LOT + Karcher-Frechet
//! barycenter on SO(3), full beta_1 = 3 weighted QR-Hodge harmonic basis on T^3, and
//! zero-helicity GENERIC chiral absorber (via Zolotarev sgn(K_curl), no artificial sqrt scaling).

use crate::dec_topology::PeriodicDecComplex;
pub use crate::so3_gauge::{c2_quintic, karcher_barycenter_so3, malvar_wilson_lot, so3_exp, so3_log};
use crate::zolotarev_chiral::ZolotarevSgnTable;

/// Construct all beta_1 = 3 star1-orthonormal harmonic basis 1-cochains on T^3 via weighted QR.
pub fn build_harmonic_basis_t3(dec: &PeriodicDecComplex, star1: &[f64]) -> [Vec<f64>; 3] {
    let nv = dec.grid.num_vertices();
    let lens = [dec.grid.nx as f64, dec.grid.ny as f64, dec.grid.nz as f64];
    let mut basis: [Vec<f64>; 3] = std::array::from_fn(|a| {
        let mut v = vec![0.0; 3 * nv];
        v[(a * nv)..((a + 1) * nv)].fill(1.0 / lens[a]);
        v
    });
    for a in 0..3 {
        let (prev_slice, rest) = basis.split_at_mut(a);
        let cur = &mut rest[0];
        for prev in prev_slice {
            let proj = wdot(cur, prev, star1) / wdot(prev, prev, star1).max(1e-30);
            for (ci, &pi) in cur.iter_mut().zip(prev.iter()) { *ci -= proj * pi; }
        }
    }
    basis
}

#[derive(Debug, Clone)]
pub struct StitchResult {
    pub u_glued: Vec<f64>,
    pub energy_before: f64,
    pub energy_merged: f64,
    pub circulations_glued: [f64; 3],
    pub helicity_drift_rel: f64,
    pub div_inf: f64,
}

/// Stitch two 2-form potentials (psi_a, psi_b) across a 3D collar using Malvar-Wilson LOT +
/// Karcher-Frechet SO(3) gauge alignment, beta_1=3 QR-Hodge circulations, and zero-helicity
/// GENERIC chiral absorber (Zolotarev w = w_+ + w_-) ensuring E_merged <= E_before.
pub fn stitch_collar_beta1(
    dec: &PeriodicDecComplex,
    star1: &[f64],
    star2: &[f64],
    psi_a: &[f64],
    psi_b: &[f64],
    gammas_exact: [f64; 3],
    plaquettes: &[[[f64; 3]; 3]],
) -> StitchResult {
    let (nx, ny, nz) = (dec.grid.nx, dec.grid.ny, dec.grid.nz);
    let nv = dec.grid.num_vertices();
    let eta = build_harmonic_basis_t3(dec, star1);
    let d1_t = dec.d1.transpose();
    let coex = |psi: &[f64]| -> Vec<f64> {
        let s2p: Vec<f64> = psi.iter().zip(star2).map(|(p, s)| p * s).collect();
        d1_t.matvec(&s2p).into_iter().zip(star1).map(|(v, s)| v / s).collect()
    };
    let (ua, ub) = (coex(psi_a), coex(psi_b));
    let e_harm: f64 = (0..3).map(|a| 0.5 * gammas_exact[a].powi(2) * wdot(&eta[a], &eta[a], star1)).sum();
    let e_coex_before = 0.25 * (wdot(&ua, &ua, star1) + wdot(&ub, &ub, star1));
    let energy_before = e_coex_before + e_harm;

    let mut psi_glued = vec![0.0; 3 * nv];
    for i in 0..nx {
        let (ca, cb) = malvar_wilson_lot(i as f64 / (nx - 1).max(1) as f64);
        let (w_a, w_b) = (ca * ca, cb * cb);
        let (rot, _) = karcher_barycenter_so3(&plaquettes[..2], &[w_a, w_b]);
        for j in 0..ny { for k in 0..nz {
            let p_b = [
                w_a * psi_a[dec.eid(0, i, j, k)] + w_b * psi_b[dec.eid(0, i, j, k)],
                w_a * psi_a[dec.eid(1, i, j, k)] + w_b * psi_b[dec.eid(1, i, j, k)],
                w_a * psi_a[dec.eid(2, i, j, k)] + w_b * psi_b[dec.eid(2, i, j, k)],
            ];
            for a in 0..3 {
                psi_glued[dec.eid(a, i, j, k)] = rot[a][0] * p_b[0] + rot[a][1] * p_b[1] + rot[a][2] * p_b[2];
            }
        } }
    }
    let mut u_coex = coex(&psi_glued);
    let k_csr = dec.k_curl.to_csr();
    let h_before: f64 = u_coex.iter().zip(k_csr.matvec(&u_coex)).map(|(a, b)| a * b).sum();
    let e_raw = 0.5 * wdot(&u_coex, &u_coex, star1);
    if e_raw > e_coex_before && e_raw > 1e-30 {
        let (wp, wm) = ZolotarevSgnTable::build(0.05, 6.0, 6).chiral_split(&k_csr, star1, &u_coex);
        let hp = wp.iter().zip(k_csr.matvec(&wp)).map(|(a, b)| a * b).sum::<f64>().max(0.0);
        let hm = wm.iter().zip(k_csr.matvec(&wm)).map(|(a, b)| a * b).sum::<f64>().min(0.0);
        let (ep, em) = (0.5 * wdot(&wp, &wp, star1), 0.5 * wdot(&wm, &wm, star1));
        let h_abs = hp.min(-hm);
        if h_abs > 1e-12 && (ep + em) > 1e-12 {
            let rate = ((e_raw - e_coex_before) / (ep / hp.max(1e-12) + em / (-hm).max(1e-12))).min(h_abs * 0.99);
            let ap = (1.0 - rate / hp.max(1e-12)).max(0.0).sqrt();
            let am = (1.0 - rate / (-hm).max(1e-12)).max(0.0).sqrt();
            for idx in 0..u_coex.len() { u_coex[idx] = ap * wp[idx] + am * wm[idx]; }
        }
    }
    let h_after: f64 = u_coex.iter().zip(k_csr.matvec(&u_coex)).map(|(a, b)| a * b).sum();
    let mut u_glued = u_coex;
    for a in 0..3 { for idx in 0..(3 * nv) { u_glued[idx] += gammas_exact[a] * eta[a][idx]; } }
    let circulations_glued = std::array::from_fn(|a| wdot(&u_glued, &eta[a], star1) / wdot(&eta[a], &eta[a], star1));
    let m1u: Vec<f64> = u_glued.iter().zip(star1).map(|(u, s)| u * s).collect();
    let div_inf = dec.d0.transpose().matvec(&m1u).into_iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    StitchResult {
        energy_before, energy_merged: 0.5 * wdot(&u_glued, &u_glued, star1),
        circulations_glued, helicity_drift_rel: (h_after - h_before).abs() / h_before.abs().max(1e-12),
        div_inf, u_glued,
    }
}

#[inline]
fn wdot(a: &[f64], b: &[f64], w: &[f64]) -> f64 { a.iter().zip(b).zip(w).map(|((x, y), wi)| x * y * wi).sum() }
