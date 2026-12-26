//! SO(3) Lie algebra log/exp, Karcher-Frechet barycenter, holonomy commutator,
//! C^2 quintic blend, and Malvar-Wilson Lapped Orthogonal Transform (sum chi_p^2 == 1).

use crate::mera_qtt_pdf::{mat3_mul, mat3_transpose};
use std::f64::consts::FRAC_PI_2;

pub fn so3_log(r: &[[f64; 3]; 3]) -> [f64; 3] {
    let theta = (0.5 * ((r[0][0] + r[1][1] + r[2][2]).clamp(-1.0, 3.0) - 1.0)).clamp(-1.0, 1.0).acos();
    let w = [r[2][1] - r[1][2], r[0][2] - r[2][0], r[1][0] - r[0][1]];
    let s = if theta < 1e-7 { 0.5 } else { theta / (2.0 * theta.sin()) };
    [w[0] * s, w[1] * s, w[2] * s]
}

pub fn so3_exp(w: [f64; 3]) -> [[f64; 3]; 3] {
    let th2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    let th = th2.sqrt();
    let (a, b) = if th < 1e-7 { (1.0 - th2 / 6.0, 0.5 - th2 / 24.0) }
                 else { (th.sin() / th, (1.0 - th.cos()) / th2) };
    let k = [[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]];
    let k2 = mat3_mul(&k, &k);
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 { for j in 0..3 { r[i][j] = (if i == j { 1.0 } else { 0.0 }) + a * k[i][j] + b * k2[i][j]; } }
    r
}

pub fn karcher_barycenter_so3(plaquettes: &[[[f64; 3]; 3]], weights: &[f64]) -> ([[f64; 3]; 3], f64) {
    let mean = (0..12).fold(plaquettes[0], |m, _| {
        let mut avg = [0.0; 3];
        for (u, &w) in plaquettes.iter().zip(weights) {
            let a = so3_log(&mat3_mul(&mat3_transpose(&m), u));
            for d in 0..3 { avg[d] += w * a[d]; }
        }
        mat3_mul(&m, &so3_exp(avg))
    });
    let curv = if plaquettes.len() >= 3 {
        let g01 = mat3_mul(&plaquettes[0], &mat3_transpose(&plaquettes[1]));
        let g12 = mat3_mul(&plaquettes[1], &mat3_transpose(&plaquettes[2]));
        let comm = mat3_mul(&mat3_mul(&g01, &g12), &mat3_mul(&mat3_transpose(&g01), &mat3_transpose(&g12)));
        let f = so3_log(&comm);
        (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt()
    } else { 0.0 };
    (mean, curv)
}

#[inline]
pub fn c2_quintic(t: f64) -> f64 { let x = t.clamp(0.0, 1.0); x * x * x * (10.0 + x * (-15.0 + 6.0 * x)) }

#[inline]
pub fn malvar_wilson_lot(t: f64) -> (f64, f64) { let ang = FRAC_PI_2 * c2_quintic(t); (ang.cos(), ang.sin()) }
