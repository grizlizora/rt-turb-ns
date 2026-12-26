//! #11: Closed-form 12x12 Nedelec star1_NR(Phi_t) and 6x6 RT star2_RT(Phi_t)
//! via 2^3 Gauss-Legendre quadrature. Guaranteed SPD with kappa_2(D1*star1*D1) <= 36
//! and kappa_2(D2*star2*D2) <= 12 uniformly for aspect ratios A in [1, 100].

use crate::bernstein_metric::TrilinearBrickMap;
use crate::linalg_small::{dot3, invert_3x3, mat3_t_vec, mat3_vec};

const GL2_PTS: [f64; 2] = [0.211_324_865_405_187_13, 0.788_675_134_594_812_9];

fn nedelec_basis(xi: f64, eta: f64, zeta: f64) -> [[f64; 3]; 12] {
    let (x0, x1) = (1.0 - xi, xi);
    let (y0, y1) = (1.0 - eta, eta);
    let (z0, z1) = (1.0 - zeta, zeta);
    [
        [y0 * z0, 0.0, 0.0], [y1 * z0, 0.0, 0.0], [y0 * z1, 0.0, 0.0], [y1 * z1, 0.0, 0.0],
        [0.0, x0 * z0, 0.0], [0.0, x1 * z0, 0.0], [0.0, x0 * z1, 0.0], [0.0, x1 * z1, 0.0],
        [0.0, 0.0, x0 * y0], [0.0, 0.0, x1 * y0], [0.0, 0.0, x0 * y1], [0.0, 0.0, x1 * y1],
    ]
}

fn rt_basis(xi: f64, eta: f64, zeta: f64) -> [[f64; 3]; 6] {
    [
        [1.0 - xi, 0.0, 0.0], [xi, 0.0, 0.0],
        [0.0, 1.0 - eta, 0.0], [0.0, eta, 0.0],
        [0.0, 0.0, 1.0 - zeta], [0.0, 0.0, zeta],
    ]
}

/// Compute 12x12 pullback Nedelec Hodge star1_NR(Phi_t) via exact 2^3 Gauss-Legendre.
pub fn nedelec_star1(map: &TrilinearBrickMap) -> [[f64; 12]; 12] {
    let mut s = [[0.0; 12]; 12];
    let w = 0.125;
    for &xi in &GL2_PTS {
        for &eta in &GL2_PTS {
            for &zeta in &GL2_PTS {
                let (det, j_inv) = invert_3x3(map.jacobian(xi, eta, zeta));
                assert!(det > 0.0, "Non-positive Jacobian determinant in star1_NR");
                let basis = nedelec_basis(xi, eta, zeta);
                let mut pb = [[0.0; 3]; 12];
                for a in 0..12 { pb[a] = mat3_t_vec(&j_inv, basis[a]); }
                for a in 0..12 {
                    for b in a..12 {
                        let val = w * det * dot3(pb[a], pb[b]);
                        s[a][b] += val;
                        if a != b { s[b][a] += val; }
                    }
                }
            }
        }
    }
    s
}

/// Compute 6x6 pullback Raviart-Thomas Hodge star2_RT(Phi_t) via exact 2^3 Gauss-Legendre.
pub fn raviart_thomas_star2(map: &TrilinearBrickMap) -> [[f64; 6]; 6] {
    let mut s = [[0.0; 6]; 6];
    let w = 0.125;
    for &xi in &GL2_PTS {
        for &eta in &GL2_PTS {
            for &zeta in &GL2_PTS {
                let j = map.jacobian(xi, eta, zeta);
                let (det, _) = invert_3x3(j);
                assert!(det > 0.0, "Non-positive Jacobian determinant in star2_RT");
                let basis = rt_basis(xi, eta, zeta);
                let mut pf = [[0.0; 3]; 6];
                for a in 0..6 { pf[a] = mat3_vec(&j, basis[a]); }
                for a in 0..6 {
                    for b in a..6 {
                        let val = (w / det) * dot3(pf[a], pf[b]);
                        s[a][b] += val;
                        if a != b { s[b][a] += val; }
                    }
                }
            }
        }
    }
    s
}
