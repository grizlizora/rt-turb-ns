//! Anisotropic Riemannian metric M* = exp(L) and 27-coefficient
//! Bernstein-Bezier Jacobian determinant barrier guaranteeing det(D Phi_t) > 0 pointwise.

use crate::linalg_small::invert_3x3;

/// Trilinear brick diffeomorphism Phi_t: [0,1]^3 -> R^3 from 8 corner vertices p_{a,b,c}.
#[derive(Debug, Clone)]
pub struct TrilinearBrickMap {
    pub corners: [[f64; 3]; 8],
}

impl TrilinearBrickMap {
    pub fn axis_aligned(hx: f64, hy: f64, hz: f64) -> Self {
        let mut corners = [[0.0; 3]; 8];
        for (idx, corner) in corners.iter_mut().enumerate() {
            let (a, b, c) = ((idx >> 2) & 1, (idx >> 1) & 1, idx & 1);
            *corner = [a as f64 * hx, b as f64 * hy, c as f64 * hz];
        }
        Self { corners }
    }

    pub fn rotated_anisotropic(hx: f64, hy: f64, hz: f64, theta: f64) -> Self {
        let mut map = Self::axis_aligned(hx, hy, hz);
        let (ct, st) = (theta.cos(), theta.sin());
        for p in &mut map.corners {
            let (x, z) = (p[0], p[2]);
            p[0] = ct * x + st * z;
            p[2] = -st * x + ct * z;
        }
        map
    }

    pub fn perturbed(&self, delta: &[[f64; 3]; 8], alpha: f64) -> Self {
        let mut corners = self.corners;
        for (c, d) in corners.iter_mut().zip(delta) {
            for axis in 0..3 { c[axis] += alpha * d[axis]; }
        }
        Self { corners }
    }

    /// Exact analytical 3x3 Jacobian D Phi_t(xi, eta, zeta).
    pub fn jacobian(&self, xi: f64, eta: f64, zeta: f64) -> [[f64; 3]; 3] {
        let mut jac = [[0.0; 3]; 3];
        let (bx, by, bz) = ([1.0 - xi, xi], [1.0 - eta, eta], [1.0 - zeta, zeta]);
        let db = [-1.0, 1.0];
        for (idx, p) in self.corners.iter().enumerate() {
            let (a, b, c) = ((idx >> 2) & 1, (idx >> 1) & 1, idx & 1);
            let (dx, dy, dz) = (db[a] * by[b] * bz[c], bx[a] * db[b] * bz[c], bx[a] * by[b] * db[c]);
            for row in 0..3 {
                jac[row][0] += p[row] * dx;
                jac[row][1] += p[row] * dy;
                jac[row][2] += p[row] * dz;
            }
        }
        jac
    }

    /// Exact 27-coefficient degree-(2,2,2) Bernstein-Bezier expansion of det(D Phi_t).
    pub fn bernstein_27_det(&self) -> [f64; 27] {
        let pts = [0.0, 0.5, 1.0];
        let mut g = [[[0.0; 3]; 3]; 3];
        for (i, &xi) in pts.iter().enumerate() {
            for (j, &eta) in pts.iter().enumerate() {
                for (k, &zeta) in pts.iter().enumerate() {
                    g[i][j][k] = invert_3x3(self.jacobian(xi, eta, zeta)).0;
                }
            }
        }
        let (g0, rest) = g.split_at_mut(1);
        let (g1, g2) = rest.split_at_mut(1);
        for (r1, (r0, r2)) in g1[0].iter_mut().zip(g0[0].iter().zip(g2[0].iter())) {
            for (v1, (v0, v2)) in r1.iter_mut().zip(r0.iter().zip(r2.iter())) {
                *v1 = 2.0 * *v1 - 0.5 * (*v0 + *v2);
            }
        }
        for plane in &mut g {
            let (p0, prest) = plane.split_at_mut(1);
            let (p1, p2) = prest.split_at_mut(1);
            for (v1, (v0, v2)) in p1[0].iter_mut().zip(p0[0].iter().zip(p2[0].iter())) {
                *v1 = 2.0 * *v1 - 0.5 * (*v0 + *v2);
            }
        }
        let mut coeffs = [0.0; 27];
        for (i, plane) in g.iter_mut().enumerate() {
            for (j, row) in plane.iter_mut().enumerate() {
                row[1] = 2.0 * row[1] - 0.5 * (row[0] + row[2]);
                for (k, &val) in row.iter().enumerate() { coeffs[i * 9 + j * 3 + k] = val; }
            }
        }
        coeffs
    }

    pub fn min_bernstein_coeff(&self) -> f64 {
        self.bernstein_27_det().into_iter().fold(f64::INFINITY, f64::min)
    }

    pub fn bernstein_log_barrier(&self) -> f64 {
        let mut acc = 0.0;
        for c in self.bernstein_27_det() {
            if c <= 0.0 { return f64::INFINITY; }
            acc -= c.ln();
        }
        acc
    }

    /// Backtracking line search enforcing strict pointwise det(D Phi_t) > min_ratio * det_ref.
    pub fn safe_update(&self, target_delta: &[[f64; 3]; 8], min_ratio: f64) -> (Self, f64) {
        let floor = (self.min_bernstein_coeff() * min_ratio).max(1e-12);
        let mut alpha = 1.0;
        for _ in 0..32 {
            let cand = self.perturbed(target_delta, alpha);
            if cand.min_bernstein_coeff() > floor { return (cand, alpha); }
            alpha *= 0.5;
        }
        (self.clone(), 0.0)
    }
}

/// Optimal anisotropic Riemannian metric M* = (det H_phys)^{-1/(2p+3)} * H_phys ().
pub fn optimal_riemannian_metric(h_phys: [[f64; 3]; 3], p_order: f64) -> [[f64; 3]; 3] {
    let scale = invert_3x3(h_phys).0.max(1e-18).powf(-1.0 / (2.0 * p_order + 3.0));
    let mut m = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 { m[r][c] = scale * h_phys[r][c]; }
    }
    m
}
