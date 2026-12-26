//! Geometric AMG level descriptor, closed-form Galerkin semi-coarsening weights,
//! and coarsest-grid gauge-pinned dense Cholesky factorization.

use crate::geom_amg_ops::{wm, wp};

/// Single matrix-free geometric semi-coarsening level (`dims[a] >= 1`).
pub struct GeomLevel {
    pub dims: [usize; 3],
    pub w64: [f64; 3],
    pub w32: [f32; 3],
    /// `coarsen[a]`: `0` = keep, `2` = 2:1 linear semi-coarsen, `3` = collapse odd dim -> 1.
    pub coarsen: [u8; 3],
    pub coarse_chol: Option<Vec<f64>>,
}

impl GeomLevel {
    #[inline]
    pub fn nv(&self) -> usize {
        self.dims[0] * self.dims[1] * self.dims[2]
    }
}

pub fn factor_dense_lap_cholesky(dims: [usize; 3], w: [f64; 3]) -> Option<Vec<f64>> {
    let [nx, ny, nz] = dims;
    let nv = nx * ny * nz;
    if nv <= 1 { return None; }
    let m = nv - 1;
    let mut a = vec![0.0_f64; m * m];
    let vid = |i: usize, j: usize, k: usize| (i * ny + j) * nz + k;
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let r = vid(i, j, k);
                if r >= m { continue; }
                let mut diag = 0.0;
                let nbrs = [
                    (nx > 1, vid(wp(i, nx), j, k), w[0]), (nx > 1, vid(wm(i, nx), j, k), w[0]),
                    (ny > 1, vid(i, wp(j, ny), k), w[1]), (ny > 1, vid(i, wm(j, ny), k), w[1]),
                    (nz > 1, vid(i, j, wp(k, nz)), w[2]), (nz > 1, vid(i, j, wm(k, nz)), w[2]),
                ];
                for (act, c, wt) in nbrs {
                    if !act || wt == 0.0 { continue; }
                    diag += wt;
                    if c < m { a[r * m + c] -= wt; }
                }
                a[r * m + r] += diag;
            }
        }
    }
    let mut l = vec![0.0_f64; m * m];
    for i in 0..m {
        for j in 0..=i {
            let mut sum = a[i * m + j];
            for k in 0..j { sum -= l[i * m + k] * l[j * m + k]; }
            if i == j {
                if !sum.is_finite() || sum <= 1e-18 { return None; }
                l[i * m + j] = sum.sqrt();
            } else {
                l[i * m + j] = sum / l[j * m + j];
            }
        }
    }
    Some(l)
}

/// Compute closed-form Galerkin semi-coarsening rule and next-level `(dims, weights)`.
pub fn coarsen_geom_level(dims: [usize; 3], w64: [f64; 3]) -> ([u8; 3], [usize; 3], [f64; 3]) {
    let w_max = (0..3).filter(|&a| dims[a] >= 2).map(|a| w64[a]).fold(0.0_f64, f64::max);
    let mut coarsen = [0u8; 3];
    let mut n_half = 0u32;
    for a in 0..3 {
        if dims[a] >= 2 && dims[a].is_multiple_of(2) && w64[a] >= 0.5 * w_max {
            coarsen[a] = 2;
            n_half += 1;
        }
    }
    let (mut next_dims, mut next_w) = (dims, w64);
    if n_half > 0 {
        for a in 0..3 {
            if coarsen[a] == 2 { next_dims[a] = dims[a] / 2; }
            if next_dims[a] <= 1 {
                next_w[a] = 0.0;
            } else if coarsen[a] == 2 {
                next_w[a] = w64[a] * (1u32 << (n_half - 1)) as f64 * 0.5;
            } else {
                next_w[a] = w64[a] * (1u32 << n_half) as f64;
            }
        }
    } else {
        let best = (0..3).filter(|&a| dims[a] >= 2).max_by(|&a, &b| w64[a].total_cmp(&w64[b])).unwrap_or(0);
        let factor = dims[best] as f64;
        coarsen[best] = 3;
        next_dims[best] = 1;
        next_w[best] = 0.0;
        for a in 0..3 { if a != best && next_dims[a] > 1 { next_w[a] = w64[a] * factor; } }
    }
    (coarsen, next_dims, next_w)
}
