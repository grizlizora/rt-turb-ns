//! Matrix-free 3D geometric semi-coarsening AMG kernels: 7-point `L0`, fused `b - L0 x`,
//! & symmetric R->B/B->R `f32` RB-GS smoother (re-exporting separable `R`/`P` transfer ops).

pub use crate::geom_amg_transfer::{prolong_add_3d_f32, restrict_3d_f32};

#[inline] pub fn wp(i: usize, n: usize) -> usize { if i + 1 == n { 0 } else { i + 1 } }
#[inline] pub fn wm(i: usize, n: usize) -> usize { if i == 0 { n - 1 } else { i - 1 } }

pub fn apply_lap7_dims_f64(dims: [usize; 3], w: [f64; 3], x: &[f64], out: &mut [f64]) {
    let [nx, ny, nz] = dims;
    let (wx, wy, wz) = (if nx > 1 { w[0] } else { 0.0 }, if ny > 1 { w[1] } else { 0.0 }, if nz > 1 { w[2] } else { 0.0 });
    let diag = 2.0 * (wx + wy + wz);
    for i in 0..nx {
        let (im, ip) = (wm(i, nx), wp(i, nx));
        for j in 0..ny {
            let (jm, jp) = (wm(j, ny), wp(j, ny));
            let (r, rim, rip, rjm, rjp) = ((i * ny + j) * nz, (im * ny + j) * nz, (ip * ny + j) * nz, (i * ny + jm) * nz, (i * ny + jp) * nz);
            for k in 0..nz {
                let (km, kp) = (wm(k, nz), wp(k, nz));
                out[r + k] = diag * x[r + k] - wx * (x[rim + k] + x[rip + k]) - wy * (x[rjm + k] + x[rjp + k]) - wz * (x[r + km] + x[r + kp]);
            }
        }
    }
}

/// Fused 1-pass residual `res = b - L0 * x` in `f32`.
pub fn apply_lap7_res_dims_f32(dims: [usize; 3], w: [f32; 3], b: &[f32], x: &[f32], res: &mut [f32]) {
    let [nx, ny, nz] = dims;
    let (wx, wy, wz) = (if nx > 1 { w[0] } else { 0.0 }, if ny > 1 { w[1] } else { 0.0 }, if nz > 1 { w[2] } else { 0.0 });
    let diag = 2.0 * (wx + wy + wz);
    for i in 0..nx {
        let (im, ip) = (wm(i, nx), wp(i, nx));
        for j in 0..ny {
            let (jm, jp) = (wm(j, ny), wp(j, ny));
            let (r, rim, rip, rjm, rjp) = ((i * ny + j) * nz, (im * ny + j) * nz, (ip * ny + j) * nz, (i * ny + jm) * nz, (i * ny + jp) * nz);
            for k in 0..nz {
                let (km, kp) = (wm(k, nz), wp(k, nz));
                let ax = diag * x[r + k] - wx * (x[rim + k] + x[rip + k]) - wy * (x[rjm + k] + x[rjp + k]) - wz * (x[r + km] + x[r + kp]);
                res[r + k] = b[r + k] - ax;
            }
        }
    }
}

/// Symmetric smoother: R->B (`rev=false`) / B->R (`rev=true`) when active dims are even;
/// forward / backward lexicographic GS when any active dim is odd (preserving SPD symmetry!).
pub fn smooth_dims_f32(dims: [usize; 3], w: [f32; 3], b: &[f32], x: &mut [f32], sweeps: usize, rev: bool) {
    let [nx, ny, nz] = dims;
    let (wx, wy, wz) = (if nx > 1 { w[0] } else { 0.0 }, if ny > 1 { w[1] } else { 0.0 }, if nz > 1 { w[2] } else { 0.0 });
    let inv_d = 1.0_f32 / (2.0 * (wx + wy + wz)).max(1e-12);
    let all_even = (nx == 1 || nx.is_multiple_of(2)) && (ny == 1 || ny.is_multiple_of(2)) && (nz == 1 || nz.is_multiple_of(2));
    if all_even {
        let colors = if rev { [1usize, 0] } else { [0usize, 1] };
        for _ in 0..sweeps {
            for &color in &colors {
                for i in 0..nx {
                    let (im, ip) = (wm(i, nx), wp(i, nx));
                    for j in 0..ny {
                        let (jm, jp) = (wm(j, ny), wp(j, ny));
                        let (r, rim, rip, rjm, rjp) = ((i * ny + j) * nz, (im * ny + j) * nz, (ip * ny + j) * nz, (i * ny + jm) * nz, (i * ny + jp) * nz);
                        let mut k = if nz == 1 { if ((i + j) & 1) == color { 0 } else { 1 } } else { (i + j + color) & 1 };
                        while k < nz {
                            let (km, kp) = (wm(k, nz), wp(k, nz));
                            let nb = wx * (x[rim + k] + x[rip + k]) + wy * (x[rjm + k] + x[rjp + k]) + wz * (x[r + km] + x[r + kp]);
                            x[r + k] = (b[r + k] + nb) * inv_d;
                            k += if nz == 1 { 1 } else { 2 };
                        }
                    }
                }
            }
        }
    } else {
        let nv = nx * ny * nz;
        for _ in 0..sweeps {
            for step in 0..nv {
                let idx = if rev { nv - 1 - step } else { step };
                let (i, rem) = (idx / (ny * nz), idx % (ny * nz));
                let (j, k) = (rem / nz, rem % nz);
                let (im, ip, jm, jp, km, kp) = (wm(i, nx), wp(i, nx), wm(j, ny), wp(j, ny), wm(k, nz), wp(k, nz));
                let nb = wx * (x[(im * ny + j) * nz + k] + x[(ip * ny + j) * nz + k])
                    + wy * (x[(i * ny + jm) * nz + k] + x[(i * ny + jp) * nz + k])
                    + wz * (x[(i * ny + j) * nz + km] + x[(i * ny + j) * nz + kp]);
                x[idx] = (b[idx] + nb) * inv_d;
            }
        }
    }
}
