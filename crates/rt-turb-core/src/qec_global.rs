//! Global QEC Dual-Moat dipole sweep, anisotropic periodic Laplacian assembly, & SoG smoother.

use crate::sparse_mat::SparseMat;
use crate::GridShape;

pub fn qec_dual_moat_pair_sweep(grid: GridShape, u: &mut [f64], star1: &[f64]) -> usize {
    let (nx, ny, nz, nv) = (grid.nx, grid.ny, grid.nz, grid.num_vertices());
    let vid = |i: usize, j: usize, k: usize| ((i % nx) * ny + (j % ny)) * nz + (k % nz);
    let mut div = vec![0.0_f64; nv];
    for i in 0..nx { for j in 0..ny { for k in 0..nz {
        let (v, vx, vy, vz) = (vid(i, j, k), vid(i + nx - 1, j, k), vid(i, j + ny - 1, k), vid(i, j, k + nz - 1));
        div[v] = (star1[vx] * u[vx] - star1[v] * u[v])
            + (star1[nv + vy] * u[nv + vy] - star1[nv + v] * u[nv + v])
            + (star1[2 * nv + vz] * u[2 * nv + vz] - star1[2 * nv + v] * u[2 * nv + v]);
    } } }
    let (mut claimed, mut phi, mut paired) = (vec![false; nv], vec![0.0_f64; nv], 0usize);
    for i in 0..nx { for j in 0..ny { for k in 0..nz {
        let v0 = vid(i, j, k);
        if claimed[v0] { continue; }
        let d0_v0 = star1[v0] + star1[vid(i + nx - 1, j, k)]
            + star1[nv + v0] + star1[nv + vid(i, j + ny - 1, k)]
            + star1[2 * nv + v0] + star1[2 * nv + vid(i, j, k + nz - 1)];
        let nbrs = [
            (vid(i + 1, j, k), i + 1, j, k, star1[v0]),
            (vid(i, j + 1, k), i, j + 1, k, star1[nv + v0]),
            (vid(i, j, k + 1), i, j, k + 1, star1[2 * nv + v0]),
        ];
        for (v1, i1, j1, k1, w_edge) in nbrs {
            if !claimed[v1] && div[v0] * div[v1] < -1e-28 {
                let d0_v1 = star1[v1] + star1[vid(i1 + nx - 1, j1, k1)]
                    + star1[nv + v1] + star1[nv + vid(i1, j1 + ny - 1, k1)]
                    + star1[2 * nv + v1] + star1[2 * nv + vid(i1, j1, k1 + nz - 1)];
                let step = (div[v0] - div[v1]) / (d0_v0 + d0_v1 + 2.0 * w_edge).max(1e-14);
                phi[v0] += step; phi[v1] -= step; claimed[v0] = true; claimed[v1] = true; paired += 1; break;
            }
        }
    } } }
    for i in 0..nx { for j in 0..ny { for k in 0..nz {
        let v0 = vid(i, j, k);
        u[v0] -= phi[vid(i + 1, j, k)] - phi[v0];
        u[nv + v0] -= phi[vid(i, j + 1, k)] - phi[v0];
        u[2 * nv + v0] -= phi[vid(i, j, k + 1)] - phi[v0];
    } } }
    paired
}

pub fn assemble_aniso_laplacian(grid: GridShape, weights: [f64; 3]) -> SparseMat {
    let (nx, ny, nz, nv) = (grid.nx, grid.ny, grid.nz, grid.num_vertices());
    let vid = |i: usize, j: usize, k: usize| ((i % nx) * ny + (j % ny)) * nz + (k % nz);
    let mut a = SparseMat::zeros(nv, nv);
    for i in 0..nx { for j in 0..ny { for k in 0..nz {
        let v = vid(i, j, k);
        let nbrs = [
            (vid(i + 1, j, k), weights[0]), (vid(i + nx - 1, j, k), weights[0]),
            (vid(i, j + 1, k), weights[1]), (vid(i, j + ny - 1, k), weights[1]),
            (vid(i, j, k + 1), weights[2]), (vid(i, j, k + nz - 1), weights[2]),
        ];
        let mut diag = 0.0;
        for (nb, w) in nbrs { diag += w; a.add_entry(v, nb, -w); }
        a.add_entry(v, v, diag);
    } } }
    a
}

pub fn sog_coarse_precondition(rhs: &[f64], h: f64) -> Vec<f64> {
    let n = rhs.len();
    let (mut out, h2) = (vec![0.0_f64; n], h * h);
    let scales = [(0.50, 0.25), (0.35, 1.00), (0.15, 4.00)];
    for (i, dst) in out.iter_mut().enumerate().take(n) {
        let mut sum = 0.0;
        for (j, &rj) in rhs.iter().enumerate() {
            let d = (i as isize - j as isize).unsigned_abs().min(n - (i as isize - j as isize).unsigned_abs()) as f64;
            let r2 = d * d * h2;
            let k: f64 = scales.iter().map(|&(w, s)| w * (-r2 / (2.0 * s * s)).exp()).sum();
            sum += k * rj;
        }
        *dst = sum;
    }
    out
}
