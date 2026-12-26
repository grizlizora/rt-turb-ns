//! Branchless matrix-free structured periodic 3D DEC operators (`with_min_len(4)` for
//! Apple M3 Pro 5 P-cores, zero-RAM `HodgeDiag::Uniform`, & fused `out = u - d0(phi) - f_bar`).

use crate::{GridShape, HodgeDiag};
use rayon::prelude::*;

pub use crate::matrix_free_curl::{apply_b1_m1, apply_b2, apply_d1};

#[inline] fn wrap_p(i: usize, n: usize) -> usize { if i + 1 == n { 0 } else { i + 1 } }
#[inline] fn wrap_m(i: usize, n: usize) -> usize { if i == 0 { n - 1 } else { i - 1 } }

/// Deterministic parallel dot product (`with_min_len(4)` at `nv >= 16384`, ordered slab sum).
#[inline]
pub fn det_dot(grid: GridShape, a: &[f64], b: &[f64]) -> f64 {
    let (stride, nv) = (grid.ny * grid.nz, grid.num_vertices());
    let n_comp = a.len() / nv;
    if nv < 16384 { return a.iter().zip(b).map(|(x, y)| x * y).sum(); }
    let slabs: Vec<f64> = (0..grid.nx)
        .into_par_iter()
        .with_min_len(4)
        .map(|i| {
            let mut s = 0.0;
            for c in 0..n_comp {
                let off = c * nv + i * stride;
                for t in 0..stride { s += a[off + t] * b[off + t]; }
            }
            s
        })
        .collect();
    slabs.into_iter().sum()
}

/// Matrix-free `out = d0 * phi` (vertices -> edges) with peeled `k`-boundary (branchless inner loop).
pub fn apply_d0(g: GridShape, phi: &[f64], out: &mut [f64]) {
    let (nx, ny, nz, nv, slab) = (g.nx, g.ny, g.nz, g.num_vertices(), g.ny * g.nz);
    let (ox, bc) = out.split_at_mut(nv);
    let (oy, oz) = bc.split_at_mut(nv);
    let run_i = |i: usize, sx: &mut [f64], sy: &mut [f64], sz: &mut [f64]| {
        let ip = wrap_p(i, nx);
        for j in 0..ny {
            let jp = wrap_p(j, ny);
            let (r, rip, rjp, b) = ((i * ny + j) * nz, (ip * ny + j) * nz, (i * ny + jp) * nz, j * nz);
            for k in 0..nz - 1 {
                let p0 = phi[r + k];
                sx[b + k] = phi[rip + k] - p0;
                sy[b + k] = phi[rjp + k] - p0;
                sz[b + k] = phi[r + k + 1] - p0;
            }
            let (k, p0) = (nz - 1, phi[r + nz - 1]);
            sx[b + k] = phi[rip + k] - p0;
            sy[b + k] = phi[rjp + k] - p0;
            sz[b + k] = phi[r] - p0;
        }
    };
    if nv >= 16384 {
        ox.par_chunks_mut(slab).zip(oy.par_chunks_mut(slab)).zip(oz.par_chunks_mut(slab))
            .with_min_len(4).enumerate().for_each(|(i, ((sx, sy), sz))| run_i(i, sx, sy, sz));
    } else {
        for i in 0..nx { run_i(i, &mut ox[i * slab..(i + 1) * slab], &mut oy[i * slab..(i + 1) * slab], &mut oz[i * slab..(i + 1) * slab]); }
    }
}

/// Fused 1-pass `out = u - d0(phi) - f_bar` (eliminates `dphi` allocation + 1 full pass!).
pub fn apply_sub_d0_fused(g: GridShape, u: &[f64], phi: &[f64], f_bar: [f64; 3], out: &mut [f64]) {
    let (nx, ny, nz, nv, slab) = (g.nx, g.ny, g.nz, g.num_vertices(), g.ny * g.nz);
    let (u0, u1, u2) = (&u[0..nv], &u[nv..2 * nv], &u[2 * nv..3 * nv]);
    let (ox, bc) = out.split_at_mut(nv);
    let (oy, oz) = bc.split_at_mut(nv);
    let (fb0, fb1, fb2) = (f_bar[0], f_bar[1], f_bar[2]);
    let run_i = |i: usize, sx: &mut [f64], sy: &mut [f64], sz: &mut [f64]| {
        let ip = wrap_p(i, nx);
        for j in 0..ny {
            let jp = wrap_p(j, ny);
            let (r, rip, rjp, b) = ((i * ny + j) * nz, (ip * ny + j) * nz, (i * ny + jp) * nz, j * nz);
            for k in 0..nz - 1 {
                let p0 = phi[r + k];
                sx[b + k] = (u0[r + k] - fb0) - (phi[rip + k] - p0);
                sy[b + k] = (u1[r + k] - fb1) - (phi[rjp + k] - p0);
                sz[b + k] = (u2[r + k] - fb2) - (phi[r + k + 1] - p0);
            }
            let (k, p0) = (nz - 1, phi[r + nz - 1]);
            sx[b + k] = (u0[r + k] - fb0) - (phi[rip + k] - p0);
            sy[b + k] = (u1[r + k] - fb1) - (phi[rjp + k] - p0);
            sz[b + k] = (u2[r + k] - fb2) - (phi[r] - p0);
        }
    };
    if nv >= 16384 {
        ox.par_chunks_mut(slab).zip(oy.par_chunks_mut(slab)).zip(oz.par_chunks_mut(slab))
            .with_min_len(4).enumerate().for_each(|(i, ((sx, sy), sz))| run_i(i, sx, sy, sz));
    } else {
        for i in 0..nx { run_i(i, &mut ox[i * slab..(i + 1) * slab], &mut oy[i * slab..(i + 1) * slab], &mut oz[i * slab..(i + 1) * slab]); }
    }
}

/// Matrix-free `out = B1 * M1 * u` supporting zero-RAM `HodgeDiag::Uniform` (0 star1 loads!).
pub fn apply_b1_m1_hodge(g: GridShape, u: &[f64], star1: &HodgeDiag, out: &mut [f64]) {
    let [w0, w1, w2] = match star1 {
        HodgeDiag::Uniform(w, _) => *w,
        HodgeDiag::Variable(v) => { apply_b1_m1(g, u, v, out); return; }
    };
    let (nx, ny, nz, nv, slab) = (g.nx, g.ny, g.nz, g.num_vertices(), g.ny * g.nz);
    let (u0, u1, u2) = (&u[0..nv], &u[nv..2 * nv], &u[2 * nv..3 * nv]);
    let run_i = |i: usize, o_slab: &mut [f64]| {
        let im = wrap_m(i, nx);
        for j in 0..ny {
            let jm = wrap_m(j, ny);
            let (r, rim, rjm, b) = ((i * ny + j) * nz, (im * ny + j) * nz, (i * ny + jm) * nz, j * nz);
            o_slab[b] = w0 * (u0[rim] - u0[r]) + w1 * (u1[rjm] - u1[r]) + w2 * (u2[r + nz - 1] - u2[r]);
            for k in 1..nz {
                o_slab[b + k] = w0 * (u0[rim + k] - u0[r + k]) + w1 * (u1[rjm + k] - u1[r + k]) + w2 * (u2[r + k - 1] - u2[r + k]);
            }
        }
    };
    if nv >= 16384 { out.par_chunks_mut(slab).with_min_len(4).enumerate().for_each(|(i, s)| run_i(i, s)); }
    else { for i in 0..nx { run_i(i, &mut out[i * slab..(i + 1) * slab]); } }
}
