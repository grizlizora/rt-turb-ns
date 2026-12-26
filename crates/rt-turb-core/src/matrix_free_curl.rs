//! Branchless matrix-free DEC curl/divergence operators (`apply_b1_m1`, `apply_d1`, `apply_b2`).

use crate::GridShape;
use rayon::prelude::*;

#[inline] fn wrap_p(i: usize, n: usize) -> usize { if i + 1 == n { 0 } else { i + 1 } }
#[inline] fn wrap_m(i: usize, n: usize) -> usize { if i == 0 { n - 1 } else { i - 1 } }

/// Matrix-free `out = B1 * M1 * u = d0^T * (star1 * u)` (peeled `k = 0`, branchless `1..nz`).
pub fn apply_b1_m1(g: GridShape, u: &[f64], star1: &[f64], out: &mut [f64]) {
    let (nx, ny, nz, nv, slab) = (g.nx, g.ny, g.nz, g.num_vertices(), g.ny * g.nz);
    let (u0, u1, u2) = (&u[0..nv], &u[nv..2 * nv], &u[2 * nv..3 * nv]);
    let (s0, s1, s2) = (&star1[0..nv], &star1[nv..2 * nv], &star1[2 * nv..3 * nv]);
    let run_i = |i: usize, o_slab: &mut [f64]| {
        let im = wrap_m(i, nx);
        for j in 0..ny {
            let jm = wrap_m(j, ny);
            let (r, rim, rjm, b) = ((i * ny + j) * nz, (im * ny + j) * nz, (i * ny + jm) * nz, j * nz);
            o_slab[b] = (s0[rim] * u0[rim] - s0[r] * u0[r]) + (s1[rjm] * u1[rjm] - s1[r] * u1[r])
                + (s2[r + nz - 1] * u2[r + nz - 1] - s2[r] * u2[r]);
            for k in 1..nz {
                o_slab[b + k] = (s0[rim + k] * u0[rim + k] - s0[r + k] * u0[r + k])
                    + (s1[rjm + k] * u1[rjm + k] - s1[r + k] * u1[r + k])
                    + (s2[r + k - 1] * u2[r + k - 1] - s2[r + k] * u2[r + k]);
            }
        }
    };
    if nv >= 16384 { out.par_chunks_mut(slab).with_min_len(4).enumerate().for_each(|(i, s)| run_i(i, s)); }
    else { for i in 0..nx { run_i(i, &mut out[i * slab..(i + 1) * slab]); } }
}

/// Matrix-free `out = d1 * u` (edges -> faces) with peeled `k = nz - 1` (branchless inner loop).
pub fn apply_d1(g: GridShape, u: &[f64], out: &mut [f64]) {
    let (nx, ny, nz, nv, slab) = (g.nx, g.ny, g.nz, g.num_vertices(), g.ny * g.nz);
    let (u0, u1, u2) = (&u[0..nv], &u[nv..2 * nv], &u[2 * nv..3 * nv]);
    let (a, bc) = out.split_at_mut(nv);
    let (b, c) = bc.split_at_mut(nv);
    let run_i = |i: usize, fx: &mut [f64], fy: &mut [f64], fz: &mut [f64]| {
        let ip = wrap_p(i, nx);
        for j in 0..ny {
            let jp = wrap_p(j, ny);
            let (r, rip, rjp, bs) = ((i * ny + j) * nz, (ip * ny + j) * nz, (i * ny + jp) * nz, j * nz);
            for k in 0..nz - 1 {
                let (v0, v1, v2) = (u0[r + k], u1[r + k], u2[r + k]);
                fx[bs + k] = v1 + u2[rjp + k] - u1[r + k + 1] - v2;
                fy[bs + k] = v2 + u0[r + k + 1] - u2[rip + k] - v0;
                fz[bs + k] = v0 + u1[rip + k] - u0[rjp + k] - v1;
            }
            let k = nz - 1;
            let (v0, v1, v2) = (u0[r + k], u1[r + k], u2[r + k]);
            fx[bs + k] = v1 + u2[rjp + k] - u1[r] - v2;
            fy[bs + k] = v2 + u0[r] - u2[rip + k] - v0;
            fz[bs + k] = v0 + u1[rip + k] - u0[rjp + k] - v1;
        }
    };
    if nv >= 16384 {
        a.par_chunks_mut(slab).zip(b.par_chunks_mut(slab)).zip(c.par_chunks_mut(slab))
            .with_min_len(4).enumerate().for_each(|(i, ((fx, fy), fz))| run_i(i, fx, fy, fz));
    } else {
        for i in 0..nx { run_i(i, &mut a[i * slab..(i + 1) * slab], &mut b[i * slab..(i + 1) * slab], &mut c[i * slab..(i + 1) * slab]); }
    }
}

/// Matrix-free `out = B2 * f = d1^T * f` (faces -> edges) with peeled `k = 0` (branchless `1..nz`).
pub fn apply_b2(g: GridShape, f: &[f64], out: &mut [f64]) {
    let (nx, ny, nz, nv, slab) = (g.nx, g.ny, g.nz, g.num_vertices(), g.ny * g.nz);
    let (f0, f1, f2) = (&f[0..nv], &f[nv..2 * nv], &f[2 * nv..3 * nv]);
    let (a, bc) = out.split_at_mut(nv);
    let (b, c) = bc.split_at_mut(nv);
    let run_i = |i: usize, ox: &mut [f64], oy: &mut [f64], oz: &mut [f64]| {
        let im = wrap_m(i, nx);
        for j in 0..ny {
            let jm = wrap_m(j, ny);
            let (r, rim, rjm, bs) = ((i * ny + j) * nz, (im * ny + j) * nz, (i * ny + jm) * nz, j * nz);
            let km0 = nz - 1;
            ox[bs] = (f1[r + km0] - f1[r]) + (f2[r] - f2[rjm]);
            oy[bs] = (f0[r] - f0[r + km0]) + (f2[rim] - f2[r]);
            oz[bs] = (f0[rjm] - f0[r]) + (f1[r] - f1[rim]);
            for k in 1..nz {
                ox[bs + k] = (f1[r + k - 1] - f1[r + k]) + (f2[r + k] - f2[rjm + k]);
                oy[bs + k] = (f0[r + k] - f0[r + k - 1]) + (f2[rim + k] - f2[r + k]);
                oz[bs + k] = (f0[rjm + k] - f0[r + k]) + (f1[r + k] - f1[rim + k]);
            }
        }
    };
    if nv >= 16384 {
        a.par_chunks_mut(slab).zip(b.par_chunks_mut(slab)).zip(c.par_chunks_mut(slab))
            .with_min_len(4).enumerate().for_each(|(i, ((ox, oy), oz))| run_i(i, ox, oy, oz));
    } else {
        for i in 0..nx { run_i(i, &mut a[i * slab..(i + 1) * slab], &mut b[i * slab..(i + 1) * slab], &mut c[i * slab..(i + 1) * slab]); }
    }
}
