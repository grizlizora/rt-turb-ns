//! Hoisted-axis 4th-order lifting stencils `L_4 / L_4^T`, 7-point `L0`, & symmetric RB-GS wrappers.

use crate::GridShape;
use rayon::prelude::*;

#[inline] fn wp(i: usize, n: usize) -> usize { if i + 1 == n { 0 } else { i + 1 } }
#[inline] fn wm(i: usize, n: usize) -> usize { if i == 0 { n - 1 } else { i - 1 } }

/// Hoisted-axis branchless 4th-order edge-to-vertex lifting `L_4` (unit-stride vectorizable `k`!).
pub fn lift_edge_to_vertex_4(g: GridShape, a: usize, src: &[f64], dst: &mut [f64]) {
    let (nx, ny, nz, nv, slab) = (g.nx, g.ny, g.nz, g.num_vertices(), g.ny * g.nz);
    let run_i = |i: usize, d_slab: &mut [f64]| match a {
        0 => {
            let (im1, ip1) = (wm(i, nx), wp(i, nx));
            let im2 = wm(im1, nx);
            let (s_m2, s_m1, s_0, s_p1) = (&src[im2 * slab..], &src[im1 * slab..], &src[i * slab..], &src[ip1 * slab..]);
            for m in 0..slab { d_slab[m] = 0.0625 * (-s_m2[m] + 9.0 * (s_m1[m] + s_0[m]) - s_p1[m]); }
        }
        1 => {
            let base = i * slab;
            for j in 0..ny {
                let (jm1, jp1) = (wm(j, ny), wp(j, ny));
                let jm2 = wm(jm1, ny);
                let (rm2, rm1, r0, rp1, b) = (base + jm2 * nz, base + jm1 * nz, base + j * nz, base + jp1 * nz, j * nz);
                for k in 0..nz { d_slab[b + k] = 0.0625 * (-src[rm2 + k] + 9.0 * (src[rm1 + k] + src[r0 + k]) - src[rp1 + k]); }
            }
        }
        _ => {
            let base = i * slab;
            for j in 0..ny {
                let (r, b) = (base + j * nz, j * nz);
                for k in 0..nz {
                    let (km1, kp1) = (wm(k, nz), wp(k, nz));
                    let km2 = wm(km1, nz);
                    d_slab[b + k] = 0.0625 * (-src[r + km2] + 9.0 * (src[r + km1] + src[r + k]) - src[r + kp1]);
                }
            }
        }
    };
    if nv >= 16384 { dst.par_chunks_mut(slab).with_min_len(4).enumerate().for_each(|(i, ds)| run_i(i, ds)); }
    else { for i in 0..nx { run_i(i, &mut dst[i * slab..(i + 1) * slab]); } }
}

/// Hoisted-axis branchless exact adjoint `L_4^T` scaled by `scale` (unit-stride vectorizable `k`!).
pub fn lift_vertex_to_edge_adj4(g: GridShape, a: usize, src: &[f64], scale: f64, dst: &mut [f64]) {
    let (nx, ny, nz, nv, slab, s) = (g.nx, g.ny, g.nz, g.num_vertices(), g.ny * g.nz, 0.0625 * scale);
    let run_i = |i: usize, d_slab: &mut [f64]| match a {
        0 => {
            let (im1, ip1) = (wm(i, nx), wp(i, nx));
            let ip2 = wp(ip1, nx);
            let (s_m1, s_0, s_p1, s_p2) = (&src[im1 * slab..], &src[i * slab..], &src[ip1 * slab..], &src[ip2 * slab..]);
            for m in 0..slab { d_slab[m] = s * (-s_m1[m] + 9.0 * (s_0[m] + s_p1[m]) - s_p2[m]); }
        }
        1 => {
            let base = i * slab;
            for j in 0..ny {
                let (jm1, jp1) = (wm(j, ny), wp(j, ny));
                let jp2 = wp(jp1, ny);
                let (rm1, r0, rp1, rp2, b) = (base + jm1 * nz, base + j * nz, base + jp1 * nz, base + jp2 * nz, j * nz);
                for k in 0..nz { d_slab[b + k] = s * (-src[rm1 + k] + 9.0 * (src[r0 + k] + src[rp1 + k]) - src[rp2 + k]); }
            }
        }
        _ => {
            let base = i * slab;
            for j in 0..ny {
                let (r, b) = (base + j * nz, j * nz);
                for k in 0..nz {
                    let (km1, kp1) = (wm(k, nz), wp(k, nz));
                    let kp2 = wp(kp1, nz);
                    d_slab[b + k] = s * (-src[r + km1] + 9.0 * (src[r + k] + src[r + kp1]) - src[r + kp2]);
                }
            }
        }
    };
    if nv >= 16384 { dst.par_chunks_mut(slab).with_min_len(4).enumerate().for_each(|(i, ds)| run_i(i, ds)); }
    else { for i in 0..nx { run_i(i, &mut dst[i * slab..(i + 1) * slab]); } }
}

/// Matrix-free 7-point anisotropic graph Laplacian `L0 * x` in `f64` (exact `< 1e-14` rel vs CSR).
#[inline]
pub fn apply_lap7_f64(g: GridShape, w: [f64; 3], x: &[f64], out: &mut [f64]) {
    crate::geom_amg_ops::apply_lap7_dims_f64([g.nx, g.ny, g.nz], w, x, out);
}

/// Symmetric 2-color Red-Black Gauss-Seidel (`rev=false`: R->B, `rev=true`: B->R).
#[inline]
pub fn smooth_rb_gs_f32(g: GridShape, w: [f32; 3], b: &[f32], x: &mut [f32], _tmp: &mut [f32], sweeps: usize, rev: bool) {
    crate::geom_amg_ops::smooth_dims_f32([g.nx, g.ny, g.nz], w, b, x, sweeps, rev);
}
