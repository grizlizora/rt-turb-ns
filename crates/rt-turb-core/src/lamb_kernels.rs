//! Pass 2 (`L_4^T` + fused mean reduction) & orchestrator `fused_beltrami_lamb_passes`.

use crate::lamb_lift_pass::lamb_lift_pass1;
use crate::{GridShape, HodgeDiag};
use rayon::prelude::*;

pub use crate::lamb_lift_pass::det_axis_mean;

#[inline] fn wm(i: usize, n: usize) -> usize { if i == 0 { n - 1 } else { i - 1 } }
#[inline] fn wp(i: usize, n: usize) -> usize { if i + 1 == n { 0 } else { i + 1 } }

#[inline]
fn lamb_adj_pass2(g: GridShape, g_v: &[f64], proj_in: &mut [f64]) -> [f64; 3] {
    let (nv, nx, ny, nz, slab) = (g.num_vertices(), g.nx, g.ny, g.nz, g.ny * g.nz);
    let (gv0, gv1, gv2) = (&g_v[0..nv], &g_v[nv..2 * nv], &g_v[2 * nv..3 * nv]);
    let (p0, p12) = proj_in.split_at_mut(nv);
    let (p1, p2) = p12.split_at_mut(nv);
    let (sx, sy, sz) = (0.0625 * g.hx(), 0.0625 * g.hy(), 0.0625 * g.hz());
    let pass2 = |i: usize, o0: &mut [f64], o1: &mut [f64], o2: &mut [f64]| -> [f64; 3] {
        let (im1, ip1) = (wm(i, nx), wp(i, nx));
        let ip2 = wp(ip1, nx);
        let (bi, bm1, bp1, bp2) = (i * slab, im1 * slab, ip1 * slab, ip2 * slab);
        let (mut m0, mut m1, mut m2) = (0.0_f64, 0.0_f64, 0.0_f64);
        for j in 0..ny {
            let (jm1, jp1) = (wm(j, ny), wp(j, ny));
            let jp2 = wp(jp1, ny);
            let (rj, rjm1, rjp1, rjp2, b) = (bi + j * nz, bi + jm1 * nz, bi + jp1 * nz, bi + jp2 * nz, j * nz);
            let (xm1, xp1, xp2) = (bm1 + j * nz, bp1 + j * nz, bp2 + j * nz);
            if nz >= 4 {
                let (v0, v1, v2) = (
                    sx * (-gv0[xm1] + 9.0 * (gv0[rj] + gv0[xp1]) - gv0[xp2]),
                    sy * (-gv1[rjm1] + 9.0 * (gv1[rj] + gv1[rjp1]) - gv1[rjp2]),
                    sz * (-gv2[rj + nz - 1] + 9.0 * (gv2[rj] + gv2[rj + 1]) - gv2[rj + 2]),
                );
                o0[b] = v0; o1[b] = v1; o2[b] = v2; m0 += v0; m1 += v1; m2 += v2;
                for k in 1..nz - 2 {
                    let (v0, v1, v2) = (
                        sx * (-gv0[xm1 + k] + 9.0 * (gv0[rj + k] + gv0[xp1 + k]) - gv0[xp2 + k]),
                        sy * (-gv1[rjm1 + k] + 9.0 * (gv1[rj + k] + gv1[rjp1 + k]) - gv1[rjp2 + k]),
                        sz * (-gv2[rj + k - 1] + 9.0 * (gv2[rj + k] + gv2[rj + k + 1]) - gv2[rj + k + 2]),
                    );
                    o0[b + k] = v0; o1[b + k] = v1; o2[b + k] = v2; m0 += v0; m1 += v1; m2 += v2;
                }
                for k in [nz - 2, nz - 1] {
                    let (km1, kp1) = (k - 1, wp(k, nz));
                    let kp2 = wp(kp1, nz);
                    let (v0, v1, v2) = (
                        sx * (-gv0[xm1 + k] + 9.0 * (gv0[rj + k] + gv0[xp1 + k]) - gv0[xp2 + k]),
                        sy * (-gv1[rjm1 + k] + 9.0 * (gv1[rj + k] + gv1[rjp1 + k]) - gv1[rjp2 + k]),
                        sz * (-gv2[rj + km1] + 9.0 * (gv2[rj + k] + gv2[rj + kp1]) - gv2[rj + kp2]),
                    );
                    o0[b + k] = v0; o1[b + k] = v1; o2[b + k] = v2; m0 += v0; m1 += v1; m2 += v2;
                }
            } else {
                for k in 0..nz {
                    let (km1, kp1) = (wm(k, nz), wp(k, nz));
                    let kp2 = wp(kp1, nz);
                    let (v0, v1, v2) = (
                        sx * (-gv0[xm1 + k] + 9.0 * (gv0[rj + k] + gv0[xp1 + k]) - gv0[xp2 + k]),
                        sy * (-gv1[rjm1 + k] + 9.0 * (gv1[rj + k] + gv1[rjp1 + k]) - gv1[rjp2 + k]),
                        sz * (-gv2[rj + km1] + 9.0 * (gv2[rj + k] + gv2[rj + kp1]) - gv2[rj + kp2]),
                    );
                    o0[b + k] = v0; o1[b + k] = v1; o2[b + k] = v2; m0 += v0; m1 += v1; m2 += v2;
                }
            }
        }
        [m0, m1, m2]
    };
    let sum = if nv >= 16384 {
        let slabs: Vec<[f64; 3]> = p0.par_chunks_mut(slab).zip(p1.par_chunks_mut(slab)).zip(p2.par_chunks_mut(slab))
            .with_min_len(4).enumerate().map(|(i, ((o0, o1), o2))| pass2(i, o0, o1, o2)).collect();
        slabs.into_iter().fold([0.0; 3], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]])
    } else {
        let mut s = [0.0; 3];
        for i in 0..nx {
            let m = pass2(i, &mut p0[i * slab..(i + 1) * slab], &mut p1[i * slab..(i + 1) * slab], &mut p2[i * slab..(i + 1) * slab]);
            s[0] += m[0]; s[1] += m[1]; s[2] += m[2];
        }
        s
    };
    let inv_nv = 1.0 / nv as f64;
    [sum[0] * inv_nv, sum[1] * inv_nv, sum[2] * inv_nv]
}

/// Fused 2-pass `L_4` + Beltrami cross-product -> `g_v`, then `L_4^T` -> `ku_to_proj_in` (reusing
/// dead `ku` buffer in-place!), returning exact deterministic axis means `f_bar`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn fused_beltrami_lamb_passes(
    g: GridShape, u: &[f64], star1: &HodgeDiag, g_eff: f64, g_v: &mut [f64], ku_to_proj_in: &mut [f64],
) -> [f64; 3] {
    lamb_lift_pass1(g, u, ku_to_proj_in, star1, g_eff, g_v);
    lamb_adj_pass2(g, g_v, ku_to_proj_in)
}
