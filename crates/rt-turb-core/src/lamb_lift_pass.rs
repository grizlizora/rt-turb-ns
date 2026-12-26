//! Pass 1 of Symanzik O(h^4) Beltrami-Lamb lifting (`L_4 + cross` -> `g_v`) & `det_axis_mean`.

use crate::{GridShape, HodgeDiag};
use rayon::prelude::*;

#[inline] fn wm(i: usize, n: usize) -> usize { if i == 0 { n - 1 } else { i - 1 } }
#[inline] fn wp(i: usize, n: usize) -> usize { if i + 1 == n { 0 } else { i + 1 } }

#[inline]
pub fn det_axis_mean(g: GridShape, slice: &[f64]) -> f64 {
    let (nv, stride) = (g.num_vertices(), g.ny * g.nz);
    if nv < 16384 { return slice.iter().sum::<f64>() / nv as f64; }
    let slabs: Vec<f64> = (0..g.nx).into_par_iter().with_min_len(4)
        .map(|i| slice[i * stride..(i + 1) * stride].iter().sum::<f64>()).collect();
    slabs.into_iter().sum::<f64>() / nv as f64
}

#[inline]
pub(crate) fn lamb_lift_pass1(
    g: GridShape, u: &[f64], ku: &[f64], star1: &HodgeDiag, g_eff: f64, g_v: &mut [f64],
) {
    let (nv, nx, ny, nz, slab) = (g.num_vertices(), g.nx, g.ny, g.nz, g.ny * g.nz);
    let (hx, hy, hz) = (g.hx(), g.hy(), g.hz());
    let (su0, su1, su2) = (0.0625 / hx, 0.0625 / hy, 0.0625 / hz);
    let uniform_w = star1.uniform_vals();
    let (sw0, sw1, sw2) = match uniform_w { Some(w) => (su0 / w[0], su1 / w[1], su2 / w[2]), None => (0.0, 0.0, 0.0) };
    let ub = [det_axis_mean(g, &u[0..nv]), det_axis_mean(g, &u[nv..2 * nv]), det_axis_mean(g, &u[2 * nv..3 * nv])];
    let (ub0, ub1, ub2) = (ub[0] / hx, ub[1] / hy, ub[2] / hz);
    let (u0, u1, u2) = (&u[0..nv], &u[nv..2 * nv], &u[2 * nv..3 * nv]);
    let (k0, k1, k2) = (&ku[0..nv], &ku[nv..2 * nv], &ku[2 * nv..3 * nv]);
    let (g0, g12) = g_v.split_at_mut(nv);
    let (g1, g2) = g12.split_at_mut(nv);
    let pass1 = |i: usize, o0: &mut [f64], o1: &mut [f64], o2: &mut [f64]| {
        let (im1, ip1) = (wm(i, nx), wp(i, nx));
        let im2 = wm(im1, nx);
        let (bi, bm1, bm2, bp1) = (i * slab, im1 * slab, im2 * slab, ip1 * slab);
        for j in 0..ny {
            let (jm1, jp1) = (wm(j, ny), wp(j, ny));
            let jm2 = wm(jm1, ny);
            let (rj, rjm1, rjm2, rjp1, b) = (bi + j * nz, bi + jm1 * nz, bi + jm2 * nz, bi + jp1 * nz, j * nz);
            let (xm2, xm1, xp1) = (bm2 + j * nz, bm1 + j * nz, bp1 + j * nz);
            if uniform_w.is_some() && nz >= 4 {
                let eval_k_u = |k: usize, km2: usize, km1: usize, kp1: usize| -> (f64, f64, f64) {
                    let ux = su0 * (-u0[xm2 + k] + 9.0 * (u0[xm1 + k] + u0[rj + k]) - u0[xp1 + k]) - ub0;
                    let uy = su1 * (-u1[rjm2 + k] + 9.0 * (u1[rjm1 + k] + u1[rj + k]) - u1[rjp1 + k]) - ub1;
                    let uz = su2 * (-u2[rj + km2] + 9.0 * (u2[rj + km1] + u2[rj + k]) - u2[rj + kp1]) - ub2;
                    let wx = sw0 * (-k0[xm2 + k] + 9.0 * (k0[xm1 + k] + k0[rj + k]) - k0[xp1 + k]);
                    let wy = sw1 * (-k1[rjm2 + k] + 9.0 * (k1[rjm1 + k] + k1[rj + k]) - k1[rjp1 + k]);
                    let wz = sw2 * (-k2[rj + km2] + 9.0 * (k2[rj + km1] + k2[rj + k]) - k2[rj + kp1]);
                    let uw = ux * wx + uy * wy + uz * wz;
                    let chi = 1.0 - g_eff * (uw * uw) / ((ux * ux + uy * uy + uz * uz) * (wx * wx + wy * wy + wz * wz) + 1e-30);
                    (-chi * (wy * uz - wz * uy), -chi * (wz * ux - wx * uz), -chi * (wx * uy - wy * ux))
                };
                let (v0, v1, v2) = eval_k_u(0, nz - 2, nz - 1, 1); o0[b] = v0; o1[b] = v1; o2[b] = v2;
                let (v0, v1, v2) = eval_k_u(1, nz - 1, 0, 2); o0[b + 1] = v0; o1[b + 1] = v1; o2[b + 1] = v2;
                for k in 2..nz - 1 { let (v0, v1, v2) = eval_k_u(k, k - 2, k - 1, k + 1); o0[b + k] = v0; o1[b + k] = v1; o2[b + k] = v2; }
                let kl = nz - 1;
                let (v0, v1, v2) = eval_k_u(kl, kl - 2, kl - 1, 0); o0[b + kl] = v0; o1[b + kl] = v1; o2[b + kl] = v2;
            } else {
                for k in 0..nz {
                    let km1 = wm(k, nz);
                    let (km2, kp1) = (wm(km1, nz), wp(k, nz));
                    let ux = su0 * (-u0[xm2 + k] + 9.0 * (u0[xm1 + k] + u0[rj + k]) - u0[xp1 + k]) - ub0;
                    let uy = su1 * (-u1[rjm2 + k] + 9.0 * (u1[rjm1 + k] + u1[rj + k]) - u1[rjp1 + k]) - ub1;
                    let uz = su2 * (-u2[rj + km2] + 9.0 * (u2[rj + km1] + u2[rj + k]) - u2[rj + kp1]) - ub2;
                    let wx = su0 * (-k0[xm2 + k] / star1[xm2 + k] + 9.0 * (k0[xm1 + k] / star1[xm1 + k] + k0[rj + k] / star1[rj + k]) - k0[xp1 + k] / star1[xp1 + k]);
                    let wy = su1 * (-k1[rjm2 + k] / star1[nv + rjm2 + k] + 9.0 * (k1[rjm1 + k] / star1[nv + rjm1 + k] + k1[rj + k] / star1[nv + rj + k]) - k1[rjp1 + k] / star1[nv + rjp1 + k]);
                    let wz = su2 * (-k2[rj + km2] / star1[2 * nv + rj + km2] + 9.0 * (k2[rj + km1] / star1[2 * nv + rj + km1] + k2[rj + k] / star1[2 * nv + rj + k]) - k2[rj + kp1] / star1[2 * nv + rj + kp1]);
                    let uw = ux * wx + uy * wy + uz * wz;
                    let chi = 1.0 - g_eff * (uw * uw) / ((ux * ux + uy * uy + uz * uz) * (wx * wx + wy * wy + wz * wz) + 1e-30);
                    o0[b + k] = -chi * (wy * uz - wz * uy); o1[b + k] = -chi * (wz * ux - wx * uz); o2[b + k] = -chi * (wx * uy - wy * ux);
                }
            }
        }
    };
    if nv >= 16384 {
        g0.par_chunks_mut(slab).zip(g1.par_chunks_mut(slab)).zip(g2.par_chunks_mut(slab))
            .with_min_len(4).enumerate().for_each(|(i, ((o0, o1), o2))| pass1(i, o0, o1, o2));
    } else {
        for i in 0..nx { pass1(i, &mut g0[i * slab..(i + 1) * slab], &mut g1[i * slab..(i + 1) * slab], &mut g2[i * slab..(i + 1) * slab]); }
    }
}
