//! 3D field calibration metrics: peeled NEON Holder exponent & sliding-window 1-row Germano residual.

use crate::dec_topology::PeriodicDecComplex;
use rayon::prelude::*;

#[inline] fn wp(i: usize, n: usize) -> usize { if i + 1 == n { 0 } else { i + 1 } }
#[inline] fn wp2(i: usize, n: usize) -> usize { let p = i + 2; if p >= n { p - n } else { p } }

/// Estimate local Holder scaling exponent h_loc from two-scale increments (ratio r > 1).
#[inline]
pub fn estimate_local_holder(du_fine: f64, du_coarse: f64, scale_ratio: f64) -> f64 {
    if !du_fine.is_finite() || !du_coarse.is_finite() || du_fine <= 1e-15 || du_coarse <= 1e-15 { return 1.0; }
    ((du_coarse / du_fine).ln() / scale_ratio.ln()).clamp(0.05, 1.0)
}

/// Branchless peeled two-scale structure-function Holder exponent directly on 3D edge field `u`.
pub fn estimate_field_holder_h(dec: &PeriodicDecComplex, u: &[f64]) -> f64 {
    let (nx, ny, nz, nv) = (dec.grid.nx, dec.grid.ny, dec.grid.nz, dec.grid.num_vertices());
    let h_inv2 = [1.0 / dec.grid.hx().powi(2), 1.0 / dec.grid.hy().powi(2), 1.0 / dec.grid.hz().powi(2)];
    let slab_sums = |i: usize| -> (f64, f64) {
        let (ip1, ip2) = (wp(i, nx), wp2(i, nx));
        let (mut s1, mut s2) = (0.0_f64, 0.0_f64);
        for (a, &hi2) in h_inv2.iter().enumerate() {
            let (base, mut a1, mut a2) = (a * nv, 0.0_f64, 0.0_f64);
            for j in 0..ny {
                let (jp1, jp2) = (wp(j, ny), wp2(j, ny));
                let (r, rip1, rip2, rjp1, rjp2) = (
                    base + (i * ny + j) * nz, base + (ip1 * ny + j) * nz, base + (ip2 * ny + j) * nz,
                    base + (i * ny + jp1) * nz, base + (i * ny + jp2) * nz,
                );
                if nz >= 4 {
                    for k in 0..nz - 2 {
                        let u0 = u[r + k];
                        let (d1x, d1y, d1z) = (u[rip1 + k] - u0, u[rjp1 + k] - u0, u[r + k + 1] - u0);
                        let (d2x, d2y, d2z) = (u[rip2 + k] - u0, u[rjp2 + k] - u0, u[r + k + 2] - u0);
                        a1 += d1x * d1x + d1y * d1y + d1z * d1z;
                        a2 += d2x * d2x + d2y * d2y + d2z * d2z;
                    }
                    for k in [nz - 2, nz - 1] {
                        let (kp1, kp2, u0) = (wp(k, nz), wp2(k, nz), u[r + k]);
                        let (d1x, d1y, d1z) = (u[rip1 + k] - u0, u[rjp1 + k] - u0, u[r + kp1] - u0);
                        let (d2x, d2y, d2z) = (u[rip2 + k] - u0, u[rjp2 + k] - u0, u[r + kp2] - u0);
                        a1 += d1x * d1x + d1y * d1y + d1z * d1z;
                        a2 += d2x * d2x + d2y * d2y + d2z * d2z;
                    }
                } else {
                    for k in 0..nz {
                        let (kp1, kp2, u0) = (wp(k, nz), wp2(k, nz), u[r + k]);
                        let (d1x, d1y, d1z) = (u[rip1 + k] - u0, u[rjp1 + k] - u0, u[r + kp1] - u0);
                        let (d2x, d2y, d2z) = (u[rip2 + k] - u0, u[rjp2 + k] - u0, u[r + kp2] - u0);
                        a1 += d1x * d1x + d1y * d1y + d1z * d1z;
                        a2 += d2x * d2x + d2y * d2y + d2z * d2z;
                    }
                }
            }
            s1 += a1 * hi2; s2 += a2 * hi2;
        }
        (s1, s2)
    };
    let slabs: Vec<(f64, f64)> = if nv >= 16384 { (0..nx).into_par_iter().with_min_len(4).map(slab_sums).collect() } else { (0..nx).map(slab_sums).collect() };
    let (s1, s2) = slabs.into_iter().fold((0.0, 0.0), |(a, b), (x, y)| (a + x, b + y));
    estimate_local_holder(s1.sqrt(), s2.sqrt(), 2.0)
}

/// Sliding-window 3D 2h-vs-h Germano dynamic test-filter residual (4x fewer loads, L1 row buffers).
pub fn compute_germano_residual_3d(dec: &PeriodicDecComplex, u: &[f64]) -> [f64; 3] {
    let (nx, ny, nz, nv) = (dec.grid.nx, dec.grid.ny, dec.grid.nz, dec.grid.num_vertices());
    let (ihx, ihy, ihz, inv_n) = (1.0 / dec.grid.hx(), 1.0 / dec.grid.hy(), 1.0 / dec.grid.hz(), 1.0 / nv as f64);
    let fill_row = |i: usize, ip: usize, j: usize, dst: &mut [[f64; 7]]| {
        let (r0, r1) = ((i * ny + j) * nz, (ip * ny + j) * nz);
        for (k, slot) in dst.iter_mut().enumerate().take(nz) {
            let (v0, v1) = (r0 + k, r1 + k);
            let (ax, ay, az) = (u[v0] * ihx, u[nv + v0] * ihy, u[2 * nv + v0] * ihz);
            let (bx, by, bz) = (u[v1] * ihx, u[nv + v1] * ihy, u[2 * nv + v1] * ihz);
            *slot = [ax + bx, ay + by, az + bz, ax * ax + bx * bx, ay * ay + by * by, az * az + bz * bz, ax * ay + bx * by];
        }
    };
    let accum_pair = |ra: &[[f64; 7]], rb: &[[f64; 7]]| -> [f64; 3] {
        let (mut l_tr, mut l_aniso, mut l_shear) = (0.0_f64, 0.0_f64, 0.0_f64);
        let eval = |k: usize, kp: usize, lt: &mut f64, la: &mut f64, ls: &mut f64| {
            let (a0, a1, b0, b1) = (ra[k], ra[kp], rb[k], rb[kp]);
            let (mx, my, mz) = (0.125 * (a0[0] + a1[0] + b0[0] + b1[0]), 0.125 * (a0[1] + a1[1] + b0[1] + b1[1]), 0.125 * (a0[2] + a1[2] + b0[2] + b1[2]));
            let (lxx, lyy, lzz) = (0.125 * (a0[3] + a1[3] + b0[3] + b1[3]) - mx * mx, 0.125 * (a0[4] + a1[4] + b0[4] + b1[4]) - my * my, 0.125 * (a0[5] + a1[5] + b0[5] + b1[5]) - mz * mz);
            *lt += lxx + lyy + lzz;
            *la += (lxx - lyy).abs() + (lyy - lzz).abs();
            *ls += 0.125 * (a0[6] + a1[6] + b0[6] + b1[6]) - mx * my;
        };
        for k in 0..nz - 1 { eval(k, k + 1, &mut l_tr, &mut l_aniso, &mut l_shear); }
        eval(nz - 1, 0, &mut l_tr, &mut l_aniso, &mut l_shear);
        [l_tr * inv_n, l_aniso * inv_n, l_shear * inv_n]
    };
    let slab_germ = |i: usize| -> [f64; 3] {
        let ip = wp(i, nx);
        let (mut s_buf, mut d_buf);
        let rows: &mut [[f64; 7]] = if nz <= 64 { s_buf = [[0.0_f64; 7]; 3 * 64]; &mut s_buf[..3 * nz] } else { d_buf = vec![[0.0_f64; 7]; 3 * nz]; &mut d_buf };
        let (r_first, rest) = rows.split_at_mut(nz);
        let (mut r_cur, mut r_nxt) = rest.split_at_mut(nz);
        fill_row(i, ip, 0, r_first);
        r_cur.copy_from_slice(r_first);
        let mut acc = [0.0_f64; 3];
        for j in 0..ny - 1 {
            fill_row(i, ip, j + 1, r_nxt);
            let p = accum_pair(r_cur, r_nxt);
            acc[0] += p[0]; acc[1] += p[1]; acc[2] += p[2];
            std::mem::swap(&mut r_cur, &mut r_nxt);
        }
        let p = accum_pair(r_cur, r_first);
        [acc[0] + p[0], acc[1] + p[1], acc[2] + p[2]]
    };
    let slabs: Vec<[f64; 3]> = if nv >= 16384 { (0..nx).into_par_iter().with_min_len(4).map(slab_germ).collect() } else { (0..nx).map(slab_germ).collect() };
    slabs.into_iter().fold([0.0; 3], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]])
}
