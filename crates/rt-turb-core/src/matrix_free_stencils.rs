//! Branchless hoisted-axis NEON curl stencils (`with_min_len(4)` for 5 P-cores):
//! separable P12 and stack-scratch 2-buffer peeled Symanzik O(h^4) `apply_k_curl_sym4`.

use crate::matrix_free_dec::apply_d1;
use crate::GridShape;
use rayon::prelude::*;

pub use crate::stencils_lifting::{
    apply_lap7_f64, lift_edge_to_vertex_4, lift_vertex_to_edge_adj4, smooth_rb_gs_f32,
};

#[inline] fn wp(i: usize, n: usize) -> usize { if i + 1 == n { 0 } else { i + 1 } }
#[inline] fn wm(i: usize, n: usize) -> usize { if i == 0 { n - 1 } else { i - 1 } }

/// Separable 3-pass pair-sum `P12` (`z -> y -> x`, exact match to `dec.p12`).
pub fn apply_p12(g: GridShape, f: &[f64], out: &mut [f64], tmp: &mut [f64]) {
    let (nx, ny, nz, nv, slab) = (g.nx, g.ny, g.nz, g.num_vertices(), g.ny * g.nz);
    for a in 0..3 {
        let (src, dst, tbuf) = (&f[a * nv..(a + 1) * nv], &mut out[a * nv..(a + 1) * nv], &mut tmp[0..nv]);
        let (dx_p, dy_p, dz_p) = (a == 0, a == 1, a == 2);
        let pass12 = |i: usize, d_slab: &mut [f64], t_slab: &mut [f64]| {
            let s_slab = &src[i * slab..(i + 1) * slab];
            for j in 0..ny {
                let r = j * nz;
                if dz_p {
                    for k in 0..nz - 1 { t_slab[r + k] = s_slab[r + k] + s_slab[r + k + 1]; }
                    t_slab[r + nz - 1] = s_slab[r + nz - 1] + s_slab[r];
                } else {
                    t_slab[r] = s_slab[r] + s_slab[r + nz - 1];
                    for k in 1..nz { t_slab[r + k] = s_slab[r + k] + s_slab[r + k - 1]; }
                }
            }
            for j in 0..ny {
                let (r, rn) = (j * nz, (if dy_p { wp(j, ny) } else { wm(j, ny) }) * nz);
                for k in 0..nz { d_slab[r + k] = t_slab[r + k] + t_slab[rn + k]; }
            }
        };
        if nv >= 16384 {
            dst.par_chunks_mut(slab).zip(tbuf.par_chunks_mut(slab)).with_min_len(4).enumerate().for_each(|(i, (d, t))| pass12(i, d, t));
            tbuf.par_chunks_mut(slab).with_min_len(4).enumerate().for_each(|(i, t)| {
                let inb = if dx_p { wp(i, nx) } else { wm(i, nx) };
                let (s0, s1) = (&dst[i * slab..(i + 1) * slab], &dst[inb * slab..(inb + 1) * slab]);
                for m in 0..slab { t[m] = 0.125 * (s0[m] + s1[m]); }
            });
        } else {
            for i in 0..nx { pass12(i, &mut dst[i * slab..(i + 1) * slab], &mut tbuf[i * slab..(i + 1) * slab]); }
            for i in 0..nx {
                let inb = if dx_p { wp(i, nx) } else { wm(i, nx) };
                for m in 0..slab { tbuf[i * slab + m] = 0.125 * (dst[i * slab + m] + dst[inb * slab + m]); }
            }
        }
        dst.copy_from_slice(tbuf);
    }
}

/// Matrix-free factored `K_curl u = P12 (d1 u)` (exact `< 1e-15` match to CSR `k_curl`).
pub fn apply_k_curl(g: GridShape, u: &[f64], out: &mut [f64], buf_f: &mut [f64], tmp: &mut [f64]) {
    apply_d1(g, u, buf_f);
    apply_p12(g, buf_f, out, tmp);
}

/// Fused 3-pass 2-buffer Symanzik O(h^4) `K_curl^(4) u = (I - (1/6)*Delta_7) P12(d1 u)`.
pub fn apply_k_curl_sym4(g: GridShape, u: &[f64], out: &mut [f64], tmp: &mut [f64]) {
    let (nx, ny, nz, nv, slab) = (g.nx, g.ny, g.nz, g.num_vertices(), g.ny * g.nz);
    let (u0, u1, u2) = (&u[0..nv], &u[nv..2 * nv], &u[2 * nv..3 * nv]);
    let pass1 = |i: usize, o0: &mut [f64], o1: &mut [f64], o2: &mut [f64], sc: &mut [f64]| {
        let ip = wp(i, nx);
        let (s0, s12) = sc.split_at_mut(slab);
        let (s1, s2) = s12.split_at_mut(slab);
        for j in 0..ny {
            let (r, rip, rjp, b) = ((i * ny + j) * nz, (ip * ny + j) * nz, (i * ny + wp(j, ny)) * nz, j * nz);
            let (f0_0, f1_0, f2_0) = (u1[r] + u2[rjp] - u1[r + 1] - u2[r], u2[r] + u0[r + 1] - u2[rip] - u0[r], u0[r] + u1[rip] - u0[rjp] - u1[r]);
            let (mut f0_p, mut f1_p, mut f2_p) = (f0_0, f1_0, f2_0);
            for k in 1..nz - 1 {
                let (v0, v1, v2) = (u0[r + k], u1[r + k], u2[r + k]);
                let (fx, fy, fz) = (v1 + u2[rjp + k] - u1[r + k + 1] - v2, v2 + u0[r + k + 1] - u2[rip + k] - v0, v0 + u1[rip + k] - u0[rjp + k] - v1);
                s0[b + k] = fx + f0_p; s1[b + k] = fy + f1_p; s2[b + k - 1] = f2_p + fz;
                f0_p = fx; f1_p = fy; f2_p = fz;
            }
            let kl = nz - 1;
            let (v0, v1, v2) = (u0[r + kl], u1[r + kl], u2[r + kl]);
            let (fx, fy, fz) = (v1 + u2[rjp + kl] - u1[r] - v2, v2 + u0[r] - u2[rip + kl] - v0, v0 + u1[rip + kl] - u0[rjp + kl] - v1);
            s0[b + kl] = fx + f0_p; s1[b + kl] = fy + f1_p; s2[b + kl - 1] = f2_p + fz;
            s0[b] = f0_0 + fx; s1[b] = f1_0 + fy; s2[b + kl] = fz + f2_0;
        }
        for j in 0..ny {
            let (r, rm, rp) = (j * nz, wm(j, ny) * nz, wp(j, ny) * nz);
            for k in 0..nz { o0[r + k] = s0[r + k] + s0[rm + k]; o1[r + k] = s1[r + k] + s1[rp + k]; o2[r + k] = s2[r + k] + s2[rm + k]; }
        }
    };
    {
        let (bf0, bf12) = out.split_at_mut(nv);
        let (bf1, bf2) = bf12.split_at_mut(nv);
        if nv >= 16384 {
            let init_sc = || if slab <= 1024 { (Vec::new(), [0.0_f64; 3 * 1024]) } else { (vec![0.0; 3 * slab], [0.0_f64; 3 * 1024]) };
            bf0.par_chunks_mut(slab).zip(bf1.par_chunks_mut(slab)).zip(bf2.par_chunks_mut(slab)).with_min_len(4).enumerate()
                .for_each_init(init_sc, |(dyn_s, stk_s), (i, ((o0, o1), o2))| { pass1(i, o0, o1, o2, if slab <= 1024 { &mut stk_s[..3 * slab] } else { &mut dyn_s[..] }); });
        } else if slab <= 1024 {
            let mut stk = [0.0_f64; 3 * 1024];
            for i in 0..nx { pass1(i, &mut bf0[i * slab..(i + 1) * slab], &mut bf1[i * slab..(i + 1) * slab], &mut bf2[i * slab..(i + 1) * slab], &mut stk[..3 * slab]); }
        } else {
            let mut sc = vec![0.0; 3 * slab];
            for i in 0..nx { pass1(i, &mut bf0[i * slab..(i + 1) * slab], &mut bf1[i * slab..(i + 1) * slab], &mut bf2[i * slab..(i + 1) * slab], &mut sc); }
        }
    }
    let (t0, t12) = tmp.split_at_mut(nv);
    let (t1, t2) = t12.split_at_mut(nv);
    let pass2 = |i: usize, o0: &mut [f64], o1: &mut [f64], o2: &mut [f64]| {
        let (im, ip, r) = (wm(i, nx) * slab, wp(i, nx) * slab, i * slab);
        for m in 0..slab { o0[m] = 0.125 * (out[r + m] + out[ip + m]); o1[m] = 0.125 * (out[nv + r + m] + out[nv + im + m]); o2[m] = 0.125 * (out[2 * nv + r + m] + out[2 * nv + im + m]); }
    };
    if nv >= 16384 {
        t0.par_chunks_mut(slab).zip(t1.par_chunks_mut(slab)).zip(t2.par_chunks_mut(slab)).with_min_len(4).enumerate().for_each(|(i, ((o0, o1), o2))| pass2(i, o0, o1, o2));
    } else { for i in 0..nx { pass2(i, &mut t0[i * slab..(i + 1) * slab], &mut t1[i * slab..(i + 1) * slab], &mut t2[i * slab..(i + 1) * slab]); } }
    let (o0, o12) = out.split_at_mut(nv);
    let (o1, o2) = o12.split_at_mut(nv);
    let c = 1.0 / 6.0;
    let pass3 = |i: usize, d0: &mut [f64], d1s: &mut [f64], d2: &mut [f64]| {
        let (im, ip) = (wm(i, nx), wp(i, nx));
        for (a, dst) in [d0, d1s, d2].into_iter().enumerate() {
            let s = &tmp[a * nv..(a + 1) * nv];
            for j in 0..ny {
                let (jm, jp) = (wm(j, ny), wp(j, ny));
                let (r, rim, rip, rjm, rjp, b) = ((i * ny + j) * nz, (im * ny + j) * nz, (ip * ny + j) * nz, (i * ny + jm) * nz, (i * ny + jp) * nz, j * nz);
                let v0 = s[r];
                dst[b] = v0 + c * (6.0 * v0 - (s[rim] + s[rip] + s[rjm] + s[rjp] + s[r + nz - 1] + s[r + 1]));
                for k in 1..nz - 1 { let vk = s[r + k]; dst[b + k] = vk + c * (6.0 * vk - (s[rim + k] + s[rip + k] + s[rjm + k] + s[rjp + k] + s[r + k - 1] + s[r + k + 1])); }
                let (kl, vl) = (nz - 1, s[r + nz - 1]);
                dst[b + kl] = vl + c * (6.0 * vl - (s[rim + kl] + s[rip + kl] + s[rjm + kl] + s[rjp + kl] + s[r + kl - 1] + s[r]));
            }
        }
    };
    if nv >= 16384 {
        o0.par_chunks_mut(slab).zip(o1.par_chunks_mut(slab)).zip(o2.par_chunks_mut(slab)).with_min_len(4).enumerate().for_each(|(i, ((d0, d1s), d2))| pass3(i, d0, d1s, d2));
    } else { for i in 0..nx { pass3(i, &mut o0[i * slab..(i + 1) * slab], &mut o1[i * slab..(i + 1) * slab], &mut o2[i * slab..(i + 1) * slab]); } }
}
