//! Zero-Extra-Memory Separable 3-Pass R2C 3D Spectral-DEC:
//! 1D separable eigenvalues (`~0 B/DOF`), safe `as_chunks_mut::<2>()` zero-copy aliasing,
//! fused `u - d0(phi) - f_bar`, & concurrent 3-component 5-core viscous CN (`with_min_len(4)`).

use crate::fft_1d::{FftPlan1D, C64};
use crate::matrix_free_dec::{apply_b1_m1_hodge, apply_sub_d0_fused};
use crate::spectral_fft_3d::{fft3d_fwd_zy, fft3d_mid_x_inv_zy};
use crate::{max_abs_finite, GridShape, HodgeDiag};
use std::f64::consts::PI;

pub use crate::spectral_fft_3d::SpectralWorkspace;

/// Exact 3D Spectral-DEC operator with 1D separable eigenvalues (`~0 B/DOF` RAM).
#[derive(Clone)]
pub struct SpectralDec {
    pub grid: GridShape, pub nz_h: usize, r2c_even: bool,
    plan_x: FftPlan1D, plan_y: FftPlan1D, plan_z: FftPlan1D, tw_r2c: Vec<C64>,
    sx: Vec<f64>, sy: Vec<f64>, sz: Vec<f64>, k2_x: Vec<usize>, k2_y: Vec<usize>, k2_z: Vec<usize>,
    w: [f64; 3], ih2: [f64; 3], hmin2_12: f64, pub inv_scale: f64,
}

impl SpectralDec {
    pub fn new(grid: GridShape, w: [f64; 3]) -> Self {
        let (nx, ny, nz) = (grid.nx, grid.ny, grid.nz);
        let r2c_even = nz.is_multiple_of(2);
        let (nz_h, m_z) = if r2c_even { (nz / 2 + 1, nz / 2) } else { (nz, nz) };
        let inv_scale = 1.0 / (nx * ny * m_z) as f64;
        let tw_r2c = (0..m_z).map(|k| { let a = -2.0 * PI * k as f64 / nz as f64; [a.cos(), a.sin()] }).collect();
        let sx = (0..nx).map(|i| 4.0 * (PI * i as f64 / nx as f64).sin().powi(2)).collect();
        let sy = (0..ny).map(|j| 4.0 * (PI * j as f64 / ny as f64).sin().powi(2)).collect();
        let sz = (0..nz_h).map(|k| 4.0 * (PI * k as f64 / nz as f64).sin().powi(2)).collect();
        let k2_x = (0..nx).map(|i| { let d = i.min(nx - i); d * d }).collect();
        let k2_y = (0..ny).map(|j| { let d = j.min(ny - j); d * d }).collect();
        let k2_z = (0..nz_h).map(|k| { let d = k.min(nz - k); d * d }).collect();
        let ih2 = [1.0 / grid.hx().powi(2), 1.0 / grid.hy().powi(2), 1.0 / grid.hz().powi(2)];
        let hmin2_12 = grid.hx().min(grid.hy()).min(grid.hz()).powi(2) / 12.0;
        Self {
            grid, nz_h, r2c_even, plan_x: FftPlan1D::new(nx), plan_y: FftPlan1D::new(ny), plan_z: FftPlan1D::new(m_z),
            tw_r2c, sx, sy, sz, k2_x, k2_y, k2_z, w, ih2, hmin2_12, inv_scale,
        }
    }

    pub fn heap_bytes(&self) -> usize {
        self.plan_x.heap_bytes() + self.plan_y.heap_bytes() + self.plan_z.heap_bytes()
            + self.tw_r2c.capacity() * std::mem::size_of::<C64>()
            + (self.sx.capacity() + self.sy.capacity() + self.sz.capacity()) * 8
            + (self.k2_x.capacity() + self.k2_y.capacity() + self.k2_z.capacity()) * std::mem::size_of::<usize>()
    }

    #[inline]
    fn fwd_zy(&self, inp: &[f64], spec: &mut [C64], par: bool) {
        fft3d_fwd_zy(self.grid, self.nz_h, self.r2c_even, &self.plan_y, &self.plan_z, &self.tw_r2c, inp, spec, par);
    }

    #[inline]
    fn mid_x_inv_zy<F>(&self, spec: &mut [C64], x_buf: &mut [C64], out: &mut [f64], par: bool, mult: F)
    where F: Fn(usize, usize, usize) -> f64 + Sync {
        fft3d_mid_x_inv_zy(self.grid, self.nz_h, self.r2c_even, &self.plan_x, &self.plan_y, &self.plan_z, &self.tw_r2c, spec, x_buf, out, par, mult);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn project_div_free_fused_into_ws(
        &self, u: &[f64], star1: &HodgeDiag, f_bar: [f64; 3],
        out: &mut [f64], rhs: &mut [f64], scratch: &mut [f64], sws: &mut SpectralWorkspace,
    ) {
        apply_b1_m1_hodge(self.grid, u, star1, rhs);
        let rhs_max = max_abs_finite(rhs);
        if !rhs_max.is_finite() { out.fill(f64::NAN); return; }
        let nv = self.grid.num_vertices();
        if rhs_max < 1e-15 {
            rhs.fill(0.0);
            if f_bar == [0.0; 3] { out.copy_from_slice(u); }
            else { for (a, &fb) in f_bar.iter().enumerate() { for (o, &ui) in out[a * nv..(a + 1) * nv].iter_mut().zip(&u[a * nv..(a + 1) * nv]) { *o = ui - fb; } } }
            return;
        }
        let n_half = self.grid.nx * self.grid.ny * self.nz_h;
        let (spec, x_buf) = sws.alias(scratch, n_half);
        let (w, inv_s, par) = (self.w, self.inv_scale, nv >= 16384);
        self.fwd_zy(rhs, spec, par);
        self.mid_x_inv_zy(spec, x_buf, rhs, par, |i, j, k| {
            let l0 = w[0] * self.sx[i] + w[1] * self.sy[j] + w[2] * self.sz[k];
            if (i == 0 && j == 0 && k == 0) || l0 <= 1e-30 { 0.0 } else { inv_s / l0 }
        });
        apply_sub_d0_fused(self.grid, u, rhs, f_bar, out);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply_viscous_cn_into_ws(
        &self, u: &[f64], dt: f64, nu: f64, out: &mut [f64],
        s1: &mut [f64], s2: &mut [f64], s3: &mut [f64], sws: &mut SpectralWorkspace,
    ) {
        if nu <= 0.0 { out.copy_from_slice(u); return; }
        let (nv, half, inv_s, ih2, h12) = (self.grid.num_vertices(), 0.5 * dt * nu, self.inv_scale, self.ih2, self.hmin2_12);
        let mult = |i: usize, j: usize, k: usize| {
            let lc = self.sx[i] * ih2[0] + self.sy[j] * ih2[1] + self.sz[k] * ih2[2];
            let l4 = lc + h12 * lc * lc;
            inv_s * (1.0 - half * l4) / (1.0 + half * l4)
        };
        let n_half = self.grid.nx * self.grid.ny * self.nz_h;
        if (4096..=262_144).contains(&nv) && s1.len() >= 4 * n_half && s2.len() >= 4 * n_half && s3.len() >= 4 * n_half {
            let (o0, o12) = out.split_at_mut(nv);
            let (o1, o2) = o12.split_at_mut(nv);
            let (sp0, xb0) = s1[..4 * n_half].as_chunks_mut::<2>().0.split_at_mut(n_half);
            let (sp1, xb1) = s2[..4 * n_half].as_chunks_mut::<2>().0.split_at_mut(n_half);
            let (sp2, xb2) = s3[..4 * n_half].as_chunks_mut::<2>().0.split_at_mut(n_half);
            let inner_par = nv >= 16384;
            rayon::join(
                || { self.fwd_zy(&u[0..nv], sp0, inner_par); self.mid_x_inv_zy(sp0, xb0, o0, inner_par, mult); },
                || rayon::join(
                    || { self.fwd_zy(&u[nv..2 * nv], sp1, inner_par); self.mid_x_inv_zy(sp1, xb1, o1, inner_par, mult); },
                    || { self.fwd_zy(&u[2 * nv..3 * nv], sp2, inner_par); self.mid_x_inv_zy(sp2, xb2, o2, inner_par, mult); },
                ),
            );
        } else {
            let (spec, x_buf) = sws.alias(s1, n_half);
            let par = nv >= 16384;
            for a in 0..3 { self.fwd_zy(&u[a * nv..(a + 1) * nv], spec, par); self.mid_x_inv_zy(spec, x_buf, &mut out[a * nv..(a + 1) * nv], par, mult); }
        }
    }

    pub fn solve_coulomb_vector_poisson_ws(&self, rhs_3d: &[f64], psi_out: &mut [f64], scratch: &mut [f64], sws: &mut SpectralWorkspace) {
        let (nv, inv_s, ih2, par) = (self.grid.num_vertices(), self.inv_scale, self.ih2, self.grid.num_vertices() >= 16384);
        let (spec, x_buf) = sws.alias(scratch, self.grid.nx * self.grid.ny * self.nz_h);
        for a in 0..3 {
            self.fwd_zy(&rhs_3d[a * nv..(a + 1) * nv], spec, par);
            self.mid_x_inv_zy(spec, x_buf, &mut psi_out[a * nv..(a + 1) * nv], par, |i, j, k| {
                let lc = self.sx[i] * ih2[0] + self.sy[j] * ih2[1] + self.sz[k] * ih2[2];
                if (i == 0 && j == 0 && k == 0) || lc <= 1e-30 { 0.0 } else { inv_s / lc }
            });
        }
    }

    pub fn filter_high_k_band(&self, u: &mut [f64], k_c: usize, atten: f64) {
        if atten > 1e-12 { self.filter_high_k_band_ws(u, k_c, atten, &mut vec![0.0; u.len()], &mut SpectralWorkspace::new(self.grid)); }
    }

    pub fn filter_high_k_band_ws(&self, u: &mut [f64], k_c: usize, atten: f64, scratch: &mut [f64], sws: &mut SpectralWorkspace) {
        if atten <= 1e-12 { return; }
        let (nv, keep, inv_s, kc_thr) = (self.grid.num_vertices(), 1.0 - atten.clamp(0.0, 0.5), self.inv_scale, (k_c as f64 + 0.5).powi(2));
        let (spec, x_buf) = sws.alias(scratch, self.grid.nx * self.grid.ny * self.nz_h);
        let par = nv >= 16384;
        for a in 0..3 {
            let ua = &mut u[a * nv..(a + 1) * nv];
            self.fwd_zy(ua, spec, par);
            self.mid_x_inv_zy(spec, x_buf, ua, par, |i, j, k| {
                if (self.k2_x[i] + self.k2_y[j] + self.k2_z[k]) as f64 >= kc_thr { inv_s * keep } else { inv_s }
            });
        }
    }
}
