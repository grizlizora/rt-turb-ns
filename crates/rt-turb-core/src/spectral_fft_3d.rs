//! Zero-extra-memory 3D R2C FFT pass engine (`SpectralWorkspace` + `fft3d_fwd_zy` / `fft3d_mid_x_inv_zy`).

use crate::fft_1d::{cscale, FftPlan1D, C64};
use crate::GridShape;
use rayon::prelude::*;

/// Zero-extra-memory FFT workspace: empty (`0 B`) on all even `nz >= 4` via safe scratch aliasing;
/// lazily allocates fallback storage ONLY for odd/`nz < 4` grids.
#[derive(Clone, Default)]
pub struct SpectralWorkspace {
    fallback: Vec<C64>,
}

impl SpectralWorkspace {
    pub fn new(_g: GridShape) -> Self { Self { fallback: Vec::new() } }
    pub fn heap_bytes(&self) -> usize { self.fallback.capacity() * std::mem::size_of::<C64>() }

    #[inline]
    pub(crate) fn alias<'a>(&'a mut self, scratch: &'a mut [f64], n_half: usize) -> (&'a mut [C64], &'a mut [C64]) {
        if scratch.len() >= 4 * n_half {
            let (chunks, _) = scratch[..4 * n_half].as_chunks_mut::<2>();
            chunks.split_at_mut(n_half)
        } else {
            if self.fallback.len() < 2 * n_half { self.fallback.resize(2 * n_half, [0.0, 0.0]); }
            self.fallback[..2 * n_half].split_at_mut(n_half)
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn fft3d_fwd_zy(
    grid: GridShape, nz_h: usize, r2c_even: bool, plan_y: &FftPlan1D, plan_z: &FftPlan1D,
    tw_r2c: &[C64], inp: &[f64], spec: &mut [C64], par: bool,
) {
    let (nx, ny, nz) = (grid.nx, grid.ny, grid.nz);
    let max_n = nx.max(ny).max(nz);
    let run_i = |i: usize, slab: &mut [C64], ln: &mut [C64], sc: &mut [C64]| {
        let r_off = i * ny * nz;
        for j in 0..ny { plan_z.r2c(&inp[r_off + j * nz..r_off + (j + 1) * nz], &mut slab[j * nz_h..(j + 1) * nz_h], ln, sc, tw_r2c, r2c_even); }
        for k in 0..nz_h {
            for j in 0..ny { ln[j] = slab[j * nz_h + k]; }
            plan_y.exec(&mut ln[..ny], false, sc);
            for j in 0..ny { slab[j * nz_h + k] = ln[j]; }
        }
    };
    if par {
        let init = || if max_n <= 256 { (Vec::new(), Vec::new(), [[0.0; 2]; 256], [[0.0; 2]; 256]) }
            else { (vec![[0.0; 2]; max_n], vec![[0.0; 2]; max_n], [[0.0; 2]; 256], [[0.0; 2]; 256]) };
        spec.par_chunks_mut(ny * nz_h).with_min_len(4).enumerate().for_each_init(init, |(dl, ds, sl, ss), (i, slab)| {
            let (ln, sc) = if max_n <= 256 { (&mut sl[..max_n], &mut ss[..max_n]) } else { (&mut dl[..], &mut ds[..]) };
            run_i(i, slab, ln, sc);
        });
    } else {
        let (mut dl, mut ds, mut sl, mut ss) = if max_n <= 64 { (Vec::new(), Vec::new(), [[0.0; 2]; 64], [[0.0; 2]; 64]) }
            else { (vec![[0.0; 2]; max_n], vec![[0.0; 2]; max_n], [[0.0; 2]; 64], [[0.0; 2]; 64]) };
        let (ln, sc) = if max_n <= 64 { (&mut sl[..max_n], &mut ss[..max_n]) } else { (&mut dl[..], &mut ds[..]) };
        for i in 0..nx { run_i(i, &mut spec[i * ny * nz_h..(i + 1) * ny * nz_h], ln, sc); }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn fft3d_mid_x_inv_zy<F>(
    grid: GridShape, nz_h: usize, r2c_even: bool, plan_x: &FftPlan1D, plan_y: &FftPlan1D,
    plan_z: &FftPlan1D, tw_r2c: &[C64], spec: &mut [C64], x_buf: &mut [C64], out: &mut [f64], par: bool, mult: F,
) where F: Fn(usize, usize, usize) -> f64 + Sync {
    let (nx, ny, nz) = (grid.nx, grid.ny, grid.nz);
    let max_n = nx.max(ny).max(nz);
    if par {
        let init = || if max_n <= 256 { (Vec::new(), Vec::new(), [[0.0; 2]; 256], [[0.0; 2]; 256]) }
            else { (vec![[0.0; 2]; max_n], vec![[0.0; 2]; max_n], [[0.0; 2]; 256], [[0.0; 2]; 256]) };
        let spec_ref: &[C64] = spec;
        x_buf.par_chunks_mut(nx * nz_h).with_min_len(4).enumerate().for_each_init(init, |(dl, ds, sl, ss), (j, x_slab)| {
            let (ln, sc) = if max_n <= 256 { (&mut sl[..max_n], &mut ss[..max_n]) } else { (&mut dl[..], &mut ds[..]) };
            for k in 0..nz_h {
                for i in 0..nx { ln[i] = spec_ref[(i * ny + j) * nz_h + k]; }
                plan_x.exec(&mut ln[..nx], false, sc);
                for (i, slot) in ln.iter_mut().enumerate().take(nx) { *slot = cscale(*slot, mult(i, j, k)); }
                plan_x.exec(&mut ln[..nx], true, sc);
                for i in 0..nx { x_slab[i * nz_h + k] = ln[i]; }
            }
        });
        let x_ref: &[C64] = x_buf;
        out.par_chunks_mut(ny * nz).zip(spec.par_chunks_mut(ny * nz_h)).with_min_len(4).enumerate().for_each_init(init, |(dl, ds, sl, ss), (i, (os, s_slab))| {
            let (ln, sc) = if max_n <= 256 { (&mut sl[..max_n], &mut ss[..max_n]) } else { (&mut dl[..], &mut ds[..]) };
            for k in 0..nz_h {
                for j in 0..ny { ln[j] = x_ref[(j * nx + i) * nz_h + k]; }
                plan_y.exec(&mut ln[..ny], true, sc);
                for j in 0..ny { s_slab[j * nz_h + k] = ln[j]; }
            }
            for j in 0..ny { plan_z.c2r(&s_slab[j * nz_h..(j + 1) * nz_h], &mut os[j * nz..(j + 1) * nz], ln, sc, tw_r2c, r2c_even); }
        });
    } else {
        let (mut dl, mut ds, mut sl, mut ss) = if max_n <= 64 { (Vec::new(), Vec::new(), [[0.0; 2]; 64], [[0.0; 2]; 64]) }
            else { (vec![[0.0; 2]; max_n], vec![[0.0; 2]; max_n], [[0.0; 2]; 64], [[0.0; 2]; 64]) };
        let (ln, sc) = if max_n <= 64 { (&mut sl[..max_n], &mut ss[..max_n]) } else { (&mut dl[..], &mut ds[..]) };
        for j in 0..ny {
            let x_slab = &mut x_buf[j * nx * nz_h..(j + 1) * nx * nz_h];
            for k in 0..nz_h {
                for i in 0..nx { ln[i] = spec[(i * ny + j) * nz_h + k]; }
                plan_x.exec(&mut ln[..nx], false, sc);
                for (i, slot) in ln.iter_mut().enumerate().take(nx) { *slot = cscale(*slot, mult(i, j, k)); }
                plan_x.exec(&mut ln[..nx], true, sc);
                for i in 0..nx { x_slab[i * nz_h + k] = ln[i]; }
            }
        }
        for i in 0..nx {
            let (o_slab, s_slab) = (&mut out[i * ny * nz..(i + 1) * ny * nz], &mut spec[i * ny * nz_h..(i + 1) * ny * nz_h]);
            for k in 0..nz_h {
                for j in 0..ny { ln[j] = x_buf[(j * nx + i) * nz_h + k]; }
                plan_y.exec(&mut ln[..ny], true, sc);
                for j in 0..ny { s_slab[j * nz_h + k] = ln[j]; }
            }
            for j in 0..ny { plan_z.c2r(&s_slab[j * nz_h..(j + 1) * nz_h], &mut o_slab[j * nz..(j + 1) * nz], ln, sc, tw_r2c, r2c_even); }
        }
    }
}
