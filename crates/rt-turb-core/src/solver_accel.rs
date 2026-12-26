//! Compact `AndersonAccel` AA(3) (`g_hist` in `f64`, scaled `f_hist` in `f32`,
//! `f_curr` aliased into caller scratch, `36 B/DOF`, `with_min_len(4)` parallel Gram + update).

use crate::{max_abs_finite, GridShape};
use rayon::prelude::*;

pub use crate::accel_subspace::{eisenstat_walker_tol, FischerSubspace, KolafaAspcPredictor};

fn solve_stack_4(mut a: [f64; 16], mut b: [f64; 4], m: usize) -> [f64; 4] {
    for k in 0..m {
        let mut piv = k;
        for r in (k + 1)..m { if a[r * 4 + k].abs() > a[piv * 4 + k].abs() { piv = r; } }
        if piv != k {
            for c in k..m { a.swap(k * 4 + c, piv * 4 + c); }
            b.swap(k, piv);
        }
        let d = a[k * 4 + k];
        if d.abs() < 1e-18 { return [0.0; 4]; }
        for r in (k + 1)..m {
            let f = a[r * 4 + k] / d;
            for c in (k + 1)..m { a[r * 4 + c] -= f * a[k * 4 + c]; }
            b[r] -= f * b[k];
        }
    }
    let mut x = [0.0; 4];
    for r in (0..m).rev() {
        let mut s = b[r];
        for c in (r + 1)..m { s -= a[r * 4 + c] * x[c]; }
        x[r] = s / a[r * 4 + r];
    }
    x
}

/// Compact ring-buffer Anderson Acceleration `AA(3)`: `g_hist` in `f64`, scaled `f_hist` in `f32`.
#[derive(Clone)]
pub struct AndersonAccel {
    g_hist: [Vec<f64>; 3],
    f_hist: [Vec<f32>; 3],
    f_scale: [f64; 3],
    head: usize,
    len: usize,
}

impl AndersonAccel {
    pub fn new_prealloc(n_edges: usize) -> Self {
        Self {
            g_hist: [vec![0.0; n_edges], vec![0.0; n_edges], vec![0.0; n_edges]],
            f_hist: [vec![0.0; n_edges], vec![0.0; n_edges], vec![0.0; n_edges]],
            f_scale: [1.0; 3], head: 0, len: 0,
        }
    }

    pub fn heap_bytes(&self) -> usize {
        (self.g_hist[0].capacity() + self.g_hist[1].capacity() + self.g_hist[2].capacity()) * 8
            + (self.f_hist[0].capacity() + self.f_hist[1].capacity() + self.f_hist[2].capacity()) * 4
    }

    pub fn reset(&mut self) { self.head = 0; self.len = 0; }

    /// Zero-alloc AA(3) step using caller's `f_curr` scratch (`with_min_len(4)` parallel Gram + update).
    pub fn step(&mut self, grid: GridShape, x_curr: &[f64], g_curr: &[f64], f_curr: &mut [f64], out: &mut [f64]) {
        let (nv, n, stride) = (grid.num_vertices(), x_curr.len(), grid.ny * grid.nz);
        if nv >= 16384 {
            f_curr.par_chunks_mut(stride).with_min_len(4).enumerate().for_each(|(c, fc_s)| {
                let off = c * stride;
                for t in 0..stride { fc_s[t] = g_curr[off + t] - x_curr[off + t]; }
            });
        } else {
            for ((fc, &gc), &xc) in f_curr.iter_mut().zip(g_curr).zip(x_curr) { *fc = gc - xc; }
        }
        if self.len == 0 {
            out.copy_from_slice(g_curr);
        } else {
            let m = self.len;
            let idx = [(self.head + 3 - m) % 3, (self.head + 3 - m + 1) % 3, (self.head + 3 - m + 2) % 3];
            let f_refs = [&self.f_hist[idx[0]], &self.f_hist[idx[1]], &self.f_hist[idx[2]]];
            let f_sc = [self.f_scale[idx[0]], self.f_scale[idx[1]], self.f_scale[idx[2]]];
            let g_refs = [&self.g_hist[idx[0]], &self.g_hist[idx[1]], &self.g_hist[idx[2]]];
            let fc: &[f64] = f_curr;
            let slab_gram = |i: usize| -> ([f64; 16], [f64; 4]) {
                let (mut gr, mut rh) = ([0.0; 16], [0.0; 4]);
                for comp in 0..3 {
                    let off = comp * nv + i * stride;
                    for t in 0..stride {
                        let (k, mut df) = (off + t, [0.0; 3]);
                        let fck = fc[k];
                        for r in 0..m { df[r] = fck - (f_refs[r][k] as f64) * f_sc[r]; rh[r] += df[r] * fck; }
                        for r in 0..m { for c in r..m { gr[r * 4 + c] += df[r] * df[c]; } }
                    }
                }
                (gr, rh)
            };
            let slabs: Vec<([f64; 16], [f64; 4])> = if nv >= 16384 {
                (0..grid.nx).into_par_iter().with_min_len(4).map(slab_gram).collect()
            } else { (0..grid.nx).map(slab_gram).collect() };
            let (mut gram, mut rhs) = ([0.0; 16], [0.0; 4]);
            for (gr, rh) in slabs { for r in 0..m { rhs[r] += rh[r]; for c in r..m { gram[r * 4 + c] += gr[r * 4 + c]; } } }
            for r in 0..m { gram[r * 4 + r] += 1e-14; for c in (r + 1)..m { gram[c * 4 + r] = gram[r * 4 + c]; } }
            let gamma = solve_stack_4(gram, rhs, m);
            if gamma[..m].iter().all(|v| v.is_finite() && v.abs() < 10.0) {
                let w0 = 1.0 - gamma[..m].iter().sum::<f64>();
                if nv >= 16384 {
                    out.par_chunks_mut(stride).with_min_len(4).enumerate().for_each(|(c, o_s)| {
                        let off = c * stride;
                        for (t, dst) in o_s.iter_mut().enumerate().take(stride) {
                            let mut v = w0 * g_curr[off + t];
                            for j in 0..m { v += gamma[j] * g_refs[j][off + t]; }
                            *dst = v;
                        }
                    });
                } else {
                    for (i, dst) in out.iter_mut().enumerate().take(n) {
                        let mut v = w0 * g_curr[i];
                        for j in 0..m { v += gamma[j] * g_refs[j][i]; }
                        *dst = v;
                    }
                }
            } else { out.copy_from_slice(g_curr); }
        }
        self.g_hist[self.head].copy_from_slice(g_curr);
        let sc = max_abs_finite(f_curr).max(1e-30);
        let inv_sc = 1.0 / sc;
        self.f_scale[self.head] = sc;
        for (dst, &v) in self.f_hist[self.head].iter_mut().zip(f_curr.iter()) { *dst = (v * inv_sc) as f32; }
        self.head = (self.head + 1) % 3;
        if self.len < 3 { self.len += 1; }
    }
}
