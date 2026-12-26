//! Zero-BTreeMap strength-filtered SA-AMG prolongation `P_s = (I - 0.5 D^-1 A_strong) P_tent`
//! and symmetric f32 CSR Gauss-Seidel smoother (re-exporting Cholesky & `CsrMatF32`).

use crate::sparse_mat::CsrMat;

pub use crate::amg_cholesky::{
    factor_gauge_pinned_cholesky, factor_gauge_pinned_cholesky_csr, solve_gauge_pinned_cholesky,
    solve_gauge_pinned_cholesky_ws, zero_mean, zero_mean_in_place, CsrMatF32,
};

/// Zero-BTreeMap strength-filtered SA-AMG prolongator `P_s = (I - 0.5 D^-1 A_strong) P_tent` in CSR.
/// Drops weak couplings (`-a_ij < 0.25 * max_k(-a_ik)`) and lumps them onto diagonal (`A_strong * 1 == 0`).
pub fn build_filtered_sa_prolongation_csr(a: &CsrMat) -> CsrMat {
    let n = a.nrows;
    let mut agg = vec![usize::MAX; n];
    let mut n_agg = 0usize;
    for i in 0..n {
        if agg[i] != usize::MAX { continue; }
        let (mut best_nb, mut best_w) = (usize::MAX, 0.0_f64);
        for idx in a.row_ptr[i]..a.row_ptr[i + 1] {
            let (j, v) = (a.col_idx[idx], a.vals[idx]);
            if j != i && agg[j] == usize::MAX && (-v) > best_w { best_w = -v; best_nb = j; }
        }
        agg[i] = n_agg;
        if best_nb != usize::MAX { agg[best_nb] = n_agg; }
        n_agg += 1;
    }
    let p_tent = CsrMat {
        nrows: n, ncols: n_agg,
        row_ptr: (0..=n).collect(), col_idx: agg, vals: vec![1.0; n],
    };
    let (mut s_rp, mut s_ci, mut s_va) = (Vec::with_capacity(n + 1), Vec::with_capacity(a.vals.len()), Vec::with_capacity(a.vals.len()));
    s_rp.push(0);
    for i in 0..n {
        let mut max_off = 0.0_f64;
        for idx in a.row_ptr[i]..a.row_ptr[i + 1] {
            if a.col_idx[idx] != i { max_off = max_off.max(-a.vals[idx]); }
        }
        let thresh = 0.25 * max_off;
        let (mut dropped_sum, mut diag_pos) = (0.0, usize::MAX);
        for idx in a.row_ptr[i]..a.row_ptr[i + 1] {
            let (j, v) = (a.col_idx[idx], a.vals[idx]);
            if j == i { diag_pos = s_va.len(); s_ci.push(i); s_va.push(v); }
            else if (-v) >= thresh { s_ci.push(j); s_va.push(v); }
            else { dropped_sum += v; }
        }
        if diag_pos != usize::MAX { s_va[diag_pos] += dropped_sum; }
        s_rp.push(s_ci.len());
    }
    let a_strong = CsrMat { nrows: n, ncols: n, row_ptr: s_rp, col_idx: s_ci, vals: s_va };
    let ap = a_strong.matmul(&p_tent);
    let (mut rp, mut ci, mut va) = (Vec::with_capacity(n + 1), Vec::with_capacity(ap.vals.len() + n), Vec::with_capacity(ap.vals.len() + n));
    rp.push(0);
    for i in 0..n {
        let (d_inv, g_i, mut inserted_g) = (0.5 / a_strong.diag(i).max(1e-14), p_tent.col_idx[i], false);
        for idx in ap.row_ptr[i]..ap.row_ptr[i + 1] {
            let (c, v) = (ap.col_idx[idx], -d_inv * ap.vals[idx]);
            if !inserted_g && c > g_i { ci.push(g_i); va.push(1.0); inserted_g = true; }
            if c == g_i {
                let tot = 1.0 + v;
                if tot.abs() >= 1e-15 { ci.push(c); va.push(tot); }
                inserted_g = true;
            } else if v.abs() >= 1e-15 { ci.push(c); va.push(v); }
        }
        if !inserted_g { ci.push(g_i); va.push(1.0); }
        rp.push(ci.len());
    }
    CsrMat { nrows: n, ncols: n_agg, row_ptr: rp, col_idx: ci, vals: va }
}

pub fn smooth_sym_gs_f32(a: &CsrMatF32, diag_inv: &[f32], b: &[f32], x: &mut [f32], sweeps: usize) {
    let n = b.len();
    for _ in 0..sweeps {
        for i in 0..n {
            let mut sum = b[i];
            for idx in a.row_ptr[i]..a.row_ptr[i + 1] {
                let j = a.col_idx[idx];
                if j != i { sum -= a.vals[idx] * x[j]; }
            }
            x[i] = sum * diag_inv[i];
        }
        for i in (0..n).rev() {
            let mut sum = b[i];
            for idx in a.row_ptr[i]..a.row_ptr[i + 1] {
                let j = a.col_idx[idx];
                if j != i { sum -= a.vals[idx] * x[j]; }
            }
            x[i] = sum * diag_inv[i];
        }
    }
}
