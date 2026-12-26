//! Compact `CsrMatF32`, exact dense gauge-pinned Cholesky coarse solver, & zero-mean helpers.

use crate::sparse_mat::{CsrMat, SparseMat};

/// Compact f32 CSR matrix for low-bandwidth FP32 AMG V-cycle preconditioner inside FP64 PCG.
#[derive(Clone)]
pub struct CsrMatF32 {
    pub nrows: usize,
    pub row_ptr: Vec<usize>,
    pub col_idx: Vec<usize>,
    pub vals: Vec<f32>,
}

impl CsrMatF32 {
    pub fn from_csr(a: &CsrMat) -> Self {
        Self {
            nrows: a.nrows,
            row_ptr: a.row_ptr.clone(),
            col_idx: a.col_idx.clone(),
            vals: a.vals.iter().map(|&v| v as f32).collect(),
        }
    }

    #[inline]
    pub fn matvec_into(&self, x: &[f32], out: &mut [f32]) {
        for (i, oi) in out.iter_mut().enumerate().take(self.nrows) {
            let mut s = 0.0_f32;
            for idx in self.row_ptr[i]..self.row_ptr[i + 1] { s += self.vals[idx] * x[self.col_idx[idx]]; }
            *oi = s;
        }
    }
}

/// Factor the (n-1)x(n-1) SPD gauge-pinned block of a periodic graph Laplacian directly from `CsrMat`.
pub fn factor_gauge_pinned_cholesky_csr(a: &CsrMat) -> Option<Vec<f64>> {
    let n = a.nrows;
    if n <= 1 { return None; }
    let m = n - 1;
    let mut dense = vec![0.0; m * m];
    for i in 0..m {
        for idx in a.row_ptr[i]..a.row_ptr[i + 1] {
            let j = a.col_idx[idx];
            if j < m { dense[i * m + j] = a.vals[idx]; }
        }
    }
    let mut l = vec![0.0; m * m];
    for i in 0..m {
        for j in 0..=i {
            let mut sum = dense[i * m + j];
            for k in 0..j { sum -= l[i * m + k] * l[j * m + k]; }
            if i == j {
                if !sum.is_finite() || sum <= 1e-18 { return None; }
                l[i * m + j] = sum.sqrt();
            } else {
                l[i * m + j] = sum / l[j * m + j];
            }
        }
    }
    Some(l)
}

pub fn factor_gauge_pinned_cholesky(a: &SparseMat) -> Option<Vec<f64>> {
    factor_gauge_pinned_cholesky_csr(&a.to_csr())
}

/// Zero-allocation exact zero-mean Cholesky solve using caller-provided scratch buffers.
pub fn solve_gauge_pinned_cholesky_ws(l: &[f64], b: &mut [f64], y: &mut [f64], x: &mut [f64]) {
    let m = b.len() - 1;
    zero_mean_in_place(b);
    for i in 0..m {
        let mut s = b[i];
        for k in 0..i { s -= l[i * m + k] * y[k]; }
        y[i] = s / l[i * m + i];
    }
    x[m] = 0.0;
    for i in (0..m).rev() {
        let mut s = y[i];
        for k in (i + 1)..m { s -= l[k * m + i] * x[k]; }
        x[i] = s / l[i * m + i];
    }
    zero_mean_in_place(x);
}

pub fn solve_gauge_pinned_cholesky(l: &[f64], b: &[f64]) -> Vec<f64> {
    let (mut b0, mut y, mut x) = (b.to_vec(), vec![0.0; b.len() - 1], vec![0.0; b.len()]);
    solve_gauge_pinned_cholesky_ws(l, &mut b0, &mut y, &mut x);
    x
}

pub fn zero_mean(mut v: Vec<f64>) -> Vec<f64> { zero_mean_in_place(&mut v); v }

#[inline]
pub fn zero_mean_in_place(v: &mut [f64]) {
    let m = v.iter().sum::<f64>() / v.len().max(1) as f64;
    for x in v.iter_mut() { *x -= m; }
}
