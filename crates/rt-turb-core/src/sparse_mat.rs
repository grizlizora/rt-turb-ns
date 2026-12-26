//! Deterministic sorted-row `SparseMat` builder (re-exporting flat `CsrMat` for SpGEMM/matvec).

use std::collections::BTreeMap;

pub use crate::csr_mat::CsrMat;

/// Deterministic sorted-row sparse matrix (used by topology setup / exact small tests).
#[derive(Debug, Clone)]
pub struct SparseMat {
    pub nrows: usize,
    pub ncols: usize,
    pub rows: Vec<BTreeMap<usize, f64>>,
}

impl SparseMat {
    pub fn zeros(nrows: usize, ncols: usize) -> Self {
        Self { nrows, ncols, rows: vec![BTreeMap::new(); nrows] }
    }

    pub fn add_entry(&mut self, r: usize, c: usize, val: f64) {
        if val == 0.0 { return; }
        let e = self.rows[r].entry(c).or_insert(0.0);
        *e += val;
        if e.abs() < 1e-15 { self.rows[r].remove(&c); }
    }

    pub fn to_csr(&self) -> CsrMat {
        let nnz: usize = self.rows.iter().map(BTreeMap::len).sum();
        let (mut row_ptr, mut col_idx, mut vals) =
            (Vec::with_capacity(self.nrows + 1), Vec::with_capacity(nnz), Vec::with_capacity(nnz));
        row_ptr.push(0);
        for row in &self.rows {
            for (&c, &v) in row { col_idx.push(c); vals.push(v); }
            row_ptr.push(col_idx.len());
        }
        CsrMat { nrows: self.nrows, ncols: self.ncols, row_ptr, col_idx, vals }
    }

    pub fn matvec(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.ncols);
        let mut y = vec![0.0; self.nrows];
        for (r, row) in self.rows.iter().enumerate() {
            let mut acc = 0.0;
            for (&c, &v) in row { acc += v * x[c]; }
            y[r] = acc;
        }
        y
    }

    pub fn transpose(&self) -> Self {
        let mut t = Self::zeros(self.ncols, self.nrows);
        for (r, row) in self.rows.iter().enumerate() {
            for (&c, &v) in row { t.add_entry(c, r, v); }
        }
        t
    }

    pub fn matmul(&self, rhs: &Self) -> Self {
        assert_eq!(self.ncols, rhs.nrows);
        let mut out = Self::zeros(self.nrows, rhs.ncols);
        for (r, row) in self.rows.iter().enumerate() {
            for (&k, &va) in row {
                for (&c, &vb) in &rhs.rows[k] { out.add_entry(r, c, va * vb); }
            }
        }
        out
    }

    pub fn max_abs(&self) -> f64 {
        self.rows.iter().flat_map(|r| r.values()).fold(0.0_f64, |m, &v| m.max(v.abs()))
    }

    pub fn symmetry_error(&self) -> f64 {
        assert_eq!(self.nrows, self.ncols);
        let mut err = 0.0_f64;
        for (r, row) in self.rows.iter().enumerate() {
            for (&c, &v) in row {
                let vt = self.rows[c].get(&r).copied().unwrap_or(0.0);
                err = err.max((v - vt).abs());
            }
        }
        err
    }

    pub fn diff_max_abs(&self, other: &Self) -> f64 {
        assert_eq!((self.nrows, self.ncols), (other.nrows, other.ncols));
        let mut err = 0.0_f64;
        for r in 0..self.nrows {
            for (&c, &v) in &self.rows[r] {
                let bv = other.rows[r].get(&c).copied().unwrap_or(0.0);
                err = err.max((v - bv).abs());
            }
            for (&c, &v) in &other.rows[r] {
                if !self.rows[r].contains_key(&c) { err = err.max(v.abs()); }
            }
        }
        err
    }
}
