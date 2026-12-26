//! Compact flat CSR matrix with O(n+nnz) transpose, zero-alloc `matvec_into`, & Gustavson SpGEMM.

/// Compact CSR matrix for fast allocation-free matvec & Gustavson SpGEMM.
#[derive(Debug, Clone)]
pub struct CsrMat {
    pub nrows: usize,
    pub ncols: usize,
    pub row_ptr: Vec<usize>,
    pub col_idx: Vec<usize>,
    pub vals: Vec<f64>,
}

impl CsrMat {
    #[inline]
    pub fn matvec_into(&self, x: &[f64], y: &mut [f64]) {
        for (r, yr) in y.iter_mut().enumerate().take(self.nrows) {
            let mut acc = 0.0;
            for idx in self.row_ptr[r]..self.row_ptr[r + 1] {
                acc += self.vals[idx] * x[self.col_idx[idx]];
            }
            *yr = acc;
        }
    }

    pub fn matvec(&self, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; self.nrows];
        self.matvec_into(x, &mut y);
        y
    }

    /// O(n + nnz) deterministic CSR transpose via counting sort (preserves sorted col order).
    pub fn transpose(&self) -> Self {
        let nnz = self.vals.len();
        let mut row_ptr = vec![0usize; self.ncols + 1];
        for &c in &self.col_idx { row_ptr[c + 1] += 1; }
        for c in 0..self.ncols { row_ptr[c + 1] += row_ptr[c]; }
        let mut next = row_ptr[..self.ncols].to_vec();
        let (mut col_idx, mut vals) = (vec![0usize; nnz], vec![0.0_f64; nnz]);
        for r in 0..self.nrows {
            for idx in self.row_ptr[r]..self.row_ptr[r + 1] {
                let c = self.col_idx[idx];
                let dst = next[c];
                col_idx[dst] = r;
                vals[dst] = self.vals[idx];
                next[c] += 1;
            }
        }
        Self { nrows: self.ncols, ncols: self.nrows, row_ptr, col_idx, vals }
    }

    /// Deterministic Gustavson CSR SpGEMM `C = A * B` (0 BTreeMaps, sorted columns per row).
    pub fn matmul(&self, rhs: &Self) -> Self {
        assert_eq!(self.ncols, rhs.nrows);
        let (nr, nc) = (self.nrows, rhs.ncols);
        let mut marker = vec![usize::MAX; nc];
        let mut accum = vec![0.0_f64; nc];
        let mut row_cols: Vec<usize> = Vec::with_capacity(64);
        let mut row_ptr = Vec::with_capacity(nr + 1);
        let mut col_idx = Vec::with_capacity(self.vals.len() * 2);
        let mut vals = Vec::with_capacity(self.vals.len() * 2);
        row_ptr.push(0);
        for r in 0..nr {
            row_cols.clear();
            for idx_a in self.row_ptr[r]..self.row_ptr[r + 1] {
                let (k, va) = (self.col_idx[idx_a], self.vals[idx_a]);
                for idx_b in rhs.row_ptr[k]..rhs.row_ptr[k + 1] {
                    let c = rhs.col_idx[idx_b];
                    if marker[c] != r {
                        marker[c] = r;
                        accum[c] = va * rhs.vals[idx_b];
                        row_cols.push(c);
                    } else {
                        accum[c] += va * rhs.vals[idx_b];
                    }
                }
            }
            row_cols.sort_unstable();
            for &c in &row_cols {
                let v = accum[c];
                if v.abs() >= 1e-15 { col_idx.push(c); vals.push(v); }
            }
            row_ptr.push(col_idx.len());
        }
        Self { nrows: nr, ncols: nc, row_ptr, col_idx, vals }
    }

    /// Return diagonal entry `(r, r)` (binary search on sorted row).
    #[inline]
    pub fn diag(&self, r: usize) -> f64 {
        let cols = &self.col_idx[self.row_ptr[r]..self.row_ptr[r + 1]];
        match cols.binary_search(&r) {
            Ok(pos) => self.vals[self.row_ptr[r] + pos],
            Err(_) => 0.0,
        }
    }
}
