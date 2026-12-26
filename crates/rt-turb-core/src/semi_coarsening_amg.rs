//! Dual-mode Semi-Coarsening AMG (`Geometric` matrix-free <0.1 ms setup +
//! `Algebraic` Gustavson CSR SpGEMM for variable `star1(x)`) with FP32 V-cycles inside FP64 PCG.

use crate::amg_coarse::{
    build_filtered_sa_prolongation_csr, factor_gauge_pinned_cholesky_csr, zero_mean,
    zero_mean_in_place, CsrMatF32,
};
use crate::amg_workspace::{alg_v_cycle, dot, AlgLevel, AmgHierarchy};
use crate::geom_amg::GeomHierarchy;
use crate::sparse_mat::{CsrMat, SparseMat};
use crate::GridShape;

pub use crate::amg_workspace::{assemble_variable_laplacian_csr, AmgWorkspace};

pub struct SemiCoarseningAmg {
    hier: AmgHierarchy,
}

impl SemiCoarseningAmg {
    /// Algebraic SA-AMG from arbitrary `SparseMat` (zero BTreeMaps via Gustavson CSR).
    pub fn build(a0: SparseMat, max_levels: usize) -> Self { Self::build_algebraic_csr(a0.to_csr(), max_levels) }

    /// Matrix-free Geometric Semi-Coarsening AMG on structured periodic grids (< 0.1 ms setup!).
    pub fn build_structured(grid: GridShape, weights: [f64; 3], max_levels: usize) -> Self {
        Self { hier: AmgHierarchy::Geometric(GeomHierarchy::build(grid, weights, max_levels.max(12))) }
    }

    /// Direct 1-pass CSR variable-metric SA-AMG for spatially varying `star1(x)`.
    pub fn build_variable(grid: GridShape, star1: &[f64], max_levels: usize) -> Self {
        Self::build_algebraic_csr(assemble_variable_laplacian_csr(grid, star1), max_levels)
    }

    fn build_algebraic_csr(mut cur: CsrMat, max_levels: usize) -> Self {
        let mut levels = Vec::new();
        for lvl in 0..max_levels.max(1) {
            let n = cur.nrows;
            let diag_inv_f32: Vec<f32> = (0..n).map(|i| (1.0 / cur.diag(i).max(1e-14)) as f32).collect();
            let a_f32 = CsrMatF32::from_csr(&cur);
            if lvl + 1 == max_levels.max(1) || n <= 16 {
                let chol = if n <= 64 { factor_gauge_pinned_cholesky_csr(&cur) } else { None };
                levels.push(AlgLevel { a_f64: cur, a_f32, diag_inv_f32, p_f32: None, r_f32: None, coarse_chol: chol });
                break;
            }
            let p = build_filtered_sa_prolongation_csr(&cur);
            if p.ncols >= n || p.ncols == 0 {
                let chol = if n <= 64 { factor_gauge_pinned_cholesky_csr(&cur) } else { None };
                levels.push(AlgLevel { a_f64: cur, a_f32, diag_inv_f32, p_f32: None, r_f32: None, coarse_chol: chol });
                break;
            }
            let r = p.transpose();
            let next_a = r.matmul(&cur.matmul(&p));
            levels.push(AlgLevel {
                a_f64: cur, a_f32, diag_inv_f32,
                p_f32: Some(CsrMatF32::from_csr(&p)), r_f32: Some(CsrMatF32::from_csr(&r)), coarse_chol: None,
            });
            cur = next_a;
        }
        Self { hier: AmgHierarchy::Algebraic(levels) }
    }

    pub fn make_workspace(&self) -> AmgWorkspace {
        let sizes: Vec<usize> = match &self.hier {
            AmgHierarchy::Geometric(g) => g.level_sizes(),
            AmgHierarchy::Algebraic(ls) => ls.iter().map(|lv| lv.a_f64.nrows).collect(),
        };
        let (n0, nc) = (sizes[0], *sizes.last().unwrap_or(&1));
        AmgWorkspace {
            lvl_x: sizes.iter().map(|&n| vec![0.0; n]).collect(),
            lvl_ax: sizes.iter().map(|&n| vec![0.0; n]).collect(),
            lvl_res: sizes.iter().map(|&n| vec![0.0; n]).collect(),
            lvl_rc: sizes.iter().map(|&n| vec![0.0; n]).collect(),
            lvl_tmp: sizes.iter().map(|&n| vec![0.0; n]).collect(),
            coarse_b64: vec![0.0; nc], coarse_y64: vec![0.0; nc], coarse_x64: vec![0.0; nc],
            r: vec![0.0; n0], r32: vec![0.0; n0], z: vec![0.0; n0], p: vec![0.0; n0], ap: vec![0.0; n0],
        }
    }

    fn apply_precond(&self, ws: &mut AmgWorkspace, r_norm: f64) {
        let inv_n_f64 = 1.0 / r_norm.max(1e-300);
        for (o, &ri) in ws.r32.iter_mut().zip(&ws.r) { *o = (ri * inv_n_f64) as f32; }
        let r32 = std::mem::take(&mut ws.r32);
        match &self.hier {
            AmgHierarchy::Geometric(g) => g.v_cycle_f32(
                0, &r32, &mut ws.lvl_x, &mut ws.lvl_ax, &mut ws.lvl_res, &mut ws.lvl_rc, &mut ws.lvl_tmp,
                &mut ws.coarse_b64, &mut ws.coarse_y64, &mut ws.coarse_x64,
            ),
            AmgHierarchy::Algebraic(ls) => alg_v_cycle(ls, 0, &r32, ws),
        }
        ws.r32 = r32;
        for (o, &v) in ws.z.iter_mut().zip(&ws.lvl_x[0]) { *o = (v as f64) * r_norm; }
        zero_mean_in_place(&mut ws.z);
    }

    pub fn matvec_f64_into(&self, x: &[f64], out: &mut [f64]) {
        match &self.hier {
            AmgHierarchy::Geometric(g) => g.matvec_f64_into(x, out),
            AmgHierarchy::Algebraic(ls) => ls[0].a_f64.matvec_into(x, out),
        }
    }

    pub fn matvec_f64(&self, x: &[f64]) -> Vec<f64> { let mut out = vec![0.0; x.len()]; self.matvec_f64_into(x, &mut out); out }

    /// Zero-alloc FP64 outer PCG with norm-scaled FP32 V-cycle preconditioner & optional warm start `x0`.
    pub fn solve_pcg_ws(&self, b: &[f64], x0: Option<&[f64]>, tol: f64, max_iter: usize, ws: &mut AmgWorkspace) -> (Vec<f64>, usize, f64) {
        let n = b.len();
        ws.r.copy_from_slice(b);
        zero_mean_in_place(&mut ws.r);
        let b_norm = dot(&ws.r, &ws.r).sqrt();
        if !b_norm.is_finite() { return (vec![f64::NAN; n], 0, f64::NAN); }
        if b_norm <= 1e-30 { return (vec![0.0; n], 0, 0.0); }
        let eps_guard = (b_norm * b_norm * 1e-30).max(f64::MIN_POSITIVE);
        let mut x = x0.map(|g| g.to_vec()).unwrap_or_else(|| vec![0.0; n]);
        if x0.is_some() {
            self.matvec_f64_into(&x, &mut ws.ap);
            for (ri, &api) in ws.r.iter_mut().zip(&ws.ap) { *ri -= api; }
        }
        let r_norm0 = dot(&ws.r, &ws.r).sqrt();
        if r_norm0 / b_norm <= tol { return (zero_mean(x), 0, r_norm0 / b_norm); }
        self.apply_precond(ws, r_norm0);
        ws.p.copy_from_slice(&ws.z);
        let mut rz = dot(&ws.r, &ws.z);
        if !rz.is_finite() || rz <= eps_guard { return (x, 0, dot(&ws.r, &ws.r).sqrt() / b_norm); }
        let mut done_iters = 0usize;
        for iters in 0..max_iter {
            let r_norm = dot(&ws.r, &ws.r).sqrt();
            if r_norm / b_norm <= tol { return (zero_mean(x), iters, r_norm / b_norm); }
            self.matvec_f64_into(&ws.p, &mut ws.ap);
            let pap = dot(&ws.p, &ws.ap);
            if !pap.is_finite() || pap <= eps_guard { break; }
            let alpha = rz / pap;
            for (((xi, ri), &pi), &api) in x.iter_mut().zip(&mut ws.r).zip(&ws.p).zip(&ws.ap) { *xi += alpha * pi; *ri -= alpha * api; }
            done_iters = iters + 1;
            let r_new = dot(&ws.r, &ws.r).sqrt();
            if r_new / b_norm <= tol { return (zero_mean(x), done_iters, r_new / b_norm); }
            self.apply_precond(ws, r_new);
            let rz_new = dot(&ws.r, &ws.z);
            if !rz_new.is_finite() || rz_new <= 0.0 { break; }
            let beta = rz_new / rz.max(eps_guard);
            for (pi, &zi) in ws.p.iter_mut().zip(&ws.z) { *pi = zi + beta * *pi; }
            rz = rz_new;
        }
        (zero_mean(x), done_iters, dot(&ws.r, &ws.r).sqrt() / b_norm)
    }

    pub fn solve_pcg_with_guess(&self, b: &[f64], x0: Option<&[f64]>, tol: f64, max_iter: usize) -> (Vec<f64>, usize, f64) { self.solve_pcg_ws(b, x0, tol, max_iter, &mut self.make_workspace()) }
    pub fn solve_pcg(&self, b: &[f64], tol: f64, max_iter: usize) -> (Vec<f64>, usize, f64) { self.solve_pcg_with_guess(b, None, tol, max_iter) }
}
