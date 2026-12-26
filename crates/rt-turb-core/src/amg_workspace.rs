//! Reusable AMG workspace, algebraic level structures, variable Laplacian CSR assembly, & V-cycle.

use crate::amg_coarse::{smooth_sym_gs_f32, solve_gauge_pinned_cholesky_ws, CsrMatF32};
use crate::geom_amg::GeomHierarchy;
use crate::sparse_mat::CsrMat;
use crate::GridShape;

pub(crate) struct AlgLevel {
    pub(crate) a_f64: CsrMat,
    pub(crate) a_f32: CsrMatF32,
    pub(crate) diag_inv_f32: Vec<f32>,
    pub(crate) p_f32: Option<CsrMatF32>,
    pub(crate) r_f32: Option<CsrMatF32>,
    pub(crate) coarse_chol: Option<Vec<f64>>,
}

pub(crate) enum AmgHierarchy {
    Geometric(GeomHierarchy),
    Algebraic(Vec<AlgLevel>),
}

/// Reusable zero-allocation scratch buffers for FP32 V-cycle, coarsest Cholesky, and FP64 PCG.
pub struct AmgWorkspace {
    pub(crate) lvl_x: Vec<Vec<f32>>,
    pub(crate) lvl_ax: Vec<Vec<f32>>,
    pub(crate) lvl_res: Vec<Vec<f32>>,
    pub(crate) lvl_rc: Vec<Vec<f32>>,
    pub(crate) lvl_tmp: Vec<Vec<f32>>,
    pub(crate) coarse_b64: Vec<f64>,
    pub(crate) coarse_y64: Vec<f64>,
    pub(crate) coarse_x64: Vec<f64>,
    pub(crate) r: Vec<f64>,
    pub(crate) r32: Vec<f32>,
    pub(crate) z: Vec<f64>,
    pub(crate) p: Vec<f64>,
    pub(crate) ap: Vec<f64>,
}

/// Direct 1-pass CSR assembly of spatially varying periodic Laplacian `L0 = d0^T diag(star1) d0`.
pub fn assemble_variable_laplacian_csr(grid: GridShape, star1: &[f64]) -> CsrMat {
    let (nx, ny, nz, nv) = (grid.nx, grid.ny, grid.nz, grid.num_vertices());
    let vid = |i: usize, j: usize, k: usize| ((i % nx) * ny + (j % ny)) * nz + (k % nz);
    let (mut rp, mut ci, mut va) = (Vec::with_capacity(nv + 1), Vec::with_capacity(7 * nv), Vec::with_capacity(7 * nv));
    rp.push(0);
    let mut entries = [(0usize, 0.0_f64); 7];
    for i in 0..nx { for j in 0..ny { for k in 0..nz {
        let v = vid(i, j, k);
        let (im, jm, km) = (vid(i + nx - 1, j, k), vid(i, j + ny - 1, k), vid(i, j, k + nz - 1));
        let raw = [
            (vid(i + 1, j, k), -star1[v]), (im, -star1[im]),
            (vid(i, j + 1, k), -star1[nv + v]), (jm, -star1[nv + jm]),
            (vid(i, j, k + 1), -star1[2 * nv + v]), (km, -star1[2 * nv + km]),
        ];
        let diag: f64 = raw.iter().map(|&(_, w)| -w).sum();
        entries[0] = (v, diag);
        for (idx, &e) in raw.iter().enumerate() { entries[idx + 1] = e; }
        entries.sort_unstable_by_key(|&(c, _)| c);
        let mut prev_c = usize::MAX;
        for &(c, w) in &entries {
            if c == prev_c { *va.last_mut().expect("nonempty") += w; }
            else { ci.push(c); va.push(w); prev_c = c; }
        }
        rp.push(ci.len());
    } } }
    CsrMat { nrows: nv, ncols: nv, row_ptr: rp, col_idx: ci, vals: va }
}

pub(crate) fn alg_v_cycle(levels: &[AlgLevel], lvl: usize, b: &[f32], ws: &mut AmgWorkspace) {
    let lv = &levels[lvl];
    if lv.p_f32.is_none() {
        let nv = b.len();
        if let Some(chol) = &lv.coarse_chol {
            for (o, &v) in ws.coarse_b64[..nv].iter_mut().zip(b) { *o = v as f64; }
            solve_gauge_pinned_cholesky_ws(chol, &mut ws.coarse_b64[..nv], &mut ws.coarse_y64[..nv - 1], &mut ws.coarse_x64[..nv]);
            for (o, &v) in ws.lvl_x[lvl].iter_mut().zip(&ws.coarse_x64[..nv]) { *o = v as f32; }
            return;
        }
        ws.lvl_x[lvl].fill(0.0);
        smooth_sym_gs_f32(&lv.a_f32, &lv.diag_inv_f32, b, &mut ws.lvl_x[lvl], 12);
        return;
    }
    ws.lvl_x[lvl].fill(0.0);
    smooth_sym_gs_f32(&lv.a_f32, &lv.diag_inv_f32, b, &mut ws.lvl_x[lvl], 2);
    if let (Some(p), Some(r)) = (&lv.p_f32, &lv.r_f32) {
        lv.a_f32.matvec_into(&ws.lvl_x[lvl], &mut ws.lvl_ax[lvl]);
        for ((res, &bi), &axi) in ws.lvl_res[lvl].iter_mut().zip(b).zip(&ws.lvl_ax[lvl]) { *res = bi - axi; }
        let mut rc = std::mem::take(&mut ws.lvl_rc[lvl + 1]);
        r.matvec_into(&ws.lvl_res[lvl], &mut rc);
        alg_v_cycle(levels, lvl + 1, &rc, ws);
        ws.lvl_rc[lvl + 1] = rc;
        let (left, right) = ws.lvl_x.split_at_mut(lvl + 1);
        p.matvec_into(&right[0], &mut ws.lvl_ax[lvl]);
        for (xi, &ei) in left[lvl].iter_mut().zip(&ws.lvl_ax[lvl]) { *xi += ei; }
        smooth_sym_gs_f32(&lv.a_f32, &lv.diag_inv_f32, b, &mut ws.lvl_x[lvl], 2);
    }
}

#[inline]
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 { a.iter().zip(b).map(|(x, y)| x * y).sum() }
