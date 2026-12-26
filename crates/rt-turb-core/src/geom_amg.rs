//! Matrix-Free Geometric Semi-Coarsening AMG (0 BTreeMaps, 0 CSR on structured grids,
//! < 0.1 ms setup on 16^3-32^3, < 2 ms solve at A=100, exact closed-form Galerkin coarse weights,
//! symmetric R->B / B->R f32 RB-GS, separable 1D linear P / full-weighting R, zero-alloc Cholesky).

use crate::amg_coarse::solve_gauge_pinned_cholesky_ws;
use crate::geom_amg_coarse::{coarsen_geom_level, factor_dense_lap_cholesky};
use crate::geom_amg_ops::{
    apply_lap7_dims_f64, apply_lap7_res_dims_f32, prolong_add_3d_f32, restrict_3d_f32,
    smooth_dims_f32,
};
use crate::GridShape;

pub use crate::geom_amg_coarse::GeomLevel;

/// Matrix-free geometric semi-coarsening hierarchy (auto-coarsening until `nv <= 32`).
pub struct GeomHierarchy {
    pub levels: Vec<GeomLevel>,
}

impl GeomHierarchy {
    pub fn build(grid: GridShape, weights: [f64; 3], max_levels: usize) -> Self {
        let mut levels = Vec::new();
        let (mut dims, mut w64) = ([grid.nx, grid.ny, grid.nz], weights);
        let cap = max_levels.clamp(1, 20);
        for lvl in 0..cap {
            let nv = dims[0] * dims[1] * dims[2];
            let w32 = [w64[0] as f32, w64[1] as f32, w64[2] as f32];
            if lvl + 1 == cap || nv <= 32 {
                let chol = if nv <= 64 { factor_dense_lap_cholesky(dims, w64) } else { None };
                levels.push(GeomLevel { dims, w64, w32, coarsen: [0; 3], coarse_chol: chol });
                break;
            }
            let (coarsen, next_dims, next_w) = coarsen_geom_level(dims, w64);
            levels.push(GeomLevel { dims, w64, w32, coarsen, coarse_chol: None });
            dims = next_dims;
            w64 = next_w;
        }
        Self { levels }
    }

    pub fn level_sizes(&self) -> Vec<usize> {
        self.levels.iter().map(GeomLevel::nv).collect()
    }

    #[inline]
    pub fn matvec_f64_into(&self, x: &[f64], out: &mut [f64]) {
        apply_lap7_dims_f64(self.levels[0].dims, self.levels[0].w64, x, out);
    }

    /// Zero-allocation symmetric FP32 V-cycle (`R->B` pre-smooth, fused residual, `B->R` post-smooth).
    #[allow(clippy::too_many_arguments)]
    pub fn v_cycle_f32(
        &self, lvl: usize, b: &[f32],
        lvl_x: &mut [Vec<f32>], lvl_ax: &mut [Vec<f32>], lvl_res: &mut [Vec<f32>],
        lvl_rc: &mut [Vec<f32>], lvl_tmp: &mut [Vec<f32>],
        cb: &mut [f64], cy: &mut [f64], cx: &mut [f64],
    ) {
        let lv = &self.levels[lvl];
        if lv.coarsen == [0; 3] {
            let nv = lv.nv();
            if let Some(chol) = &lv.coarse_chol {
                for (o, &v) in cb[..nv].iter_mut().zip(b) { *o = v as f64; }
                solve_gauge_pinned_cholesky_ws(chol, &mut cb[..nv], &mut cy[..nv - 1], &mut cx[..nv]);
                for (o, &v) in lvl_x[lvl].iter_mut().zip(&cx[..nv]) { *o = v as f32; }
            } else {
                lvl_x[lvl].fill(0.0);
                smooth_dims_f32(lv.dims, lv.w32, b, &mut lvl_x[lvl], 12, false);
                smooth_dims_f32(lv.dims, lv.w32, b, &mut lvl_x[lvl], 12, true);
            }
            return;
        }
        lvl_x[lvl].fill(0.0);
        smooth_dims_f32(lv.dims, lv.w32, b, &mut lvl_x[lvl], 2, false);
        apply_lap7_res_dims_f32(lv.dims, lv.w32, b, &lvl_x[lvl], &mut lvl_res[lvl]);
        let next_dims = self.levels[lvl + 1].dims;
        let mut rc = std::mem::take(&mut lvl_rc[lvl + 1]);
        restrict_3d_f32(lv.dims, next_dims, lv.coarsen, &lvl_res[lvl], &mut rc, &mut lvl_tmp[lvl], &mut lvl_ax[lvl]);
        self.v_cycle_f32(lvl + 1, &rc, lvl_x, lvl_ax, lvl_res, lvl_rc, lvl_tmp, cb, cy, cx);
        lvl_rc[lvl + 1] = rc;
        let (left, right) = lvl_x.split_at_mut(lvl + 1);
        prolong_add_3d_f32(next_dims, lv.dims, lv.coarsen, &right[0], &mut left[lvl], &mut lvl_tmp[lvl], &mut lvl_ax[lvl]);
        smooth_dims_f32(lv.dims, lv.w32, b, &mut lvl_x[lvl], 2, true);
    }
}
