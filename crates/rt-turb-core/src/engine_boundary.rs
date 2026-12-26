//! Algebraic 1-pass stack-trig divergence-free curl memory forcing & bidirectional Coulomb-gauge
//! `BumplessField` closure helpers for `RtTurbEngine`.

use crate::fuel_meter::{BumplessField, PsiStorage};
use crate::generic_closure::LogSpdStress;
use crate::lamb_cayley::{LambCayleyCore, LambWorkspace};
use crate::matrix_free_dec::apply_d1;
use crate::{GridShape, HodgeDiag};

pub use crate::boundary_ops::{
    apply_brinkman_penalization, build_obstacle_edge_mask, build_tgv_edges,
    physical_to_edge_cochain, quantize_mom_sum_i128, quantized_momentum_hodge,
    quantized_momentum_i128, MOM_SCALE_I128,
};

/// Algebraic 1-pass stack-trig divergence-free discrete curl memory force (0 heap allocs for N<=64,
/// 0 `apply_b2` pass, 0 divisions on uniform `star1`, exact `B1 * M1 * du == 0.0` to machine eps!).
pub fn add_div_free_curl_mem_force(grid: GridShape, star1: &HodgeDiag, mf: [f64; 3], scale: f64, u: &mut [f64]) {
    if scale.abs() <= 1e-24 { return; }
    let (nx, ny, nz, nv) = (grid.nx, grid.ny, grid.nz, grid.num_vertices());
    let (hx, hy, hz) = (grid.hx(), grid.hy(), grid.hz());
    let trig1d = |n: usize, h: f64, st_s: &mut [f64; 64], st_c: &mut [f64; 64]| -> (Vec<f64>, Vec<f64>) {
        if n <= 64 {
            for i in 0..n { let a = i as f64 * h; st_s[i] = a.sin(); st_c[i] = a.cos(); }
            (Vec::new(), Vec::new())
        } else {
            (0..n).map(|i| { let a = i as f64 * h; (a.sin(), a.cos()) }).unzip()
        }
    };
    let (mut sx_s, mut cx_s, mut sy_s, mut cy_s, mut sz_s, mut cz_s) = ([0.0; 64], [0.0; 64], [0.0; 64], [0.0; 64], [0.0; 64], [0.0; 64]);
    let ((sx_d, cx_d), (sy_d, cy_d), (sz_d, cz_d)) = (trig1d(nx, hx, &mut sx_s, &mut cx_s), trig1d(ny, hy, &mut sy_s, &mut cy_s), trig1d(nz, hz, &mut sz_s, &mut cz_s));
    let (sx, cx) = if nx <= 64 { (&sx_s[..nx], &cx_s[..nx]) } else { (&sx_d[..], &cx_d[..]) };
    let (sy, cy) = if ny <= 64 { (&sy_s[..ny], &cy_s[..ny]) } else { (&sy_d[..], &cy_d[..]) };
    let (sz, cz) = if nz <= 64 { (&sz_s[..nz], &cz_s[..nz]) } else { (&sz_d[..], &cz_d[..]) };
    let uw = star1.uniform_vals();
    let (sc0, sc1, sc2) = match uw { Some(w) => (scale / w[0], scale / w[1], scale / w[2]), None => (scale, scale, scale) };
    let (u0, u12) = u.split_at_mut(nv);
    let (u1, u2) = u12.split_at_mut(nv);
    for i in 0..nx {
        let im = if i == 0 { nx - 1 } else { i - 1 };
        let (sxi, cxi, dsxi, dcxi) = (sx[i], cx[i], sx[im] - sx[i], cx[i] - cx[im]);
        for j in 0..ny {
            let jm = if j == 0 { ny - 1 } else { j - 1 };
            let (syj, cyj, dsyj, dcyj, r) = (sy[j], cy[j], sy[jm] - sy[j], cy[j] - cy[jm], (i * ny + j) * nz);
            let (ax1, ax2) = (mf[1] * cxi, mf[2] * sxi * dcyj);
            let (ay0, ay2) = (mf[0] * syj, mf[2] * dsxi * cyj);
            let (az0, az1) = (mf[0] * dsyj, mf[1] * dcxi);
            for k in 0..nz {
                let km = if k == 0 { nz - 1 } else { k - 1 };
                let (ox, oy, oz) = (ax1 * (sz[km] - sz[k]) + ax2, ay0 * (cz[k] - cz[km]) + ay2, az0 * cz[k] + az1 * sz[k]);
                if uw.is_some() { u0[r + k] += sc0 * ox; u1[r + k] += sc1 * oy; u2[r + k] += sc2 * oz; }
                else { u0[r + k] += sc0 * ox / star1[r + k]; u1[r + k] += sc1 * oy / star1[nv + r + k]; u2[r + k] += sc2 * oz / star1[2 * nv + r + k]; }
            }
        }
    }
}

/// True bidirectional Coulomb-gauge `BumplessField` switch: frees cached `psi` payload
/// after write-back to `u` so steady-state `BumplessField` memory stays `0 B/DOF`.
pub fn execute_bumpless_switch(
    bumpless: &mut BumplessField, core: &LambCayleyCore, ws: &mut LambWorkspace,
    u: &mut [f64], s_log: &mut LogSpdStress, drop_tol: f64,
) -> bool {
    let (g, nv, mom_scale) = (core.dec.grid, core.dec.grid.num_vertices(), (1_u128 << 40) as f64);
    let mut u_bar = [0.0; 3];
    for (a, ub) in u_bar.iter_mut().enumerate() {
        *ub = u[a * nv..(a + 1) * nv].iter().sum::<f64>() / nv as f64;
        bumpless.harmonic_mom_i128[a] = (*ub * core.star1[a * nv] * nv as f64 * mom_scale).round_ties_even() as i128;
    }
    bumpless.s_log = *s_log;
    for (a, &ub) in u_bar.iter().enumerate() { for v in 0..nv { ws.s2[a * nv + v] = u[a * nv + v] - ub; } }
    apply_d1(g, &ws.s2, &mut ws.s3);
    let mut psi_dense = vec![0.0; 3 * nv];
    if core.use_spectral {
        core.spectral.solve_coulomb_vector_poisson_ws(&ws.s3, &mut psi_dense, &mut ws.s1, &mut ws.sws);
    } else if let Some(amg) = &core.amg {
        let amg_ws = ws.amg_ws.get_or_insert_with(|| amg.make_workspace());
        let vol = g.hx() * g.hy() * g.hz();
        for a in 0..3 {
            let rhs_a: Vec<f64> = ws.s3[a * nv..(a + 1) * nv].iter().map(|&v| v * vol).collect();
            let (sol, _, _) = amg.solve_pcg_ws(&rhs_a, None, 1e-12, 120, amg_ws);
            psi_dense[a * nv..(a + 1) * nv].copy_from_slice(&sol);
        }
    }
    bumpless.psi = match bumpless.psi {
        PsiStorage::Dense(_) => PsiStorage::Dense(psi_dense),
        PsiStorage::Sparse { .. } => {
            let entries = psi_dense.iter().enumerate().filter(|(_, &v)| v.abs() > 1e-15).map(|(i, &v)| (i, v)).collect();
            PsiStorage::Sparse { len: psi_dense.len(), entries }
        }
    };
    let (s1v, s2v) = (core.star1.to_vec(), core.star2.to_vec());
    if !bumpless.switch_mode(&core.dec, &s1v, &s2v, drop_tol) { bumpless.clear_psi_payload(); return false; }
    let u_coex = bumpless.reconstruct_u(&core.dec, &s1v, &s2v);
    for a in 0..3 {
        let u_harm = (bumpless.harmonic_mom_i128[a] as f64 / mom_scale) / (core.star1[a * nv] * nv as f64);
        for v in 0..nv { u[a * nv + v] = u_coex[a * nv + v] + u_harm; }
    }
    *s_log = bumpless.s_log;
    bumpless.clear_psi_payload();
    true
}
