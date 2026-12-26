//! `MacroStepReport`, `CachedDiag`, obstacle-brick discovery, & post-step calibration/fuel helpers.

use crate::brick_tree::BrickTree;
use crate::engine_boundary::{execute_bumpless_switch, quantize_mom_sum_i128};
use crate::fuel_meter::ExecutionMode;
use crate::lamb_cayley::Invariants3D;
use crate::lbm_hermite::{is_bdnk_causal, lift_d3q19_hermite};
use crate::macro_step::RtTurbEngine;
use crate::mera_qtt_pdf::{lagrangian_desweep, mera_physical_cutoff, scale_statistics_from_field, QttSubgridPdf};
use crate::multivector_13d::Multivector13D;
use crate::online_calib::{compute_germano_residual_3d, estimate_field_holder_h};
use crate::wall_lifting::ep3_nonnormality;
use crate::GridShape;

#[derive(Debug, Clone, Copy)]
pub struct MacroStepReport {
    pub step: u64,
    pub dt: f64,
    pub lts_level: u8,
    pub energy: f64,
    pub helicity: f64,
    pub enstrophy: f64,
    pub div_inf: f64,
    pub alpha: f64,
    pub g_cusp: f64,
    pub e_sgs: f64,
    pub s_th: f64,
    pub k_c: usize,
    pub mode_dense: bool,
    pub bernstein_min: f64,
    pub momentum_drift_i128: i128,
    pub wall_tau: f64,
    pub f_coh: f64,
    pub lbm_neq_norm: f64,
    pub obstacle_force: [f64; 3],
}

pub type CachedDiag = (Invariants3D, (usize, usize, usize), f64, i128);

pub(crate) fn extract_physical_velocity(g: GridShape, u: &[f64]) -> Vec<f64> {
    let nv = g.num_vertices();
    let inv_h = [1.0 / g.hx(), 1.0 / g.hy(), 1.0 / g.hz()];
    let mut out = vec![0.0; 3 * nv];
    for (a, &ih) in inv_h.iter().enumerate() {
        for (o, &ui) in out[a * nv..(a + 1) * nv].iter_mut().zip(&u[a * nv..(a + 1) * nv]) { *o = ui * ih; }
    }
    out
}

pub(crate) fn extract_vorticity_field(g: GridShape, u: &[f64]) -> Vec<f64> {
    let nv = g.num_vertices();
    let inv_a = [1.0 / (g.hy() * g.hz()), 1.0 / (g.hx() * g.hz()), 1.0 / (g.hx() * g.hy())];
    let mut w = vec![0.0; 3 * nv];
    crate::matrix_free_dec::apply_d1(g, u, &mut w);
    for (a, &ia) in inv_a.iter().enumerate() { for v in &mut w[a * nv..(a + 1) * nv] { *v *= ia; } }
    w
}

pub(crate) fn collect_obstacle_bricks(tree: &BrickTree, g: GridShape, mask: &[bool], out: &mut Vec<usize>) {
    out.clear();
    let nv = g.num_vertices();
    for b in 0..tree.num_bricks() {
        let ([i0, i1], [j0, j1], [k0, k1]) = tree.brick_bounds(g, b);
        'brick: for i in i0..i1 {
            for j in j0..j1 {
                for k in k0..k1 {
                    let v = (i * g.ny + j) * g.nz + k;
                    if mask[v] || mask[nv + v] || mask[2 * nv + v] {
                        out.push(b);
                        break 'brick;
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn finalize_diagnostics_and_calib(
    eng: &mut RtTurbEngine, dt: f64, lts_level: u8, mom_before: i128,
    re_delta: f64, wall_tau: f64, qec_pairs: usize, obstacle_force: [f64; 3],
) -> MacroStepReport {
    let (g, vol, nb) = (eng.cfg.grid, eng.cfg.grid.lx * eng.cfg.grid.ly * eng.cfg.grid.lz, eng.brick_tree.num_bricks());
    let (j_cut, tau_sep, flat) = scale_statistics_from_field(&eng.core.dec, &lagrangian_desweep(&eng.core.dec, &eng.u, dt));
    let k_c = mera_physical_cutoff(g, &j_cut, &tau_sep, &flat, 1.0);
    let cp = eng.closure_params;
    if eng.core.use_spectral { eng.chaos_filter.apply_if_chaotic_with_params_ws(&eng.core.spectral, &mut eng.u, k_c, cp.c_chaos, cp.max_atten, &mut eng.ws.s1, &mut eng.ws.sws); }
    let e_sgs = 0.5 * (eng.closure.s_log.subgrid_energy() + QttSubgridPdf::from_subgrid_energy(eng.closure.s_log.subgrid_energy(), 17).implied_energy());
    let (inv, (p1, q1, r1), f_coh, mom_sum) = eng.core.invariants_and_diag_ws(&eng.u, &mut eng.ws);
    let mom_after = quantize_mom_sum_i128(mom_sum);
    let momentum_drift_i128 = mom_after - mom_before;
    eng.last_diag = Some((inv, (p1, q1, r1), f_coh, mom_after));
    let mv1 = Multivector13D::extract(&eng.core.dec, &eng.core.star1, &eng.u, p1, q1, r1);
    let lbm_neq_norm = lift_d3q19_hermite(1.0, mv1.u, mv1.strain_sym0, 0.8, false).iter()
        .zip(lift_d3q19_hermite(1.0, mv1.u, mv1.strain_sym0, 0.8, is_bdnk_causal(1.5)))
        .map(|(a, b)| (b - a).powi(2)).sum::<f64>().sqrt();
    let germ = compute_germano_residual_3d(&eng.core.dec, &eng.u);
    let turb_i = (germ[0].abs() / (inv.energy / vol + 1e-12)).sqrt().clamp(0.0, 2.0);
    eng.calib.update_frg_with(
        estimate_field_holder_h(&eng.core.dec, &eng.u), ep3_nonnormality(mv1.grad_u), re_delta,
        (2.0 * inv.enstrophy / vol.max(1e-12)).sqrt(), turb_i, germ, &[[1.0, 1.0, 1.0]], dt, cp.rd_0, cp.c_spin,
    );
    eng.brick_tree.levels[0][0] = u8::from(f_coh > 0.25 || qec_pairs > 0);
    eng.brick_tree.enforce_2_to_1_grading();
    let c_sparse = (1.0 - f_coh) * 2.0 + 0.1 * (nb as f64).ln().max(0.0);
    let drop_tol = (eng.closure.s_log.subgrid_energy() / g.num_edges() as f64).sqrt().clamp(1e-8, 1e-2);
    let prev_fuel_mode = eng.fuel.mode;
    if eng.fuel.observe(c_sparse, 1.0) {
        let switched = execute_bumpless_switch(&mut eng.bumpless, &eng.core, &mut eng.ws, &mut eng.u, &mut eng.closure.s_log, drop_tol);
        eng.last_diag = None;
        if !switched { eng.fuel.mode = prev_fuel_mode; }
    }
    eng.step_idx += 1;
    MacroStepReport {
        step: eng.step_idx, dt, lts_level, energy: inv.energy, helicity: inv.helicity, enstrophy: inv.enstrophy,
        div_inf: inv.div_inf, alpha: eng.calib.alpha, g_cusp: eng.calib.g_cusp, e_sgs, s_th: eng.closure.s_th,
        k_c, mode_dense: eng.bumpless.mode() == ExecutionMode::Dense, bernstein_min: eng.brick_map.min_bernstein_coeff(),
        momentum_drift_i128, wall_tau, f_coh, lbm_neq_norm, obstacle_force,
    }
}
