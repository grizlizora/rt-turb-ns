//! Non-tautological native Rust oracle evaluators (O1-O7) exposed via PyO3.

use pyo3::prelude::*;
use pyo3::types::PyDict;
use rt_turb_core::bernstein_metric::TrilinearBrickMap;
use rt_turb_core::dec_prolongation::Conforming2to1Prolongation;
use rt_turb_core::dec_topology::{unit_brick_p12, PeriodicDecComplex};
use rt_turb_core::kbn_precision::{step_pole_bf16_naive, MemoryPoleKbn};
use rt_turb_core::lamb_cayley::LambCayleyCore;
use rt_turb_core::linalg_small::diag_scaled_condition_number;
use rt_turb_core::multirate_reflux::MultiRateRefluxRing;
use rt_turb_core::online_calib::{
    compute_germano_residual_3d, estimate_field_holder_h, frg_ward_alpha, landau_cusp_gate, OnlineCalibrator,
};
use rt_turb_core::pullback_hodge::{nedelec_star1, raviart_thomas_star2};
use rt_turb_core::wall_lifting::{non_singular_u_star, OustaloupHalfDerivative};
use rt_turb_core::GridShape;
use std::f64::consts::{FRAC_PI_4, TAU};

#[pyfunction]
pub fn run_oracle_o1_o3(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let out = PyDict::new(py);
    let prolong = Conforming2to1Prolongation::build(GridShape::cubic(2, TAU));
    let k_t = prolong.pulled_back_k_curl();
    out.set_item("o1_b1b2_inf", prolong.fine.d1.matmul(&prolong.fine.d0).transpose().max_abs())?;
    out.set_item("o1_p12_val", unit_brick_p12()[0][0])?;
    out.set_item("o1_k_sym_err", k_t.symmetry_error())?;
    out.set_item("o1_k_d0_err", k_t.matmul(&prolong.coarse.d0).max_abs())?;

    let base = TrilinearBrickMap::rotated_anisotropic(100.0, 10.0, 1.0, FRAC_PI_4);
    let f1: Vec<f64> = nedelec_star1(&base).iter().flatten().copied().collect();
    let f2: Vec<f64> = raviart_thomas_star2(&base).iter().flatten().copied().collect();
    out.set_item("o2_kappa_star1", diag_scaled_condition_number(&f1, 12).2)?;
    out.set_item("o2_kappa_star2", diag_scaled_condition_number(&f2, 6).2)?;
    out.set_item("o2_bernstein_min", base.min_bernstein_coeff())?;

    let grid = GridShape::new(4, 4, 4, TAU, 0.5 * TAU, 1.5 * TAU);
    let core = LambCayleyCore::new(PeriodicDecComplex::build(grid));
    let (hx, hy, hz) = (grid.hx(), grid.hy(), grid.hz());
    let mut u = vec![0.0; grid.num_edges()];
    for i in 0..4 { for j in 0..4 { for k in 0..4 {
        let (x, y, z) = (i as f64 * hx, j as f64 * hy, k as f64 * hz);
        u[core.dec.eid(0, i, j, k)] = (x.sin() * (2.0 * y).cos() + 0.5 * (z / 1.5).sin()) * hx;
        u[core.dec.eid(1, i, j, k)] = (-x.cos() * (2.0 * y).sin() + 0.5 * x.cos()) * hy;
        u[core.dec.eid(2, i, j, k)] = 0.5 * ((2.0 * y).sin() + x.sin()) * hz;
    } } }
    u = core.project_div_free(&u);
    let inv0 = core.invariants(&u);
    for _ in 0..60 { u = core.step_inviscid_cayley(&u, 0.04, 0.35, 24); }
    let inv1 = core.invariants(&u);
    out.set_item("o3_de_rel", (inv1.energy - inv0.energy).abs() / inv0.energy)?;
    out.set_item("o3_dh_rel", (inv1.helicity - inv0.helicity).abs() / inv0.helicity.abs())?;
    out.set_item("o3_div_inf", inv1.div_inf)?;
    Ok(out.unbind())
}

#[pyfunction]
pub fn run_oracle_o4_o7(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let out = PyDict::new(py);
    let u0: Vec<f64> = (0..12).map(|i| 0.5 + 0.4 * (TAU * i as f64 / 12.0).sin()).collect();
    let mut ring = MultiRateRefluxRing::new(u0, vec![0, 0, 0, 1, 1, 2, 2, 1, 1, 0, 0, 0], 0.8);
    let (p0, e0) = (ring.total_momentum_i128(), ring.total_energy());
    for _ in 0..30 { ring.step_macro_rrespa(0.04, 18); }
    out.set_item("o4_mom_drift_i128", (ring.total_momentum_i128() - p0) as i64)?;
    out.set_item("o4_de_rel", (ring.total_energy() - e0).abs() / e0)?;

    let (mut pole, mut z_bf16) = (MemoryPoleKbn::new(1e-3, 1.0), 1.0_f32);
    for _ in 0..100_000 { pole.step_deterministic(1e-2, 0.0); z_bf16 = step_pole_bf16_naive(z_bf16, 1e-3, 1e-2); }
    let exact = (-1.0_f64).exp();
    out.set_item("o5_kbn_err", (pole.state.value_f64() - exact).abs() / exact)?;
    out.set_item("o5_bf16_err", (z_bf16 as f64 - exact).abs() / exact)?;

    let g = GridShape::cubic(8, TAU);
    let dec = PeriodicDecComplex::build(g);
    let h = g.hx();
    let mut u_lam = vec![0.0; g.num_edges()];
    for i in 0..8 { for j in 0..8 { for k in 0..8 { u_lam[dec.eid(0, i, j, k)] = (j as f64 * h).sin() * h; } } }
    let alpha_lam = frg_ward_alpha(estimate_field_holder_h(&dec, &u_lam));
    let core = LambCayleyCore::new(dec);
    let mut u = vec![0.0; g.num_edges()];
    for i in 0..8 { for j in 0..8 { for k in 0..8 {
        let (x, y, z) = (i as f64 * h, j as f64 * h, k as f64 * h);
        u[core.dec.eid(0, i, j, k)] = x.sin() * y.cos() * z.cos() * h;
        u[core.dec.eid(1, i, j, k)] = -x.cos() * y.sin() * z.cos() * h;
    } } }
    u = core.project_div_free(&u);
    let z0 = core.invariants(&u).enstrophy;
    let (mut cal, mut z_max) = (OnlineCalibrator::new(1.5), z0);
    for _ in 0..12 {
        u = core.apply_viscous_diffusion(&core.step_inviscid_cayley(&u, 0.08, 0.1, 8), 0.08, 1.0 / 1600.0);
        let inv = core.invariants(&u);
        z_max = z_max.max(inv.enstrophy);
        let germ = compute_germano_residual_3d(&core.dec, &u);
        let u_rms = (2.0 * inv.energy / TAU.powi(3)).sqrt();
        cal.update(estimate_field_holder_h(&core.dec, &u), (2.0 * inv.enstrophy / TAU.powi(3)).sqrt(), u_rms, germ, &[[1.0, 1.0, 1.0]], 0.08);
    }
    out.set_item("o6_alpha_lam", alpha_lam)?;
    out.set_item("o6_g_cusp_lam", landau_cusp_gate(alpha_lam, 0.01))?;
    out.set_item("o6_tgv_z_growth", z_max / z0)?;
    out.set_item("o6_tgv_alpha", cal.alpha)?;
    out.set_item("o6_lyap_ratio", cal.inv_tau_homeo / (2.0 * cal.omega_b))?;

    let mut op = OustaloupHalfDerivative::new(1e-3, 1e3, 21);
    let (dt, exact_amp, mut sr_err) = (0.005, (1e-3_f64).sqrt(), 0.0_f64);
    for s in 1..=8000 {
        let t = s as f64 * dt;
        let tau = op.wall_shear_stress(t.sin(), dt, 1.0, 1e-3);
        if t > 5.0 * TAU { sr_err = sr_err.max((tau - exact_amp * (t + FRAC_PI_4).sin()).abs() / exact_amp); }
    }
    out.set_item("o7_stokes_rayleigh_err", sr_err)?;
    out.set_item("o7_u_star_sep", non_singular_u_star(0.0, 2.5, 0.1, 1.0, 1e-3))?;
    Ok(out.unbind())
}
