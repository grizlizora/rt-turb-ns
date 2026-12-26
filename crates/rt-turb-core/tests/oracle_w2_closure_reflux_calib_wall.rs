//! Wave 2 Non-Tautological Falsifiable Oracles O4, O5, O6, O7.

use rt_turb_core::dec_topology::PeriodicDecComplex;
use rt_turb_core::generic_closure::{frenet_serret_mask, GenericClosureState};
use rt_turb_core::kbn_precision::{step_pole_bf16_naive, MemoryPoleKbn};
use rt_turb_core::lamb_cayley::LambCayleyCore;
use rt_turb_core::multirate_reflux::{schedule_lts_level, MultiRateRefluxRing};
use rt_turb_core::multivector_13d::Multivector13D;
use rt_turb_core::online_calib::{
    compute_germano_residual_3d, estimate_field_holder_h, frg_ward_alpha, landau_cusp_gate, project_into_kernel, OnlineCalibrator,
};
use rt_turb_core::wall_lifting::{
    audit_wall_seam, ep3_nonnormality, lighthill_vorticity_flux, non_singular_u_star, OustaloupHalfDerivative,
};
use rt_turb_core::{GridShape, SplitMix64};
use std::f64::consts::{FRAC_PI_4, TAU};

#[test]
fn oracle_o4_genuine_multirate_subcycling_i128_and_energy() {
    let n = 12usize;
    let u0: Vec<f64> = (0..n).map(|i| 0.5 + 0.4 * (TAU * i as f64 / n as f64).sin()).collect();
    let levels = vec![0, 0, 0, 1, 1, 2, 2, 1, 1, 0, 0, 0];
    assert!(schedule_lts_level(2.5, 0.5, 0.5, 0.5, 2) >= 2);
    let mut ring = MultiRateRefluxRing::new(u0, levels, 0.8);
    let p0 = ring.total_momentum_i128();
    let e0 = ring.total_energy();

    for _ in 0..30 { assert_eq!(ring.step_macro_rrespa(0.04, 18), 0, "Antisymmetric ledger sum must be 0"); }
    // Verify genuine per-cell sub-cycling (level 2 executed 4x more steps than level 0!)
    assert_eq!(ring.total_substeps_executed[5], 4 * ring.total_substeps_executed[0]);
    assert_eq!(ring.total_substeps_executed[3], 2 * ring.total_substeps_executed[0]);
    assert_eq!(ring.total_momentum_i128() - p0, 0, "0.0 ULP momentum drift violated on self.u");
    assert!((ring.total_energy() - e0).abs() / e0 < 1e-12, "Macro 4D energy drift too large");
}

#[test]
fn oracle_o5_antispwamping_kbn_stationary_fdt_and_aniso_stress() {
    let (lambda, dt, n_steps) = (1e-3, 1e-2, 100_000usize);
    let mut pole_kbn = MemoryPoleKbn::new(lambda, 1.0);
    let mut z_bf16 = 1.0_f32;
    for _ in 0..n_steps { pole_kbn.step_deterministic(dt, 0.0); z_bf16 = step_pole_bf16_naive(z_bf16, lambda, dt); }
    let exact = (-lambda * dt * n_steps as f64).exp();
    assert!((pole_kbn.state.value_f64() - exact).abs() / exact < 1e-5 && (z_bf16 as f64 - exact).abs() / exact > 0.5);
    // Real stationary FDT variance test: E[Z^2] -> target_var = 0.25 over 120_000 steps
    let (target_var, mut fdt_pole, mut rng, mut z2_sum, mut count) = (0.25, MemoryPoleKbn::new(0.2, 0.0), SplitMix64::new(31415), 0.0_f64, 0usize);
    for s in 0..120_000 { let z = fdt_pole.step_fdt(0.05, target_var, rng.next_normal()); if s >= 10_000 { z2_sum += z * z; count += 1; } }
    assert!((z2_sum / count as f64 - target_var).abs() / target_var < 0.08, "Stationary FDT var off");

    // Anisotropic 3x3 strain coupling produces non-isotropic strictly SPD R = exp(S_log)
    let mut gen = GenericClosureState::new(1e-3, &[1e-3, 1e-1, 1.0], 77);
    let (nu_e, rho, mf) = gen.step_closure(0.02, 4.0, 0.02, 0.005, frenet_serret_mask(2.0, 0.5), [1.5, -0.5, 0.8, 0.0, 0.0]);
    assert!(nu_e > 0.0 && rho < 1.0 && gen.s_th > 0.0 && mf.iter().any(|&v| v.abs() > 0.0));
    let (eigs, _) = gen.s_log.exp_spd();
    assert!(eigs[0] > 0.0 && (eigs[2] - eigs[0]) / eigs[2] > 1e-3, "R must be anisotropic SPD");
}

#[test]
fn oracle_o6_real_3d_online_calibration_poiseuille_and_tgv() {
    // 1. Real 3D smooth laminar shear (Poiseuille-like sin(y) mode on 8^3): alpha -> 1, g_cusp < 1e-3
    let g_lam = GridShape::cubic(8, TAU);
    let dec_lam = PeriodicDecComplex::build(g_lam);
    let h = g_lam.hx();
    let mut u_lam = vec![0.0; g_lam.num_edges()];
    for i in 0..8 { for j in 0..8 { for k in 0..8 {
        u_lam[dec_lam.eid(0, i, j, k)] = (j as f64 * h).sin() * h;
    } } }
    let h_lam = estimate_field_holder_h(&dec_lam, &u_lam);
    let alpha_lam = frg_ward_alpha(h_lam);
    assert!(alpha_lam > 0.90 && landau_cusp_gate(alpha_lam, 0.01) < 1e-3, "Laminar alpha={alpha_lam}");

    // Kernel projection ||A * delta_theta||_2 == 0
    let constraints = [[1.0, 2.0, -1.0], [0.5, -1.0, 1.0]];
    let d_proj = project_into_kernel(&constraints, [0.3, -0.7, 1.1]);
    for row in &constraints {
        assert!((row[0] * d_proj[0] + row[1] * d_proj[1] + row[2] * d_proj[2]).abs() < 1e-14);
    }

    // 2. Real 3D Taylor-Green Vortex (8^3, Re=1600): real enstrophy growth + real Germano residual
    let core = LambCayleyCore::new(dec_lam);
    let mut u = vec![0.0; g_lam.num_edges()];
    for i in 0..8 { for j in 0..8 { for k in 0..8 {
        let (x, y, z) = (i as f64 * h, j as f64 * h, k as f64 * h);
        u[core.dec.eid(0, i, j, k)] = x.sin() * y.cos() * z.cos() * h;
        u[core.dec.eid(1, i, j, k)] = -x.cos() * y.sin() * z.cos() * h;
    } } }
    u = core.project_div_free(&u);
    let z0 = core.invariants(&u).enstrophy;
    let mut cal = OnlineCalibrator::new(1.5);
    let (mut z_max, mut germ_nonzero) = (z0, false);
    for _ in 0..16 {
        u = core.step_inviscid_cayley(&u, 0.08, 0.1, 8);
        u = core.apply_viscous_diffusion(&u, 0.08, 1.0 / 1600.0);
        let inv = core.invariants(&u);
        z_max = z_max.max(inv.enstrophy);
        let h_loc = estimate_field_holder_h(&core.dec, &u);
        let germ = compute_germano_residual_3d(&core.dec, &u);
        if germ[0].abs() > 1e-4 { germ_nonzero = true; }
        let omega_eddy = (2.0 * inv.enstrophy / (TAU * TAU * TAU)).sqrt();
        let u_rms = (2.0 * inv.energy / (TAU * TAU * TAU)).sqrt();
        cal.update(h_loc, omega_eddy, u_rms, germ, &[[1.0, 1.0, 1.0]], 0.08);
    }
    assert!(z_max > z0 * 1.02, "Real 3D TGV must exhibit enstrophy growth: z0={z0}, z_max={z_max}");
    assert!(germ_nonzero, "Real 3D Germano residual must be non-zero");
    assert!((0.35..=0.98).contains(&cal.alpha), "Online alpha out of physical range: {}", cal.alpha);
    assert!(cal.inv_tau_homeo < 2.0 * cal.omega_b, "Lyapunov passivity violated");
}

#[test]
fn oracle_o7_wall_lifting_stokes_rayleigh_ep3_and_unmasked_passivity() {
    let (rho, nu, omega, u0) = (1.0_f64, 1e-3_f64, 1.0_f64, 1.0_f64);
    let mut op = OustaloupHalfDerivative::new(1e-3 * omega, 1e3 * omega, 21);
    let (dt, exact_amp) = (0.005, rho * u0 * (nu * omega).sqrt());
    let mut max_err = 0.0_f64;
    for s in 1..=8000 {
        let t = s as f64 * dt;
        let tau_num = op.wall_shear_stress(u0 * (omega * t).sin(), dt, rho, nu);
        if t > 5.0 * TAU / omega { max_err = max_err.max((tau_num - exact_amp * (omega * t + FRAC_PI_4).sin()).abs() / exact_amp); }
    }
    assert!(max_err < 0.01, "Stokes-Rayleigh error >= 1%: {max_err}");
    assert!(non_singular_u_star(0.0, 2.5, 0.1, rho, nu) > 0.0);
    assert!((lighthill_vorticity_flux([0.0, 1.0, 0.0], [3.0, 0.0, 0.0], rho)[2] + 3.0).abs() < 1e-14);
    // Unmasked Sheaf Dual-Slack: negative passivity violation MUST be exposed (not clamped to 0!)
    let shear_grad = [[0.0, 4.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
    assert!(ep3_nonnormality(shear_grad) > 0.5 && ep3_nonnormality([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 0.0]]) < 1e-12);
    let passive = audit_wall_seam(0.2, 0.5, shear_grad, 0.42, 0.1, 0.05);
    assert!(passive.s_dual > 0.0 && passive.handoff_to_puzzle8);
    assert!(audit_wall_seam(0.9, 0.2, shear_grad, 0.1, 0.1, 0.05).s_dual < 0.0);
    // Non-zero 3D shear/vortical field Multivector13D check: non-zero u, strain, & non-zero exact DEC div
    let g = GridShape::cubic(6, TAU);
    let core = LambCayleyCore::new(PeriodicDecComplex::build(g));
    let h6 = g.hx();
    let mut u6 = vec![0.0; g.num_edges()];
    for i in 0..6 { for j in 0..6 { for k in 0..6 {
        let (x, y, z) = (i as f64 * h6, j as f64 * h6, k as f64 * h6);
        u6[core.dec.eid(0, i, j, k)] = (x.sin() * y.cos() + 0.4 * z.cos()) * h6;
        u6[core.dec.eid(1, i, j, k)] = (-0.6 * x.cos() * y.sin() + 0.3 * x.sin()) * h6;
        u6[core.dec.eid(2, i, j, k)] = (0.5 * y.sin() + 0.3 * z.sin()) * h6;
    } } }
    let mv = Multivector13D::extract(&core.dec, &core.star1, &u6, 1, 1, 1);
    let dec_div = -core.divergence(&u6)[core.dec.vid(1, 1, 1)] / h6.powi(3);
    assert!(mv.u.iter().any(|v| v.abs() > 0.1) && mv.strain_sym0.iter().any(|v| v.abs() > 0.1) && dec_div.abs() > 0.05);
    assert!((mv.div_u - dec_div).abs() < 1e-13, "Multivector13D div mismatch: {} vs {dec_div}", mv.div_u);
}
