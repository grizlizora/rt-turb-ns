//! Optimization Invariant Oracles:
//! 1) ChaosBandFilter + true bidirectional Coulomb-gauge BumplessField closure,
//! 2) True 3D active-brick Sparse LTS + halo-only LocalQecWorkspace + FRG alpha scaling.

use rt_turb_core::brick_tree::{brick_size_for_grid, BrickTree};
use rt_turb_core::chaos_band_filter::{detect_radius2_burst, ChaosBandFilter};
use rt_turb_core::engine_boundary::{build_tgv_edges, execute_bumpless_switch, quantized_momentum_hodge};
use rt_turb_core::fuel_meter::BumplessField;
use rt_turb_core::generic_closure::LogSpdStress;
use rt_turb_core::lamb_cayley::{LambCayleyCore, LambWorkspace};
use rt_turb_core::macro_step::RtTurbEngine;
use rt_turb_core::matrix_free_dec::apply_d1;
use rt_turb_core::online_calib::{frg_kolmogorov_h_eff, frg_ward_alpha};
use rt_turb_core::qec_dipole::{qec_dual_moat_local_bricks, LocalQecWorkspace};
use rt_turb_core::sparse_lts::{compute_brick_metrics, RadixQueue, SparseBrickReflux3D};
use rt_turb_core::{GridShape, SimConfig};
use std::f64::consts::TAU;

#[test]
fn test_chaos_band_filter_and_bidirectional_coulomb_bumpless_closure() {
    let g = GridShape::cubic(8, TAU);
    let core = LambCayleyCore::new_spectral_fast(g);
    let h = g.hx();
    let (mut u_low, mut u_hi) = (vec![0.0; g.num_edges()], vec![0.0; g.num_edges()]);
    for i in 0..8 {
        for j in 0..8 {
            for k in 0..8 {
                let (x, y, z) = (i as f64 * h, j as f64 * h, k as f64 * h);
                u_low[core.dec.eid(0, i, j, k)] = x.sin() * y.cos() * z.cos() * h;
                u_hi[core.dec.eid(0, i, j, k)] = 0.25 * (if (i + j + k) % 2 == 0 { 1.0 } else { -1.0 }) * h;
            }
        }
    }
    let (mut filt, mut u) = (ChaosBandFilter::new(g.num_edges()), vec![0.0; g.num_edges()]);
    for step in 0..4 {
        let sgn = if step % 2 == 0 { 1.0 } else { -1.0 };
        for idx in 0..u.len() { u[idx] = u_low[idx] + sgn * u_hi[idx]; }
        filt.apply_if_chaotic(&core.spectral, &mut u, 2);
    }
    assert!(filt.last_tau_t < 0.0 && filt.last_atten > 0.0);
    let low_proj: f64 = u.iter().zip(&u_low).map(|(a, b)| a * b).sum();
    let low_norm2: f64 = u_low.iter().map(|a| a * a).sum();
    assert!((low_proj / low_norm2 - 1.0).abs() < 1e-12);
    let hi_proj: f64 = u.iter().zip(&u_hi).map(|(a, b)| a * b).sum::<f64>().abs();
    assert!(hi_proj / u_hi.iter().map(|a| a * a).sum::<f64>() < 0.99);
    assert!(detect_radius2_burst(g, &vec![5.0; g.num_vertices()], 1.0) == g.num_vertices());

    let mut ws = LambWorkspace::new_for_grid(g);
    let mut u_tgv = core.project_div_free(&build_tgv_edges(&core.dec));
    for ui in u_tgv.iter_mut().take(g.num_vertices()) { *ui += 0.2 * h; }
    let mut s_log = LogSpdStress::isotropic(0.05);
    let mut bumpless = BumplessField::new(u_tgv.clone(), [0.0; 3], 0.05);
    let (e_before, m_before) = (
        core.invariants(&u_tgv).energy + s_log.subgrid_energy(),
        quantized_momentum_hodge(&u_tgv, &core.star1),
    );
    execute_bumpless_switch(&mut bumpless, &core, &mut ws, &mut u_tgv, &mut s_log, 1e-3);
    execute_bumpless_switch(&mut bumpless, &core, &mut ws, &mut u_tgv, &mut s_log, 1e-3);
    let e_after = core.invariants(&u_tgv).energy + s_log.subgrid_energy();
    assert!((e_after - e_before).abs() / e_before < 1e-12);
    assert_eq!(quantized_momentum_hodge(&u_tgv, &core.star1), m_before);
}

#[test]
fn test_radix_queue_3d_active_brick_sparse_lts_halo_qec_and_frg_alpha() {
    let mut rq = RadixQueue::new();
    for &(tick, id) in &[(8, 1), (0, 2), (4, 3), (2, 4), (0, 5)] { rq.push(tick, id); }
    let (mut prev, mut popped) = (0u32, 0usize);
    while let Some((t, _)) = rq.pop_min() { assert!(t >= prev); prev = t; popped += 1; }
    assert_eq!(popped, 5);

    let g = GridShape::cubic(16, TAU);
    assert_eq!(brick_size_for_grid(g), 4);
    assert_eq!(brick_size_for_grid(GridShape::cubic(64, TAU)), 8);
    let core = LambCayleyCore::new_spectral_fast(g);
    let mut tree = BrickTree::new(4, 4, 4, vec![[0, 0, 0]; 64]);
    let mut u = build_tgv_edges(&core.dec);
    let mut omega = vec![0.0; g.num_edges()];
    apply_d1(g, &u, &mut omega);
    let (mut stiff, mut flat, has_obs) = compute_brick_metrics(&tree, g, &omega, &[]);
    stiff[0] = 40.0;
    flat[0] = 5.0;
    tree.schedule_brick_levels(&stiff, &flat, &has_obs, 0.05, 2);
    assert!(tree.is_2_to_1_graded() && tree.t_levels[0] == 2 && tree.refractory[0] == 3);
    tree.schedule_brick_levels(&[0.1; 64], &[1.0; 64], &[false; 64], 0.05, 2);
    assert_eq!(tree.t_levels[0], 2);

    let mut lts = SparseBrickReflux3D::new(64, g.num_vertices());
    let u_before = u.clone();
    let m0 = quantized_momentum_hodge(&u, &core.star1);
    let (stepped, net) = lts.dispatch_active_slabs(&tree, g, &mut u, &core.star1, 0.02);
    assert!(stepped > 0 && net == [0, 0, 0]);
    assert_eq!(quantized_momentum_hodge(&u, &core.star1), m0, "3D Sparse LTS violated 0.0 ULP momentum!");
    let inactive_v = (14 * 16 + 14) * 16 + 14;
    assert_eq!(u[inactive_v], u_before[inactive_v], "Inactive brick should stay untouched during local sub-cycling");

    let mut qws = LocalQecWorkspace::new(g.num_vertices());
    let mut du = vec![0.0; g.num_edges()];
    let mut curl_du = vec![0.0; g.num_edges()];
    let mut u_q = u.clone();
    qec_dual_moat_local_bricks(&tree, g, &[0], &mut u_q, &core.star1, &mut qws);
    for ((d, &a), &b) in du.iter_mut().zip(&u_q).zip(&u) { *d = a - b; }
    apply_d1(g, &du, &mut curl_du);
    assert!(curl_du.iter().fold(0.0_f64, |m, &v| m.max(v.abs())) < 1e-14);

    let mut eng_obs = RtTurbEngine::new_tgv(SimConfig::new(GridShape::cubic(32, TAU), 3900.0, 42));
    assert!(eng_obs.set_obstacle_aabb([2.4, 2.4, 2.4], [3.6, 3.6, 3.6]) > 0);
    let rep_obs = eng_obs.step_macro_with_dt(Some(0.02));
    let f_mag = (rep_obs.obstacle_force[0].powi(2) + rep_obs.obstacle_force[1].powi(2) + rep_obs.obstacle_force[2].powi(2)).sqrt();
    assert!(rep_obs.div_inf < 1e-14 && rep_obs.k_c >= 8 && f_mag > 0.0 && eng_obs.heap_bytes() > 0);

    let a_lam = frg_ward_alpha(frg_kolmogorov_h_eff(1.0, 0.0, 0.0));
    let a_3900 = frg_ward_alpha(frg_kolmogorov_h_eff(0.95, 0.0, 1500.0));
    let a_37k = frg_ward_alpha(frg_kolmogorov_h_eff(0.95, 0.0, 14_500.0));
    let a_936k = frg_ward_alpha(frg_kolmogorov_h_eff(0.95, 0.0, 367_000.0));
    assert!((a_lam - 1.0).abs() < 1e-12 && a_3900 > a_37k && a_37k > a_936k);
}
