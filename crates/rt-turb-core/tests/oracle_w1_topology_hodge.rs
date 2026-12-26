//! Wave 1 Non-Tautological Falsifiable Oracles O1, O2, O3.

use rt_turb_core::bernstein_metric::{optimal_riemannian_metric, TrilinearBrickMap};
use rt_turb_core::brick_tree::BrickTree;
use rt_turb_core::dec_prolongation::Conforming2to1Prolongation;
use rt_turb_core::dec_topology::{unit_brick_p12, PeriodicDecComplex};
use rt_turb_core::lamb_cayley::LambCayleyCore;
use rt_turb_core::linalg_small::diag_scaled_condition_number;
use rt_turb_core::pullback_hodge::{nedelec_star1, raviart_thomas_star2};
use rt_turb_core::qec_dipole::{assemble_aniso_laplacian, qec_dual_moat_pair_sweep};
use rt_turb_core::qtt_superleaf::{factor_anisotropy, SuperLeafShape};
use rt_turb_core::semi_coarsening_amg::SemiCoarseningAmg;
use rt_turb_core::GridShape;
use std::f64::consts::{FRAC_PI_4, TAU};

#[test]
fn oracle_o1_dec_topology_2to1_torus_and_superleaf_aspect() {
    let p12 = unit_brick_p12();
    for (r, row) in p12.iter().enumerate() {
        for (c, &v) in row.iter().enumerate() {
            assert!((v - if r / 4 == c / 2 { 0.125 } else { 0.0 }).abs() < 1e-15);
        }
    }
    let prolong = Conforming2to1Prolongation::build(GridShape::cubic(2, TAU));
    let (err0, err1) = prolong.commutation_errors();
    assert!(err0 < 1e-14 && err1 < 1e-14);
    assert_eq!(prolong.fine.d1.matmul(&prolong.fine.d0).transpose().max_abs(), 0.0);
    assert_eq!(prolong.fine.d2.matmul(&prolong.fine.d1).transpose().max_abs(), 0.0);

    let k_t = prolong.pulled_back_k_curl();
    assert!(k_t.symmetry_error() < 1e-14 && k_t.matmul(&prolong.coarse.d0).max_abs() < 1e-14);

    for shape in [SuperLeafShape::new(2, 2, 2), SuperLeafShape::new(3, 2, 1), SuperLeafShape::new(4, 1, 1)] {
        for idx in 0..64 {
            let (ix, iy, iz) = shape.qtt_decode(idx);
            assert_eq!(shape.qtt_encode(ix, iy, iz), idx);
        }
    }
    // longer axes MUST get more bits, strictly reducing cell aspect ratio!
    let split = factor_anisotropy([100.0, 10.0, 1.0]);
    let (nx, _ny, nz) = split.leaf_shape.dims();
    assert!(split.leaf_shape.sx > split.leaf_shape.sz, "Long axis must get more bits");
    let cell_aspect = (100.0 / nx as f64) / (1.0 / nz as f64);
    assert!(cell_aspect < 100.0 / 4.0, "Super-leaf must reduce aspect ratio: {cell_aspect}");
    assert!(split.residual_stretch.iter().all(|&r| (1.0..2.0).contains(&r)));
    let mut tree = BrickTree::new(4, 4, 2, vec![[0, 0, 0]; 32]);
    tree.levels[0] = [4, 2, 0];
    tree.enforce_2_to_1_grading();
    assert!(tree.is_2_to_1_graded());
}

#[test]
fn oracle_o2_brick_hodge_spd_a100_bernstein_and_12cubed_amg() {
    let base = TrilinearBrickMap::rotated_anisotropic(100.0, 10.0, 1.0, FRAC_PI_4);
    let mut warp = [[0.0; 3]; 8];
    warp[7] = [0.2, 0.05, 0.02];
    let (map, alpha) = base.safe_update(&warp, 0.5);
    assert!(alpha > 0.0 && map.min_bernstein_coeff() > 0.0 && map.bernstein_log_barrier().is_finite());

    let mut inv_delta = [[0.0; 3]; 8];
    inv_delta[0] = [200.0, 20.0, 5.0];
    let bad = base.perturbed(&inv_delta, 1.0);
    assert!(bad.min_bernstein_coeff() <= 0.0 && bad.bernstein_log_barrier().is_infinite());

    let flat1: Vec<f64> = nedelec_star1(&map).iter().flatten().copied().collect();
    let (lmin1, _, k1) = diag_scaled_condition_number(&flat1, 12);
    assert!(lmin1 > 0.0 && k1 <= 36.0, "star1_NR kappa={k1}");

    let flat2: Vec<f64> = raviart_thomas_star2(&map).iter().flatten().copied().collect();
    let (lmin2, _, k2) = diag_scaled_condition_number(&flat2, 6);
    assert!(lmin2 > 0.0 && k2 <= 12.0, "star2_RT kappa={k2}");

    let m_star = optimal_riemannian_metric([[100.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 1.0]], 2.0);
    assert!(m_star[0][0] > m_star[2][2] && m_star[2][2] > 0.0);

    // Semi-Coarsening AMG on 12^3 AND 16^3 (4096 DOFs, zero OOB panic!) at A = 100
    for n_amg in [12usize, 16] {
        let grid = GridShape::new(n_amg, n_amg, n_amg, 100.0, 10.0, 1.0);
        let amg = SemiCoarseningAmg::build(assemble_aniso_laplacian(grid, [1.0, 100.0, 10_000.0]), 8);
        let rhs: Vec<f64> = (0..grid.num_vertices()).map(|i| ((i as f64) * 0.37).sin()).collect();
        let (_, iters, rel) = amg.solve_pcg(&rhs, 1e-8, 30);
        assert!(rel < 1e-8 && iters <= 28, "{n_amg}^3 AMG PCG failed at A=100: iters={iters}, rel={rel}");
    }
}

#[test]
fn oracle_o3_anisotropic_structural_cayley_qec_coboundary_and_viscous_abc() {
    // 1. Anisotropic grid (hx != hy != hz): structural E & H conservation (zero Gram-Schmidt!)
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
    // Verify QEC Dual-Moat coboundary: ||d1 * du_loc||_inf < 1e-14 (zero vorticity corruption!)
    let omega_before = core.dec.d1.matvec(&u);
    let u_pre_qec = u.clone();
    let s1 = core.star1.to_vec();
    let paired = qec_dual_moat_pair_sweep(grid, &mut u, &s1);
    assert!(paired > 0, "QEC sweep must pair opposite-sign divergence dipoles");
    let du_loc: Vec<f64> = u.iter().zip(&u_pre_qec).map(|(a, b)| a - b).collect();
    let d1_du = core.dec.d1.matvec(&du_loc).into_iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    assert!(d1_du < 1e-14, "QEC update corrupted vorticity: ||d1 du||={d1_du}");
    let omega_after = core.dec.d1.matvec(&u);
    let dw = omega_before.iter().zip(&omega_after).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    assert!(dw < 1e-14);

    u = core.project_div_free(&u);
    let inv0 = core.invariants(&u);
    assert!(inv0.energy > 1.0 && inv0.helicity.abs() > 0.1 && inv0.div_inf < 1e-13);
    let mut cur = u.clone();
    for _ in 0..60 { cur = core.step_inviscid_cayley(&cur, 0.04, 0.35, 24); }
    let inv1 = core.invariants(&cur);
    let disp = cur.iter().zip(&u).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
    assert!(disp > 1e-3, "Anisotropic non-Beltrami flow must evolve non-trivially: disp={disp}");
    assert!((inv1.energy - inv0.energy).abs() / inv0.energy < 1e-13);
    assert!((inv1.helicity - inv0.helicity).abs() / inv0.helicity.abs() < 1e-13 && inv1.div_inf < 1e-14);

    // 2. Exact viscous ABC Beltrami decay: ||u(t) - exp(-nu * lambda^2 * t) u(0)|| / ||u(0)|| < 1e-3
    let g_abc = GridShape::cubic(8, TAU);
    let core_abc = LambCayleyCore::new(PeriodicDecComplex::build(g_abc));
    let h = g_abc.hx();
    let mut u_abc = vec![0.0; g_abc.num_edges()];
    for i in 0..8 { for j in 0..8 { for k in 0..8 {
        let (x, y, z) = (i as f64 * h, j as f64 * h, k as f64 * h);
        u_abc[core_abc.dec.eid(0, i, j, k)] = (z.sin() + y.cos()) * h;
        u_abc[core_abc.dec.eid(1, i, j, k)] = (x.sin() + z.cos()) * h;
        u_abc[core_abc.dec.eid(2, i, j, k)] = (y.sin() + x.cos()) * h;
    } } }
    u_abc = core_abc.project_div_free(&u_abc);
    let u_abc0 = u_abc.clone();
    let (nu, dt, steps) = (0.02, 0.01, 15usize);
    for _ in 0..steps {
        let u_adv = core_abc.step_inviscid_cayley(&u_abc, 0.5 * dt, 0.25, 8);
        let u_visc = core_abc.apply_viscous_diffusion(&u_adv, dt, nu);
        u_abc = core_abc.step_inviscid_cayley(&u_visc, 0.5 * dt, 0.25, 8);
    }
    let decay = (-nu * (dt * steps as f64)).exp();
    let num: f64 = u_abc.iter().zip(&u_abc0).map(|(a, b)| (a - decay * b).powi(2)).sum::<f64>().sqrt();
    let den: f64 = u_abc0.iter().map(|b| b * b).sum::<f64>().sqrt();
    assert!(num / den < 1e-3, "Viscous ABC Beltrami decay err >= 1e-3: {}", num / den);
}
