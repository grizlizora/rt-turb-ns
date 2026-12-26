//! Wave 3 Non-Tautological Falsifiable Oracles O8 (MERA + beta_1=3 collar stitching)
//! and O9 (Bumpless Sparse<->Dense + FuelMeter hysteresis + CRT Ozaki-II).

use rt_turb_core::dec_topology::PeriodicDecComplex;
use rt_turb_core::fuel_meter::{ozaki_ii_crt_dot, BumplessField, ExecutionMode, FuelMeter};
use rt_turb_core::lamb_cayley::LambCayleyCore;
use rt_turb_core::mera_qtt_pdf::{
    lagrangian_desweep, mat3_mul, mat3_transpose, remez3_polar_ortho, spin3_align_rotation,
};
use rt_turb_core::stitching_gauge::{
    karcher_barycenter_so3, malvar_wilson_lot, so3_exp, stitch_collar_beta1,
};
use rt_turb_core::{GridShape, SplitMix64};
use std::f64::consts::TAU;

#[test]
fn oracle_o8_noncommuting_mera_beta3_collar_and_chiral_absorber() {
    let raw = [[1.4, 0.3, -0.2], [-0.1, 0.9, 0.4], [0.25, -0.35, 1.2]];
    let u_ortho = remez3_polar_ortho(raw, 12);
    let utu = mat3_mul(&mat3_transpose(&u_ortho), &u_ortho);
    for (i, row) in utu.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            assert!((v - if i == j { 1.0 } else { 0.0 }).abs() < 1e-13);
        }
    }
    let p0 = so3_exp([0.2, 0.0, 0.0]);
    let p1 = so3_exp([0.0, 0.25, 0.0]);
    let p2 = spin3_align_rotation([0.2, -0.3, 0.9]);
    let (mean, curv) = karcher_barycenter_so3(&[p0, p1, p2], &[1.0 / 3.0; 3]);
    assert!(curv > 1e-3 && (mat3_mul(&mat3_transpose(&mean), &mean)[0][0] - 1.0).abs() < 1e-12);
    for k in 0..10 {
        let (ca, cb) = malvar_wilson_lot(k as f64 / 9.0);
        assert!((ca * ca + cb * cb - 1.0).abs() < 1e-15);
    }

    let grid = GridShape::cubic(4, TAU);
    let dec = PeriodicDecComplex::build(grid);
    let core = LambCayleyCore::new(dec.clone());
    let mut rng = SplitMix64::new(42);
    let psi_a: Vec<f64> = (0..grid.num_edges()).map(|_| rng.next_normal()).collect();
    let psi_b: Vec<f64> = (0..grid.num_edges()).map(|_| rng.next_normal()).collect();
    let gammas = [2.75, -1.5, 0.8];
    let (s1, s2) = (core.star1.to_vec(), core.star2.to_vec());
    let res = stitch_collar_beta1(&dec, &s1, &s2, &psi_a, &psi_b, gammas, &[p0, p1]);
    assert!(res.div_inf < 1e-13, "div(u_glued) violated: {}", res.div_inf);
    for (a, &g) in gammas.iter().enumerate() {
        let err = (res.circulations_glued[a] - g).abs() / g.abs();
        assert!(err < 1e-13, "beta_1 cycle {a} circulation err: {err}");
    }
    assert!(res.energy_merged <= res.energy_before + 1e-12, "Energy grew on stitch");
    let deswept = lagrangian_desweep(&dec, &res.u_glued, 0.25);
    let shift_diff = deswept.iter().zip(&res.u_glued).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
    assert!(shift_diff > 1e-2, "lagrangian_desweep must shift non-zero mean flow: diff={shift_diff:.3e}");
    assert!(core.invariants(&deswept).div_inf < 1e-13, "lagrangian_desweep must preserve div=0");
}

#[test]
fn oracle_o9_bumpless_sparse_dense_fuel_meter_and_crt_ozaki() {
    let mut meter = FuelMeter::new(ExecutionMode::Sparse);
    for k in 0..20 { meter.observe(if k % 2 == 0 { 1.2 } else { 1.0 / 1.2 }, 1.0); }
    let (sigma, sw0) = (meter.sigma(), meter.switches);
    for k in 0..50 { meter.observe(((if k % 2 == 0 { 0.7 } else { -0.7 }) * sigma).exp(), 1.0); }
    assert_eq!(meter.switches, sw0, "FuelMeter chattered inside +-0.8*sigma_n!");
    assert!(meter.observe(100.0, 1.0) && meter.mode == ExecutionMode::Dense);
    assert!(meter.observe(0.001, 1.0) && meter.mode == ExecutionMode::Sparse);
    assert_eq!(meter.switches, sw0 + 2);

    let grid = GridShape::cubic(3, TAU);
    let dec = PeriodicDecComplex::build(grid);
    let core = LambCayleyCore::new(dec.clone());
    let mut rng = SplitMix64::new(99);
    let psi: Vec<f64> = (0..grid.num_edges()).map(|_| rng.next_normal()).collect();
    let mut field = BumplessField::new(psi, [1.25, -0.75, 0.5], 1e-3);
    let (s1, s2) = (core.star1.to_vec(), core.star2.to_vec());
    let e0 = field.total_energy(&dec, &s1, &s2);
    let m0 = field.net_momentum_i128(&dec, &s1, &s2);
    for step in 0..100 {
        field.switch_mode(&dec, &s1, &s2, 0.05);
        let expected = if step % 2 == 0 { ExecutionMode::Dense } else { ExecutionMode::Sparse };
        assert_eq!(field.mode(), expected, "BumplessField must actually toggle Sparse <-> Dense");
    }
    let e1 = field.total_energy(&dec, &s1, &s2);
    let m1 = field.net_momentum_i128(&dec, &s1, &s2);
    assert_eq!(m1, m0, "0.0 ULP net momentum violated across 100 Sparse<->Dense switches");
    assert!((e1 - e0).abs() / e0 < 1e-12, "Total energy drift: {}", (e1 - e0).abs() / e0);

    let a: Vec<f64> = (0..2048).map(|_| rng.next_normal()).collect();
    let b: Vec<f64> = (0..2048).map(|_| rng.next_normal()).collect();
    let exact: f64 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
    let oz = ozaki_ii_crt_dot(&a, &b);
    assert!((oz - exact).abs() / exact.abs().max(1.0) < 1e-6, "CRT Ozaki-II dot err too large: {oz} vs {exact}");
}
