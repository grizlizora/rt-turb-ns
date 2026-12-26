//! Matrix-free DEC exactness, Symanzik-4 cohomology, Gustavson SpGEMM,
//! Geometric AMG 16^3 A=100, 128^3 R2C FFT, and bit-deterministic 32^3 rayon oracles.

use rt_turb_core::dec_topology::PeriodicDecComplex;
use rt_turb_core::lamb_cayley::LambCayleyCore;
use rt_turb_core::macro_step::RtTurbEngine;
use rt_turb_core::matrix_free_dec::{apply_b1_m1, apply_b2, apply_d0, apply_d1};
use rt_turb_core::matrix_free_stencils::{apply_k_curl, apply_k_curl_sym4, apply_lap7_f64, apply_p12};
use rt_turb_core::qec_dipole::assemble_aniso_laplacian;
use rt_turb_core::semi_coarsening_amg::SemiCoarseningAmg;
use rt_turb_core::spectral_dec::{SpectralDec, SpectralWorkspace};
use rt_turb_core::{GridShape, HodgeDiag, SimConfig, SplitMix64};
use std::f64::consts::TAU;
use std::time::Instant;

fn max_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0_f64, f64::max)
}

#[test]
fn test_matrix_free_exact_equivalence_gustavson_spgemm_and_symanzik4() {
    let g = GridShape::new(4, 5, 6, TAU, 0.8 * TAU, 1.2 * TAU);
    let dec = PeriodicDecComplex::build(g);
    let core = LambCayleyCore::new(dec.clone());
    let mut rng = SplitMix64::new(2026);
    let phi: Vec<f64> = (0..g.num_vertices()).map(|_| rng.next_normal()).collect();
    let u: Vec<f64> = (0..g.num_edges()).map(|_| rng.next_normal()).collect();

    let (mut mf_d0, mut mf_b1, mut mf_d1, mut mf_b2) = (
        vec![0.0; g.num_edges()], vec![0.0; g.num_vertices()], vec![0.0; g.num_edges()], vec![0.0; g.num_edges()],
    );
    let s1 = core.star1.to_vec();
    apply_d0(g, &phi, &mut mf_d0);
    apply_b1_m1(g, &u, &s1, &mut mf_b1);
    apply_d1(g, &u, &mut mf_d1);
    apply_b2(g, &u, &mut mf_b2);
    assert!(max_diff(&mf_d0, &dec.d0.matvec(&phi)) < 1e-13);
    let m1u: Vec<f64> = u.iter().zip(&s1).map(|(a, b)| a * b).collect();
    assert!(max_diff(&mf_b1, &dec.d0.transpose().matvec(&m1u)) < 1e-13);
    assert!(max_diff(&mf_d1, &dec.d1.matvec(&u)) < 1e-13);
    assert!(max_diff(&mf_b2, &dec.d1.transpose().matvec(&u)) < 1e-13);

    let w = [1.5, 12.0, 100.0];
    let sp = assemble_aniso_laplacian(g, w);
    let csr = sp.to_csr();
    let csr_ref = csr.matvec(&phi);
    let mut mf_l0 = vec![0.0; g.num_vertices()];
    apply_lap7_f64(g, w, &phi, &mut mf_l0);
    let scale = csr_ref.iter().fold(1.0_f64, |m, &v| m.max(v.abs()));
    assert!(max_diff(&mf_l0, &csr_ref) / scale < 1e-14);
    let prod_sp = sp.matmul(&sp).matvec(&phi);
    let prod_csr = csr.matmul(&csr).matvec(&phi);
    let p_scale = prod_sp.iter().fold(1.0_f64, |m, &v| m.max(v.abs()));
    assert!(max_diff(&prod_sp, &prod_csr) / p_scale < 1e-13, "Gustavson CSR SpGEMM mismatch");

    let (mut mf_p12, mut mf_kc, mut buf, mut tmp) = (
        vec![0.0; g.num_edges()], vec![0.0; g.num_edges()], vec![0.0; g.num_edges()], vec![0.0; g.num_edges()],
    );
    apply_p12(g, &u, &mut mf_p12, &mut tmp);
    apply_k_curl(g, &u, &mut mf_kc, &mut buf, &mut tmp);
    assert!(max_diff(&mf_p12, &dec.p12.matvec(&u)) < 1e-13);
    assert!(max_diff(&mf_kc, &dec.k_curl.matvec(&u)) < 1e-13);

    let mut k4_d0 = vec![0.0; g.num_edges()];
    apply_k_curl_sym4(g, &mf_d0, &mut k4_d0, &mut tmp);
    assert!(k4_d0.iter().fold(0.0_f64, |m, &v| m.max(v.abs())) < 1e-13);
    let v: Vec<f64> = (0..g.num_edges()).map(|_| rng.next_normal()).collect();
    let (mut k4u, mut k4v) = (vec![0.0; g.num_edges()], vec![0.0; g.num_edges()]);
    apply_k_curl_sym4(g, &u, &mut k4u, &mut tmp);
    apply_k_curl_sym4(g, &v, &mut k4v, &mut tmp);
    let lhs: f64 = v.iter().zip(&k4u).map(|(a, b)| a * b).sum();
    let rhs: f64 = k4v.iter().zip(&u).map(|(a, b)| a * b).sum();
    assert!((lhs - rhs).abs() < 1e-12);
}

#[test]
fn test_geom_amg_16cubed_a100_and_128cubed_r2c_fft_non_panic() {
    let g16 = GridShape::cubic(16, TAU);
    let t0 = Instant::now();
    let amg = SemiCoarseningAmg::build_structured(g16, [1.0, 1.0, 100.0], 12);
    let setup_ms = t0.elapsed().as_secs_f64() * 1e3;
    let mut rng = SplitMix64::new(77);
    let mut b: Vec<f64> = (0..g16.num_vertices()).map(|_| rng.next_normal()).collect();
    let mean = b.iter().sum::<f64>() / b.len() as f64;
    for v in &mut b { *v -= mean; }
    let mut ws = amg.make_workspace();
    let (_, iters, rel) = amg.solve_pcg_ws(&b, None, 1e-9, 60, &mut ws);
    assert!(setup_ms < 5.0, "Geometric AMG setup too slow: {setup_ms:.3} ms");
    assert!(iters <= 8 && rel < 1e-9, "Geometric AMG failed: iters={iters}, rel={rel:.3e}");

    let g128 = GridShape::cubic(128, TAU);
    let (h, nv) = (g128.hx(), g128.num_vertices());
    let spec = SpectralDec::new(g128, [h, h, h]);
    let star1_h = HodgeDiag::Uniform([h, h, h], nv);
    let mut u = vec![0.0; g128.num_edges()];
    for i in 0..128 {
        let sx = (i as f64 * h).sin();
        for j in 0..128 {
            let cy = (j as f64 * h).cos();
            let base = (i * 128 + j) * 128;
            for k in 0..128 { u[base + k] = sx * cy * (k as f64 * h).cos() * h; }
        }
    }
    let (mut out, mut rhs, mut scr) = (vec![0.0; g128.num_edges()], vec![0.0; nv], vec![0.0; g128.num_edges()]);
    let mut sws = SpectralWorkspace::new(g128);
    spec.project_div_free_fused_into_ws(&u, &star1_h, [0.0; 3], &mut out, &mut rhs, &mut scr, &mut sws);
    rt_turb_core::matrix_free_dec::apply_b1_m1_hodge(g128, &out, &star1_h, &mut rhs);
    let div_inf = rhs.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
    assert!(div_inf < 1e-14, "128^3 R2C projection div_inf={div_inf:.3e}");
}

#[test]
fn test_bit_deterministic_multithread_32cubed_and_nonuniform_amg_fallback() {
    let run_with_threads = |n_threads: usize| -> (Vec<f64>, f64, i128) {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(n_threads).build().expect("pool");
        pool.install(|| {
            let mut eng = RtTurbEngine::new_tgv(SimConfig::new(GridShape::cubic(32, TAU), 1600.0, 42));
            let rep = eng.step_macro_with_dt(Some(0.02));
            (eng.u, rep.div_inf, rep.momentum_drift_i128)
        })
    };
    let (u1, d1, m1) = run_with_threads(1);
    let (u4, d4, m4) = run_with_threads(4);
    assert_eq!(u1, u4, "32^3 execution must be bit-identical across 1 vs 4 threads!");
    assert!(d1 < 1e-14 && d4 < 1e-14 && m1 == 0 && m4 == 0);

    let g = GridShape::cubic(6, TAU);
    let dec = PeriodicDecComplex::build_lightweight(g);
    let mut star1 = vec![g.hx(); g.num_edges()];
    for (idx, s) in star1.iter_mut().enumerate() { *s *= 1.0 + 0.25 * (idx as f64 * 0.31).sin(); }
    let core_var = LambCayleyCore::from_metric(dec, star1, vec![1.0 / g.hx(); g.num_edges()]);
    assert!(!core_var.use_spectral && core_var.amg.is_some());
    let mut rng = SplitMix64::new(55);
    let raw: Vec<f64> = (0..g.num_edges()).map(|_| rng.next_normal()).collect();
    let proj = core_var.project_div_free(&raw);
    assert!(core_var.invariants(&proj).div_inf < 1e-12);
}
