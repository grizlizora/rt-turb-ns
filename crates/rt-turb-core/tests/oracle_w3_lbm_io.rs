//! Wave 3 Oracle O10: Matrix-Free Zolotarev Chiral Split, 3D D3Q19 Hermite LBM Echo Reduction,
//! Live 6-Step Macro Pipeline, and Zarr v3 / x-fastest VTI / STL I/O Round-Trip.

use rt_turb_core::dec_topology::PeriodicDecComplex;
use rt_turb_core::io_vtk_zarr::{
    encode_arrow_flight_frame_header, parse_binary_stl, read_zarr_v3_field, write_vtk_vti,
    write_zarr_v3_field,
};
use rt_turb_core::lamb_cayley::LambCayleyCore;
use rt_turb_core::lbm_hermite::{is_bdnk_causal, measure_lbm_acoustic_echo};
use rt_turb_core::macro_step::RtTurbEngine;
use rt_turb_core::zolotarev_chiral::{zolotarev_sign_scalar, ZolotarevSgnTable};
use rt_turb_core::{GridShape, SimConfig, SplitMix64};
use std::f64::consts::TAU;

#[test]
fn oracle_o10_matrix_free_zolotarev_3d_lbm_and_zarr_vti_roundtrip() {
    assert!(is_bdnk_causal(4.0 / 3.0) && !is_bdnk_causal(1.0));
    assert!((zolotarev_sign_scalar(2.5, 0.1, 5.0, 8) - 1.0).abs() < 1e-6);

    let grid = GridShape::cubic(4, TAU);
    let dec = PeriodicDecComplex::build(grid);
    let core = LambCayleyCore::new(dec.clone());
    let mut rng = SplitMix64::new(17);
    let raw_w: Vec<f64> = (0..grid.num_edges()).map(|_| rng.next_normal()).collect();
    let w_perp = core.project_div_free(&raw_w);
    let zol = ZolotarevSgnTable::build(0.05, 5.0, 8);
    let k_csr = dec.k_curl.to_csr();
    let s1 = core.star1.to_vec();
    let (wp, wm) = zol.chiral_split(&k_csr, &s1, &w_perp);
    let cross: f64 = wp.iter().zip(k_csr.matvec(&wm)).map(|(a, b)| a * b).sum();
    let hp: f64 = wp.iter().zip(k_csr.matvec(&wp)).map(|(a, b)| a * b).sum();
    let hm: f64 = wm.iter().zip(k_csr.matvec(&wm)).map(|(a, b)| a * b).sum();
    assert!(hp > 0.0 && hm < 0.0, "Chiral sectors must have opposite helicity: hp={hp}, hm={hm}");
    let ortho_err = cross.abs() / (hp.abs() + hm.abs());
    assert!(ortho_err < 1e-3, "Matrix-free Zolotarev chiral orthogonality failed: {ortho_err}");

    let echo_feq = measure_lbm_acoustic_echo(16, 0.01, 0.9, 4, false);
    let echo_lift = measure_lbm_acoustic_echo(16, 0.01, 0.9, 4, true);
    let ratio = echo_feq / echo_lift.max(1e-18);
    assert!(ratio >= 20.0, "3D Pi_0^neq echo reduction < 20x: feq={echo_feq:.3e}, lift={echo_lift:.3e}, ratio={ratio:.1}");

    let mut eng = RtTurbEngine::new_tgv(SimConfig::new(grid, 1600.0, 7));
    for _ in 0..3 {
        let rep = eng.step_macro();
        assert!(rep.div_inf < 1e-12 && rep.energy.is_finite() && rep.bernstein_min > 0.0 && rep.lbm_neq_norm >= 0.0);
        assert_eq!(rep.momentum_drift_i128, 0);
    }
    let tmp = std::env::temp_dir().join("rt_turb_zarr_v3_test");
    let field: Vec<f64> = (0..grid.num_vertices()).map(|i| i as f64 * 0.25).collect();
    write_zarr_v3_field(&tmp, grid, &field).expect("write zarr");
    assert_eq!(read_zarr_v3_field(&tmp, grid).expect("read zarr"), field);
    let vti = std::env::temp_dir().join("rt_turb_xfast.vti");
    write_vtk_vti(&vti, grid, "idx", &field).expect("write vti");
    let vti_txt = std::fs::read_to_string(&vti).expect("read vti");
    assert!(vti_txt.contains("0.00000000e0 4.00000000e0"));
    assert_eq!(&encode_arrow_flight_frame_header(3, grid, 3)[0..4], b"RTNS");
    let mut stl = vec![0u8; 84 + 50];
    stl[80..84].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(parse_binary_stl(&stl).expect("valid STL").triangles.len(), 1);
}
