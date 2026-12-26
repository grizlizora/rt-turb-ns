//! Non-tautological native Rust oracle evaluators (O8-O10) exposed via PyO3.

use pyo3::prelude::*;
use pyo3::types::PyDict;
use rt_turb_core::dec_topology::PeriodicDecComplex;
use rt_turb_core::fuel_meter::{BumplessField, ExecutionMode, FuelMeter};
use rt_turb_core::lamb_cayley::LambCayleyCore;
use rt_turb_core::lbm_hermite::{is_bdnk_causal, measure_lbm_acoustic_echo};
use rt_turb_core::so3_gauge::so3_exp;
use rt_turb_core::stitching_gauge::stitch_collar_beta1;
use rt_turb_core::zolotarev_chiral::ZolotarevSgnTable;
use rt_turb_core::{GridShape, SplitMix64};
use std::f64::consts::TAU;

#[pyfunction]
pub fn run_oracle_o8_o10(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let out = PyDict::new(py);
    let grid = GridShape::cubic(4, TAU);
    let dec = PeriodicDecComplex::build(grid);
    let core = LambCayleyCore::new(dec.clone());
    let mut rng = SplitMix64::new(42);
    let psi_a: Vec<f64> = (0..grid.num_edges()).map(|_| rng.next_normal()).collect();
    let psi_b: Vec<f64> = (0..grid.num_edges()).map(|_| rng.next_normal()).collect();
    let gammas = [2.75, -1.5, 0.8];
    let (s1, s2) = (core.star1.to_vec(), core.star2.to_vec());
    let st = stitch_collar_beta1(
        &dec, &s1, &s2, &psi_a, &psi_b, gammas,
        &[so3_exp([0.2, 0.0, 0.0]), so3_exp([0.0, 0.25, 0.0])],
    );
    out.set_item("o8_div_inf", st.div_inf)?;
    out.set_item("o8_circ_err", (st.circulations_glued[0] - gammas[0]).abs() / gammas[0])?;
    out.set_item("o8_energy_ok", st.energy_merged <= st.energy_before + 1e-12)?;

    let mut fm = FuelMeter::new(ExecutionMode::Sparse);
    for k in 0..20 { fm.observe(if k % 2 == 0 { 1.2 } else { 1.0 / 1.2 }, 1.0); }
    let (sig, sw0) = (fm.sigma(), fm.switches);
    for k in 0..50 { fm.observe(((if k % 2 == 0 { 0.7 } else { -0.7 }) * sig).exp(), 1.0); }
    let mut bf = BumplessField::new(psi_a, [1.25, -0.75, 0.5], 0.1);
    let (e0, m0) = (bf.total_energy(&dec, &s1, &s2), bf.net_momentum_i128(&dec, &s1, &s2));
    for _ in 0..100 { bf.switch_mode(&dec, &s1, &s2, 0.05); }
    let e1 = bf.total_energy(&dec, &s1, &s2);
    out.set_item("o9_chatter_switches", fm.switches - sw0)?;
    out.set_item("o9_de_rel", (e1 - e0).abs() / e0)?;
    out.set_item("o9_mom_zero_ulp", bf.net_momentum_i128(&dec, &s1, &s2) == m0)?;

    let k_csr = dec.k_curl.to_csr();
    let w_perp = core.project_div_free(&(0..grid.num_edges()).map(|_| rng.next_normal()).collect::<Vec<_>>());
    let (wp, wm) = ZolotarevSgnTable::build(0.05, 5.0, 8).chiral_split(&k_csr, &s1, &w_perp);
    let cross: f64 = wp.iter().zip(k_csr.matvec(&wm)).map(|(a, b)| a * b).sum();
    let hp: f64 = wp.iter().zip(k_csr.matvec(&wp)).map(|(a, b)| a * b).sum();
    let hm: f64 = wm.iter().zip(k_csr.matvec(&wm)).map(|(a, b)| a * b).sum();
    let echo_feq = measure_lbm_acoustic_echo(16, 0.01, 0.9, 4, false);
    let echo_lift = measure_lbm_acoustic_echo(16, 0.01, 0.9, 4, true);
    out.set_item("o10_chiral_ortho_err", cross.abs() / (hp.abs() + hm.abs()))?;
    out.set_item("o10_echo_ratio", echo_feq / echo_lift.max(1e-18))?;
    out.set_item("o10_bdnk_causal", is_bdnk_causal(4.0 / 3.0))?;
    Ok(out.unbind())
}
