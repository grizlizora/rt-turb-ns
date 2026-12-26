"""Falsifiable Oracles O1-O5 via PyO3 native Rust core."""

from __future__ import annotations

from rt_turb_ns import _core


def test_oracles_o1_o2_o3_topology_hodge_and_cayley() -> None:
    res = dict(_core.run_oracle_o1_o3())
    # O1: ||B1*B2||_inf == 0, P12 == 1/8, K_curl symmetric and K_curl*d0 == 0 on 2:1 torus
    assert res["o1_b1b2_inf"] == 0.0
    assert abs(res["o1_p12_val"] - 0.125) < 1e-15
    assert res["o1_k_sym_err"] < 1e-14
    assert res["o1_k_d0_err"] < 1e-14

    # O2: Strict SPD of star1_NR, star2_RT at A=100 (45 deg) + Bernstein barrier > 0
    assert res["o2_kappa_star1"] <= 36.0
    assert res["o2_kappa_star2"] <= 12.0
    assert res["o2_bernstein_min"] > 0.0

    # O3: Inviscid 3D TGV + ABC Beltrami (active Beltrami gate, tightened invariants)
    assert res["o3_de_rel"] < 1e-13
    assert res["o3_dh_rel"] < 1e-13
    assert res["o3_div_inf"] < 1e-14


def test_oracles_o4_o5_reflux_i128_and_antispwamping() -> None:
    res = dict(_core.run_oracle_o4_o7())
    # O4: 4D Multi-rate refluxing on 3 levels: 0.0 ULP i128 momentum + |dE|/E0 < 1e-12
    assert res["o4_mom_drift_i128"] == 0
    assert res["o4_de_rel"] < 1e-12

    # O5: FP32 KBN + -expm1 tracks 10^5 steps at lambda*dt=1e-5 (< 1e-5), while BF16 freezes!
    assert res["o5_kbn_err"] < 1e-5
    assert res["o5_bf16_err"] > 0.5
