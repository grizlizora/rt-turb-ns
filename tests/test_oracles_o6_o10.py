"""Non-tautological Falsifiable Oracles O6-O10 via PyO3 native Rust core."""

from __future__ import annotations

from rt_turb_ns import _core


def test_oracles_o6_o7_online_calib_and_wall_lifting() -> None:
    res = dict(_core.run_oracle_o4_o7())
    # O6: Real 3D laminar Poiseuille + Real 8^3 3D TGV enstrophy growth + real Lyapunov passivity
    assert res["o6_alpha_lam"] > 0.90
    assert res["o6_g_cusp_lam"] < 1e-3
    assert res["o6_tgv_z_growth"] > 1.01
    assert 0.35 <= res["o6_tgv_alpha"] <= 0.98
    assert res["o6_lyap_ratio"] < 1.0

    # O7: Stokes-Rayleigh oscillating wall (< 1% error at dy_ext >= 10*delta_nu) + u_star > 0 at tau_w=0
    assert res["o7_stokes_rayleigh_err"] < 0.01
    assert res["o7_u_star_sep"] > 0.0


def test_oracles_o8_o9_o10_stitch_fuel_and_lbm_hermite() -> None:
    res = dict(_core.run_oracle_o8_o10())
    # O8: Non-commuting MERA + beta_1=3 QR-Hodge collar + Zolotarev chiral absorber
    assert res["o8_div_inf"] < 1e-13
    assert res["o8_circ_err"] < 1e-13
    assert res["o8_energy_ok"] is True

    # O9: Bumpless Sparse<->Dense FuelMeter: 0 chattering inside |y_n| < 0.8*sigma_n, 100 switches
    assert res["o9_chatter_switches"] == 0
    assert res["o9_de_rel"] < 1e-12
    assert res["o9_mom_zero_ulp"] is True

    # O10: Matrix-free Zolotarev COCG chiral orthogonality < 1e-3 + 3D D3Q19 Pi_0^neq >= 20x echo drop
    assert res["o10_chiral_ortho_err"] < 1e-3
    assert res["o10_echo_ratio"] >= 20.0
    assert res["o10_bdnk_causal"] is True
