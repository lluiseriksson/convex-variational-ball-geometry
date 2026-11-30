import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from convex_geometry_suite import (
    verify_theorem_21,
    verify_theorem_31,
    verify_theorem_41,
    verify_theorem_51,
)


def test_theorem_21_kantorovich_inexact_gd():
    res = verify_theorem_21()
    assert res["max_analytic_err"] < 1e-13
    assert res["max_attainment_gap"] < 1e-13
    assert res["mc_violations"] == 0
    row100 = [r for r in res["summary_rows"] if r["kappa"] == 100.0][0]
    assert abs(row100["tolerance_gain"] - 200.0 / 101.0 * 10.0) < 1e-10
    assert row100["rho_star"] < 1.0
    assert row100["rho_naive_2_over_sum"] > 1.0


def test_theorem_31_gradient_flow_l0_l1():
    res = verify_theorem_31()
    assert res["max_exp_err"] < 1e-13
    assert res["md_bregman_violations"] == 0
    assert res["md_descent_violations"] == 0
    assert res["bregman_rows"][-1]["gain_ratio"] > 1.90
    assert res["descent_rows"][-1]["gain_ratio"] > 2.09
    assert abs(res["asymptotic_descent_gain"] - (2.0 * math.log(2.0) - 1.0) * 2.0 * math.e) < 1e-14


def test_theorem_41_bisparse_simplex_pyramidal_width():
    res = verify_theorem_41()
    assert res["max_att_err"] < 1e-13
    assert res["mc_violations"] == 0
    row1000 = [r for r in res["width_rows"] if r["d"] == 1000 and r["s"] == 5][0]
    assert abs(row1000["bi_gain"] - 100.0) < 1e-12
    assert row1000["loc_gain"] > 50.0
    assert res["afw_run"]["ljj_over_bi_final"] > 10.0


def test_theorem_51_thales_proximal_mapping_sandwich():
    res = verify_theorem_51()
    assert res["max_att_err"] < 1e-12
    assert res["mc_violations"] == 0
    row100_1L = [
        r for r in res["summary_rows"] if r["kappa"] == 100.0 and r["step_label"] == "1/L"
    ][0]
    assert row100_1L["subopt_gain"] > 4.0
    assert row100_1L["U_gain"] > 1.72
