"""
Deterministic verification suite for:
  ARR-2026-0W33X6V87M9N9TVA (Track BC)
  Convex Optimization & Nonsmooth Variational Geometry

Verifies Theorems 2.1, 3.1, 4.1, and 5.1 analytically, symbolically, and
numerically across extremal constructions and deterministic benchmark ensembles.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np

SEED = 20261500


# =============================================================================
# Theorem 2.1: Kantorovich-Sphere Relative-Error Inexact Gradient Descent
# =============================================================================
def thm21_delta_crit(mu: float, L: float) -> float:
    kap = L / mu
    return 2.0 * math.sqrt(kap) / (kap + 1.0)


def thm21_optimal_step(mu: float, L: float, delta: float) -> float:
    dc = thm21_delta_crit(mu, L)
    if delta >= dc:
        return 0.0
    kap = L / mu
    u_star = (delta / math.sqrt(1.0 - delta * delta)) * (kap - 1.0) / math.sqrt(kap)
    return (2.0 - u_star) / (mu + L)


def thm21_exact_rho_star(mu: float, L: float, delta: float) -> float:
    dc = thm21_delta_crit(mu, L)
    if delta >= dc:
        return 1.0
    kap = L / mu
    return ((kap - 1.0) / (kap + 1.0)) * math.sqrt(1.0 - delta * delta) + (
        2.0 * math.sqrt(kap) / (kap + 1.0)
    ) * delta


def thm21_exact_rho_alpha(alpha: float, mu: float, L: float, delta: float) -> float:
    """Exact worst-case ||x_{k+1} - x*|| / ||x_k - x*|| for fixed step alpha > 0."""
    A = 1.0 - 2.0 * alpha * mu * L / (mu + L)
    B = alpha * (alpha - 2.0 / (mu + L))
    # Endpoints t = mu and t = L
    val_mu = abs(1.0 - alpha * mu) + alpha * delta * mu
    val_L = abs(1.0 - alpha * L) + alpha * delta * L
    best = max(val_mu, val_L)
    if B < 0.0 and A > 0.0:
        B_abs = -B
        t_sq = (alpha * alpha * delta * delta * A) / (B_abs * (B_abs + alpha * alpha * delta * delta))
        if mu * mu <= t_sq <= L * L:
            val_int = math.sqrt(A * (1.0 + (alpha * alpha * delta * delta) / B_abs))
            best = max(best, val_int)
    return best


def thm21_naive_triangle_rho(alpha: float, mu: float, L: float, delta: float) -> float:
    return max(abs(1.0 - alpha * mu), abs(1.0 - alpha * L)) + alpha * delta * L


def thm21_2d_adversarial_ratio(alpha: float, mu: float, L: float, delta: float) -> float:
    """Construct the explicit 2D quadratic f(x1,x2) = (mu/2)x1^2 + (L/2)x2^2
    at x0 = (sqrt(L/(mu+L)), sqrt(mu/(mu+L))) (unit norm, ||g|| = sqrt(mu*L)),
    and choose the adversarial relative perturbation ||xi|| = delta ||g||."""
    x0 = np.array([math.sqrt(L / (mu + L)), math.sqrt(mu / (mu + L))])
    g = np.array([mu * x0[0], L * x0[1]])
    v = x0 - alpha * g
    norm_v = float(np.linalg.norm(v))
    norm_g = float(np.linalg.norm(g))
    if norm_v > 0.0:
        xi = -delta * norm_g * (v / norm_v)
    else:
        xi = np.array([delta * norm_g, 0.0])
    x1 = x0 - alpha * (g + xi)
    return float(np.linalg.norm(x1) / np.linalg.norm(x0))


def verify_theorem_21() -> Dict[str, Any]:
    rng = np.random.default_rng(SEED + 1)
    max_analytic_err = 0.0
    max_attainment_gap = 0.0
    rows = []

    for kap in [2.0, 10.0, 50.0, 100.0]:
        mu, L = 1.0, kap
        dc = thm21_delta_crit(mu, L)
        delta_naive_max = 1.0 / kap
        tol_ratio = dc / delta_naive_max

        for frac in [0.25, 0.50, 0.75]:
            d = frac * dc
            a_star = thm21_optimal_step(mu, L, d)
            rho_star = thm21_exact_rho_star(mu, L, d)
            rho_eval = thm21_exact_rho_alpha(a_star, mu, L, d)
            rho_2d = thm21_2d_adversarial_ratio(a_star, mu, L, d)
            rho_naive_at_opt = thm21_naive_triangle_rho(2.0 / (mu + L), mu, L, d)
            rho_naive_at_astar = thm21_naive_triangle_rho(a_star, mu, L, d)
            max_analytic_err = max(max_analytic_err, abs(rho_star - rho_eval))
            max_attainment_gap = max(max_attainment_gap, abs(rho_star - rho_2d))

            # Verify optimality over a dense grid of alphas
            grid_a = np.linspace(1e-4 / L, 2.2 / (mu + L), 500)
            grid_min = min(thm21_exact_rho_alpha(float(a), mu, L, d) for a in grid_a)
            assert rho_star <= grid_min + 1e-12

            # Verify no step contracts at delta = dc on 2D quadratic
            x0 = np.array([math.sqrt(L / (mu + L)), math.sqrt(mu / (mu + L))])
            g = np.array([mu * x0[0], L * x0[1]])
            g_orth = g - float(np.dot(g, x0)) * x0
            assert abs(np.linalg.norm(g_orth - g) / np.linalg.norm(g) - dc) < 1e-14
            for a_test in [1e-4, 0.1 / L, 1.0 / L, 2.0 / (mu + L)]:
                assert float(np.linalg.norm(x0 - a_test * g_orth)) >= 1.0 - 1e-14

            if frac == 0.50:
                rows.append({
                    "kappa": kap,
                    "delta_c": dc,
                    "delta_naive_max": delta_naive_max,
                    "tolerance_gain": tol_ratio,
                    "delta_half": d,
                    "alpha_star": a_star,
                    "rho_star": rho_star,
                    "rho_2d_attained": rho_2d,
                    "rho_naive_2_over_sum": rho_naive_at_opt,
                    "rho_naive_at_astar": rho_naive_at_astar,
                })

    # Random Monte Carlo check over 2,000 random (mu, L, delta, g in ball, xi)
    mc_violations = 0
    for _ in range(2000):
        mu = float(rng.uniform(0.5, 3.0))
        kap = float(10.0 ** rng.uniform(0.1, 2.5))
        L = mu * kap
        dc = thm21_delta_crit(mu, L)
        d = float(rng.uniform(0.01, 0.99)) * dc
        a = thm21_optimal_step(mu, L, d)
        rho = thm21_exact_rho_star(mu, L, d)
        # Sample random e and g in B(c e, r ||e||) in R^5
        e = rng.normal(size=5)
        e /= np.linalg.norm(e)
        c, r = 0.5 * (mu + L), 0.5 * (L - mu)
        z = rng.normal(size=5)
        z /= np.linalg.norm(z)
        rad = r * (float(rng.uniform(0.0, 1.0)) ** 0.2)
        g = c * e + rad * z
        xi_dir = rng.normal(size=5)
        xi_dir /= np.linalg.norm(xi_dir)
        xi = d * np.linalg.norm(g) * xi_dir
        ratio = float(np.linalg.norm(e - a * (g + xi)))
        if ratio > rho + 1e-12:
            mc_violations += 1

    assert max_analytic_err < 1e-13
    assert max_attainment_gap < 1e-13
    assert mc_violations == 0
    return {
        "max_analytic_err": max_analytic_err,
        "max_attainment_gap": max_attainment_gap,
        "mc_violations": mc_violations,
        "summary_rows": rows,
    }


# =============================================================================
# Theorem 3.1: Gradient-Flow (L0, L1)-Smooth Bregman Enclosure & Optimal Step
# =============================================================================
def thm31_psi(delta_g: float, M: float, L1: float) -> float:
    return delta_g / L1 - (M / (L1 * L1)) * math.log(1.0 + L1 * delta_g / M)


def thm31_canonical_rational_bregman(delta_g: float, M: float, L1: float) -> float:
    return (delta_g * delta_g) / (2.0 * (M + L1 * delta_g))


def thm31_optimal_step_norm(g: float, L0: float, L1: float) -> float:
    return math.log((L0 + 2.0 * L1 * g) / (L0 + L1 * g)) / L1


def thm31_optimal_descent(g: float, L0: float, L1: float) -> float:
    u = (L1 * g) / (L0 + L1 * g)
    return ((L0 + L1 * g) / (L1 * L1)) * ((1.0 + u) * math.log(1.0 + u) - u)


def thm31_clipped_quadratic_descent(g: float, L0: float, L1: float, c: float = 1.0) -> float:
    """Canonical c-radius quadratic majorant: on ||y-x|| <= c/L1,
    ||nabla^2 f|| <= e^c (L0 + L1 g), giving max step min(g/(e^c(L0+L1 g)), c/L1)."""
    M_c = math.exp(c) * (L0 + L1 * g)
    s = min(g / M_c, c / L1)
    return g * s - 0.5 * M_c * s * s


def verify_theorem_31() -> Dict[str, Any]:
    rng = np.random.default_rng(SEED + 2)
    L0, L1 = 1.0, 2.0
    # 1. Exact attainment on 1D convex exponential barrier f(x) = (L0/L1^2)(e^{L1 x} - L1 x - 1)
    max_exp_err = 0.0
    bregman_rows = []
    for z in [0.5, 1.0, 5.0, 10.0, 50.0, 200.0]:
        dg = z * L0 / L1
        x = math.log(1.0 + z) / L1
        f_x = (L0 / (L1 * L1)) * (math.exp(L1 * x) - L1 * x - 1.0)
        psi_val = thm31_psi(dg, L0, L1)
        rat_val = thm31_canonical_rational_bregman(dg, L0, L1)
        max_exp_err = max(max_exp_err, abs(f_x - psi_val))
        bregman_rows.append({
            "z": z,
            "exact_D_f": f_x,
            "psi_bound": psi_val,
            "canonical_rational": rat_val,
            "gain_ratio": psi_val / rat_val,
        })

    # 2. Multi-dimensional test on convex (L0, L1)-smooth sum of exponentials + quadratic
    # f(x) = sum_i (a_i / b_i^2)(e^{b_i x_i} + e^{-b_i x_i} - 2) + 0.5 * c_i x_i^2
    # For each coord, f_i''(t) = a_i (e^{b_i t} + e^{-b_i t}) + c_i <= (2 a_i + c_i) + b_i |f_i'(t)|
    d_dim = 8
    a_vec = rng.uniform(0.2, 1.0, size=d_dim)
    b_vec = rng.uniform(0.5, 1.5, size=d_dim)
    c_vec = rng.uniform(0.1, 0.5, size=d_dim)
    # Note: ||nabla^2 f(x)||_2 = max_i f_i''(x_i) <= max_i(2 a_i + c_i) + max_i(b_i) * max_i |f_i'(x_i)|
    # <= L0_md + L1_md ||nabla f(x)||_2
    L0_md = float(np.max(2.0 * a_vec + c_vec))
    L1_md = float(np.max(b_vec))

    def f_md(x: np.ndarray) -> float:
        return float(np.sum((a_vec / (b_vec ** 2)) * (np.exp(b_vec * x) + np.exp(-b_vec * x) - 2.0) + 0.5 * c_vec * x * x))

    def grad_md(x: np.ndarray) -> np.ndarray:
        return (a_vec / b_vec) * (np.exp(b_vec * x) - np.exp(-b_vec * x)) + c_vec * x

    md_bregman_violations = 0
    md_descent_violations = 0
    for _ in range(1000):
        x = rng.uniform(-2.5, 2.5, size=d_dim)
        y = rng.uniform(-2.5, 2.5, size=d_dim)
        gx, gy = grad_md(x), grad_md(y)
        D_xy = f_md(x) - f_md(y) - float(np.dot(gy, x - y))
        dg = float(np.linalg.norm(gx - gy))
        M_y = L0_md + L1_md * float(np.linalg.norm(gy))
        lb = thm31_psi(dg, M_y, L1_md)
        if D_xy + 1e-11 < lb:
            md_bregman_violations += 1
        gnorm = float(np.linalg.norm(gx))
        if gnorm > 1e-12:
            s_opt = thm31_optimal_step_norm(gnorm, L0_md, L1_md)
            x_next = x - s_opt * (gx / gnorm)
            dec_actual = f_md(x) - f_md(x_next)
            dec_lb = thm31_optimal_descent(gnorm, L0_md, L1_md)
            if dec_actual + 1e-11 < dec_lb:
                md_descent_violations += 1

    # 3. Descent comparison against c=1 clipped quadratic majorant
    descent_rows = []
    for ratio_g in [0.1, 1.0, 5.0, 20.0, 100.0, 1000.0]:
        g = ratio_g * L0 / L1
        d_opt = thm31_optimal_descent(g, L0, L1)
        d_quad = thm31_clipped_quadratic_descent(g, L0, L1, c=1.0)
        descent_rows.append({
            "L1_g_over_L0": ratio_g,
            "step_opt_L1": thm31_optimal_step_norm(g, L0, L1) * L1,
            "descent_opt": d_opt,
            "descent_quad_c1": d_quad,
            "gain_ratio": d_opt / d_quad,
        })

    assert max_exp_err < 1e-13
    assert md_bregman_violations == 0
    assert md_descent_violations == 0
    return {
        "max_exp_err": max_exp_err,
        "md_bregman_violations": md_bregman_violations,
        "md_descent_violations": md_descent_violations,
        "bregman_rows": bregman_rows,
        "descent_rows": descent_rows,
        "asymptotic_descent_gain": (2.0 * math.log(2.0) - 1.0) * 2.0 * math.e,
    }


# =============================================================================
# Theorem 4.1: Exact Bi-Sparse Simplex Pyramidal Width & Adaptive AFW Rate
# =============================================================================
def thm41_delta_bi_sq(s: int, s_star: int, d: int) -> float:
    assert 1 <= s <= d and 1 <= s_star <= d and d >= 2
    if s + s_star <= d:
        return 1.0 / s + 1.0 / s_star
    m = min(s, s_star, d // 2)
    return float(d) / float(m * (d - m))


def thm41_delta_loc_sq(s: int, d: int) -> float:
    return thm41_delta_bi_sq(s, d, d)


def thm41_ljj_global_sq(d: int) -> float:
    m = d // 2
    return float(d) / float(m * (d - m))


def verify_theorem_41() -> Dict[str, Any]:
    rng = np.random.default_rng(SEED + 3)

    # 1. Exhaustive exactness check over ALL (s, s*, d) for d in [2..16]
    # plus exact attainment vector construction
    max_att_err = 0.0
    mc_violations = 0
    for d in range(2, 17):
        for s in range(1, d + 1):
            for s_star in range(1, d + 1):
                # Brute-force discrete minimum over valid (p, q): 1<=p<=s, 1<=q<=s_star, p+q<=d
                brute = min(
                    1.0 / p + 1.0 / q
                    for p in range(1, s + 1)
                    for q in range(1, min(s_star, d - p) + 1)
                )
                formula = thm41_delta_bi_sq(s, s_star, d)
                assert abs(brute - formula) < 1e-14

                # Build attaining x, x*, g with |supp(x)|=s, |supp(x*)|=s_star?
                # Note: attainment occurs on a pair (p*, q*) with p*<=s, q*<=s*, p*+q*<=d.
                if s + s_star <= d:
                    p_opt, q_opt = s, s_star
                else:
                    m = min(s, s_star, d // 2)
                    p_opt, q_opt = (m, d - m) if m <= s else (d - m, m)
                e = np.zeros(d)
                e[:p_opt] = 1.0 / p_opt
                e[p_opt : p_opt + q_opt] = -1.0 / q_opt
                g = np.zeros(d)
                g[:p_opt] = 1.0
                g[p_opt : p_opt + q_opt] = -1.0
                # S = {0..s-1} contains {0..p_opt-1}
                gap = float(np.max(g[:s]) - np.min(g))
                dir_ip = float(np.dot(g, e)) / float(np.linalg.norm(e))
                ratio_sq = (gap / dir_ip) ** 2
                max_att_err = max(max_att_err, abs(ratio_sq - formula))

    # 2. Random simplex pairs (x, x*) + random gradients g in d=50
    d_test = 50
    for _ in range(1500):
        s = int(rng.integers(1, 20))
        s_star = int(rng.integers(1, 20))
        S_idx = rng.choice(d_test, size=s, replace=False)
        T_idx = rng.choice(d_test, size=s_star, replace=False)
        x = np.zeros(d_test)
        x[S_idx] = rng.dirichlet(np.ones(s))
        xs = np.zeros(d_test)
        xs[T_idx] = rng.dirichlet(np.ones(s_star))
        e = x - xs
        if np.linalg.norm(e) < 1e-12:
            continue
        g = rng.normal(size=d_test)
        ip = float(np.dot(g, e))
        if ip <= 0.0:
            g = -g
            ip = -ip
        gap = float(np.max(g[S_idx]) - np.min(g))
        lb = math.sqrt(thm41_delta_bi_sq(s, s_star, d_test)) * (ip / float(np.linalg.norm(e)))
        if gap + 1e-12 < lb:
            mc_violations += 1

    # 3. Live Away-Step Frank-Wolfe (AFW) run on a strongly convex non-diagonal sparse quadratic on Delta_200
    d_afw = 200
    s_star_afw = 5
    rng_afw = np.random.default_rng(SEED + 33)
    x_true = np.zeros(d_afw)
    x_true[:s_star_afw] = np.array([0.30, 0.25, 0.20, 0.15, 0.10])
    # Coupled PSD Hessian H = D + c * v v^T with eigenvalues in [mu_q, L_q] = [1.0, 4.0]
    diag_base = np.linspace(1.0, 3.0, d_afw)
    v_coup = rng_afw.normal(size=d_afw)
    v_coup /= np.linalg.norm(v_coup)
    H_mat = np.diag(diag_base) + 1.0 * np.outer(v_coup, v_coup)
    eigs_H = np.linalg.eigvalsh(H_mat)
    mu_q, L_q = float(eigs_H[0]), float(eigs_H[-1])
    # Shift linear term so x_true is the KKT minimizer on Delta_200:
    shift = np.zeros(d_afw)
    shift[s_star_afw:] = 0.08
    b_vec = H_mat @ x_true - shift
    f_star = float(0.5 * (x_true @ H_mat @ x_true) - np.dot(b_vec, x_true))

    x = np.zeros(d_afw)
    x[d_afw - 1] = 1.0  # start at worst vertex
    active = {d_afw - 1: 1.0}
    h0 = float(0.5 * (x @ H_mat @ x) - np.dot(b_vec, x)) - f_star

    emp_gaps = [h0]
    bi_bound = [h0]
    loc_bound = [h0]
    ljj_bound = [h0]
    support_sizes = [1]
    good_steps = 0
    drop_steps = 0

    for _ in range(300):
        g = H_mat @ x - b_vec
        s_fw = int(np.argmin(g))
        v_aw = max(active.keys(), key=lambda idx: g[idx])
        d_fw = np.zeros(d_afw)
        d_fw[s_fw] = 1.0
        d_fw -= x
        d_aw = x.copy()
        d_aw[v_aw] -= 1.0

        gap_fw = float(-np.dot(g, d_fw))
        gap_aw = float(-np.dot(g, d_aw))
        if gap_fw >= gap_aw:
            direction = d_fw
            gamma_max = 1.0
            is_away = False
        else:
            direction = d_aw
            a_v = active[v_aw]
            gamma_max = a_v / (1.0 - a_v) if a_v < 1.0 else 1.0
            is_away = True

        denom = float(direction @ (H_mat @ direction))
        num = float(-np.dot(g, direction))
        gamma = min(gamma_max, max(0.0, num / denom)) if denom > 1e-18 else 0.0

        s_k = len(active)
        x = x + gamma * direction
        is_drop = False
        if not is_away:
            if gamma >= 1.0 - 1e-15:
                active = {s_fw: 1.0}
            else:
                for k in list(active.keys()):
                    active[k] *= (1.0 - gamma)
                active[s_fw] = active.get(s_fw, 0.0) + gamma
        else:
            if gamma >= gamma_max - 1e-14:
                is_drop = True
                del active[v_aw]
                for k in list(active.keys()):
                    active[k] *= (1.0 + gamma)
            else:
                for k in list(active.keys()):
                    active[k] *= (1.0 + gamma)
                active[v_aw] -= gamma
        active = {k: v for k, v in active.items() if v > 1e-14}
        h_cur = max(0.0, float(0.5 * (x @ H_mat @ x) - np.dot(b_vec, x)) - f_star)
        emp_gaps.append(h_cur)
        support_sizes.append(len(active))

        if is_drop:
            drop_steps += 1
            bi_bound.append(bi_bound[-1])
            loc_bound.append(loc_bound[-1])
            ljj_bound.append(ljj_bound[-1])
        else:
            good_steps += 1
            c_bi = (mu_q * thm41_delta_bi_sq(s_k, s_star_afw, d_afw)) / (8.0 * L_q)
            c_loc = (mu_q * thm41_delta_loc_sq(s_k, d_afw)) / (8.0 * L_q)
            c_ljj = (mu_q * thm41_ljj_global_sq(d_afw)) / (8.0 * L_q)
            bi_bound.append(bi_bound[-1] * (1.0 - c_bi))
            loc_bound.append(loc_bound[-1] * (1.0 - c_loc))
            ljj_bound.append(ljj_bound[-1] * (1.0 - c_ljj))
            assert h_cur <= emp_gaps[-2] * (1.0 - c_bi) + 1e-13

    width_rows = []
    for (d_val, s_val, ss_val) in [(20, 2, 2), (100, 5, 5), (200, 5, 5), (1000, 5, 5), (1000, 10, 10)]:
        ljj_sq = thm41_ljj_global_sq(d_val)
        loc_sq = thm41_delta_loc_sq(s_val, d_val)
        bi_sq = thm41_delta_bi_sq(s_val, ss_val, d_val)
        width_rows.append({
            "d": d_val,
            "s": s_val,
            "s_star": ss_val,
            "ljj_sq": ljj_sq,
            "loc_sq": loc_sq,
            "bi_sq": bi_sq,
            "loc_gain": loc_sq / ljj_sq,
            "bi_gain": bi_sq / ljj_sq,
        })

    assert max_att_err < 1e-13
    assert mc_violations == 0
    return {
        "max_att_err": max_att_err,
        "mc_violations": mc_violations,
        "width_rows": width_rows,
        "afw_run": {
            "d": d_afw,
            "s_star": s_star_afw,
            "good_steps": good_steps,
            "drop_steps": drop_steps,
            "max_support_seen": max(support_sizes),
            "h0": h0,
            "h_final": emp_gaps[-1],
            "bi_bound_final": bi_bound[-1],
            "loc_bound_final": loc_bound[-1],
            "ljj_bound_final": ljj_bound[-1],
            "ljj_over_bi_final": ljj_bound[-1] / bi_bound[-1],
            "ljj_over_loc_final": ljj_bound[-1] / loc_bound[-1],
            "emp_gaps": emp_gaps,
            "bi_bound": bi_bound,
            "loc_bound": loc_bound,
            "ljj_bound": ljj_bound,
        },
    }


# =============================================================================
# Theorem 5.1: Thales-Ball Proximal Mapping Sandwich & Residual Contraction
# =============================================================================
def thm51_rho_eta(eta: float, mu: float, L: float) -> float:
    return max(abs(1.0 - eta * mu), abs(1.0 - eta * L))


def thm51_U_exact(eta: float, mu: float, L: float) -> float:
    eta_crit = math.sqrt(2.0 / (L * (mu + L)))
    if eta < eta_crit:
        num = 2.0 * math.sqrt(1.0 - eta * eta * mu * L)
        den = eta * math.sqrt(4.0 - eta * eta * (mu + L) * (mu + L))
        return num / den
    return L


def thm51_U_naive(eta: float, mu: float, L: float) -> float:
    return (1.0 + thm51_rho_eta(eta, mu, L)) / eta


def thm51_2d_subspace_attained_ratio(eta: float, mu: float, L: float) -> float:
    """Explicit 2D quadratic f(x1,x2) = (mu/2)x1^2 + (L/2)x2^2 + 1D subspace C
    achieving ||G_eta(x)|| / ||x - x*|| = U(eta; mu, L) exactly."""
    eta_crit = math.sqrt(2.0 / (L * (mu + L)))
    if eta >= eta_crit:
        # 1D quadratic f(x) = (L/2)x^2 with h=0 achieves ||G_eta(x)|| / ||x|| = L
        return L
    # Compute s_star in [mu^2, L^2]
    b_p = eta * eta + 2.0 * eta / (mu + L)
    b_m = eta * eta - 2.0 * eta / (mu + L)
    a_p = 1.0 + 2.0 * eta * mu * L / (mu + L)
    a_m = 1.0 - 2.0 * eta * mu * L / (mu + L)
    s_star = (b_m * b_m * a_p - b_p * b_p * a_m) / (b_p * b_m * (b_p - b_m))
    # Find unit e = (e1, e2) such that ||diag(mu, L) e||^2 = s_star:
    # mu^2 e1^2 + L^2 (1 - e1^2) = s_star => e1^2 = (L^2 - s_star) / (L^2 - mu^2)
    if L == mu:
        return 1.0 / eta
    e1_sq = max(0.0, min(1.0, (L * L - s_star) / (L * L - mu * mu)))
    e = np.array([math.sqrt(e1_sq), math.sqrt(1.0 - e1_sq)])
    w = np.array([mu * e[0], L * e[1]])
    u = e - eta * w
    # Thales circle center c = u/2, radius r = ||u||/2; maximize ||e - e+||
    # Optimal e+ = u/2 - r * (e - u/2) / ||e - u/2||
    c_vec = 0.5 * u
    r_val = 0.5 * float(np.linalg.norm(u))
    diff = e - c_vec
    e_plus = c_vec - r_val * (diff / float(np.linalg.norm(diff)))
    # Verify e_plus IS literally the orthogonal projection of u onto span(e_plus)!
    # Orthogonal projection condition: <u - e_plus, e_plus> = 0
    assert abs(float(np.dot(u - e_plus, e_plus))) < 1e-13
    # Verify prox_{iota_C}(u) = e_plus
    norm_ep = float(np.linalg.norm(e_plus))
    if norm_ep > 1e-14:
        proj = (float(np.dot(u, e_plus)) / (norm_ep * norm_ep)) * e_plus
    else:
        proj = np.zeros(2)
    assert float(np.linalg.norm(proj - e_plus)) < 1e-13
    G_eta = (e - proj) / eta
    return float(np.linalg.norm(G_eta) / np.linalg.norm(e))


def verify_theorem_51() -> Dict[str, Any]:
    rng = np.random.default_rng(SEED + 4)
    max_att_err = 0.0
    mc_violations = 0
    rows = []

    for kap in [2.0, 5.0, 10.0, 100.0]:
        mu, L = 1.0, kap
        for label, eta in [("1/L", 1.0 / L), ("2/(mu+L)", 2.0 / (mu + L))]:
            rho = thm51_rho_eta(eta, mu, L)
            beck_res = 1.0 + eta * L
            subopt_gain = (beck_res / rho) ** 2 if rho > 0 else float("inf")
            U_ex = thm51_U_exact(eta, mu, L)
            U_nv = thm51_U_naive(eta, mu, L)
            U_att = thm51_2d_subspace_attained_ratio(eta, mu, L)
            max_att_err = max(max_att_err, abs(U_ex - U_att))
            rows.append({
                "kappa": kap,
                "step_label": label,
                "eta": eta,
                "rho_eta": rho,
                "beck_factor": beck_res,
                "subopt_gain": subopt_gain,
                "U_exact": U_ex,
                "U_attained": U_att,
                "U_naive": U_nv,
                "U_gain": U_nv / U_ex,
            })

    # Monte Carlo test over 2,000 random composite problems (random PSD A with eigs in [mu,L] + L1/box/simplex prox)
    for _ in range(2000):
        mu = float(rng.uniform(0.5, 2.0))
        kap = float(10.0 ** rng.uniform(0.1, 2.0))
        L = mu * kap
        d = 6
        Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
        eigs = np.linspace(mu, L, d)
        A = Q @ np.diag(eigs) @ Q.T
        # Random shifted soft-thresholding h(x) = lam * ||x||_1 or box indicator
        mode = int(rng.integers(0, 3))
        eta = float(rng.uniform(0.2 / L, 1.95 / (mu + L)))
        x_star = np.zeros(d)
        if mode == 0:
            # h(x) = lam * ||x||_1, with grad f(0) = c, |c_i| <= lam so x*=0 is minimizer
            lam = float(rng.uniform(0.5, 2.0))
            c = rng.uniform(-lam, lam, size=d)
            x = rng.normal(size=d)
            g_x = A @ x + c
            u = x - eta * g_x
            x_plus = np.sign(u) * np.maximum(np.abs(u) - eta * lam, 0.0)
        elif mode == 1:
            # h(x) = indicator of random linear subspace passing through 0
            k_sub = int(rng.integers(1, d))
            P_mat, _ = np.linalg.qr(rng.normal(size=(d, k_sub)))
            x = rng.normal(size=d)
            g_x = A @ x
            u = x - eta * g_x
            x_plus = P_mat @ (P_mat.T @ u)
        else:
            # h(x) = indicator of non-negative orthant R_+^d, c >= 0 so x*=0 is minimizer
            c = rng.uniform(0.0, 2.0, size=d)
            x = np.abs(rng.normal(size=d))
            g_x = A @ x + c
            u = x - eta * g_x
            x_plus = np.maximum(u, 0.0)

        G = (x - x_plus) / eta
        G_norm = float(np.linalg.norm(G))
        e_norm = float(np.linalg.norm(x - x_star))
        if e_norm < 1e-12:
            continue
        rho = thm51_rho_eta(eta, mu, L)
        U_ex = thm51_U_exact(eta, mu, L)
        # Check residual v+ = G + (grad f(x+) - grad f(x)) = G + A(x+ - x)
        v_plus = G + A @ (x_plus - x)
        if float(np.linalg.norm(v_plus)) > rho * G_norm + 1e-11:
            mc_violations += 1
        # Check upper distance bound ||x - x*|| <= (eta + rho/mu) ||G||
        if e_norm > (eta + rho / mu) * G_norm + 1e-11:
            mc_violations += 1
        # Check lower distance bound (i.e. upper ratio ||G|| <= U_exact ||x - x*||)
        if G_norm > U_ex * e_norm + 1e-11:
            mc_violations += 1

    assert max_att_err < 1e-12
    assert mc_violations == 0
    return {
        "max_att_err": max_att_err,
        "mc_violations": mc_violations,
        "summary_rows": rows,
    }


def run_all() -> Dict[str, Any]:
    return {
        "seed": SEED,
        "theorem_21": verify_theorem_21(),
        "theorem_31": verify_theorem_31(),
        "theorem_41": verify_theorem_41(),
        "theorem_51": verify_theorem_51(),
    }


if __name__ == "__main__":
    res = run_all()
    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("ALL 4 THEOREMS VERIFIED ZERO VIOLATIONS!")
    print("Thm 2.1 (kap=100, d=dc/2):", [r for r in res["theorem_21"]["summary_rows"] if r["kappa"] == 100.0][0])
    print("Thm 3.1 (z=200 Bregman):", res["theorem_31"]["bregman_rows"][-1])
    print("Thm 3.1 (g_ratio=1000 Descent):", res["theorem_31"]["descent_rows"][-1])
    print("Thm 4.1 (d=1000, s=s*=5):", [r for r in res["theorem_41"]["width_rows"] if r["d"] == 1000 and r["s"] == 5][0])
    print("Thm 4.1 AFW run:", {k: v for k, v in res["theorem_41"]["afw_run"].items() if not isinstance(v, list)})
    print("Thm 5.1 (kap=100, 1/L & 2/(mu+L)):", [r for r in res["theorem_51"]["summary_rows"] if r["kappa"] == 100.0])
