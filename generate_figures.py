"""Generate publication-quality vector figures for Track BC (ARR-2026-0W33X6V87M9N9TVA)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from convex_geometry_suite import (
    thm21_delta_crit,
    thm21_exact_rho_star,
    thm21_naive_triangle_rho,
    thm31_psi,
    thm31_canonical_rational_bregman,
    thm31_optimal_descent,
    thm31_clipped_quadratic_descent,
    thm41_delta_bi_sq,
    thm41_delta_loc_sq,
    thm41_ljj_global_sq,
    thm51_U_exact,
    thm51_U_naive,
    thm51_rho_eta,
)

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)


def make_figures() -> None:
    res = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # ------------------------------------------------------------------
    # Figure 1: (a) Thm 2.1 Kantorovich-sphere contraction vs naive bound
    #           (b) Thm 3.1 (L0, L1)-smooth Bregman & optimal step gains
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.85), dpi=300)

    # Panel (a): kappa = 25, delta in [0, delta_c(25)]
    mu, L = 1.0, 25.0
    dc = thm21_delta_crit(mu, L)
    ds = np.linspace(0.0, dc * 0.995, 250)
    rho_ex = [thm21_exact_rho_star(mu, L, float(d)) for d in ds]
    rho_nv = [thm21_naive_triangle_rho(2.0 / (mu + L), mu, L, float(d)) for d in ds]

    ax1.plot(ds, rho_ex, color="#0B5394", lw=2.2, label=r"Thm. 2.1 exact $\rho^* = \sin(\theta_K + \arcsin\delta)$")
    ax1.plot(ds, rho_nv, color="#B45309", lw=1.8, ls="--", label=r"Naive triangle bound at $\alpha = 2/(\mu+L)$")
    ax1.axhline(1.0, color="#555555", lw=1.0, ls=":")
    ax1.axvline(1.0 / L, color="#B45309", lw=1.0, ls=":", alpha=0.8)
    ax1.axvline(dc, color="#0B5394", lw=1.1, ls=":", alpha=0.85)
    ax1.annotate(
        r"Naive breakdown $\delta = 1/\kappa$",
        xy=(1.0 / L, 1.0),
        xytext=(0.065, 1.24),
        arrowprops=dict(arrowstyle="->", color="#B45309", lw=0.9),
        fontsize=8.0,
        color="#B45309",
    )
    ax1.annotate(
        r"Exact $\delta_c = \frac{2\sqrt{\kappa}}{\kappa+1}$",
        xy=(dc, 1.0),
        xytext=(0.20, 0.935),
        arrowprops=dict(arrowstyle="->", color="#0B5394", lw=0.9),
        fontsize=8.2,
        color="#0B5394",
    )
    ax1.set_xlim(0.0, dc * 1.06)
    ax1.set_ylim(0.88, 1.38)
    ax1.set_xlabel(r"Relative gradient error tolerance $\delta$")
    ax1.set_ylabel(r"Worst-case contraction factor $\rho$")
    ax1.set_title(r"(a) Kantorovich-sphere inexact GD ($\kappa = 25$)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax1.grid(True, alpha=0.25)

    # Panel (b): Thm 3.1 exact gain ratios over canonical baselines
    zs = np.logspace(-1, 3, 250)
    L0, L1 = 1.0, 1.0
    breg_gain = [
        thm31_psi(float(z), L0, L1) / thm31_canonical_rational_bregman(float(z), L0, L1)
        for z in zs
    ]
    desc_gain = [
        thm31_optimal_descent(float(z), L0, L1)
        / thm31_clipped_quadratic_descent(float(z), L0, L1, c=1.0)
        for z in zs
    ]
    ax2.semilogx(zs, desc_gain, color="#0F766E", lw=2.2, label=r"Thm. 3.1(b) descent / $c=1$ clipped quadratic")
    ax2.semilogx(zs, breg_gain, color="#7C3AED", lw=2.0, ls="-.", label=r"Thm. 3.1(a) Bregman $\Psi$ / canonical rational")
    ax2.axhline(2.0 * (2.0 * math.log(2.0) - 1.0) * math.e, color="#0F766E", lw=0.9, ls=":", alpha=0.75)
    ax2.axhline(2.0, color="#7C3AED", lw=0.9, ls=":", alpha=0.75)
    ax2.text(140.0, 2.13, r"$2e(2\ln 2 - 1) \approx 2.100\times$", fontsize=8.0, color="#0F766E")
    ax2.text(280.0, 1.92, r"$2.000\times$", fontsize=8.0, color="#7C3AED")
    ax2.set_ylim(0.95, 2.26)
    ax2.set_xlabel(r"Dimensionless gradient scale $z = L_1 \Delta / M$ or $L_1 g / L_0$")
    ax2.set_ylabel("Tightening gain factor over baseline")
    ax2.set_title(r"(b) Exact $(L_0, L_1)$-smooth Bregman & descent gains")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax2.grid(True, which="both", alpha=0.22)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig1_inexact_gd_and_l0l1.pdf", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: (a) Thm 4.1 Bi-sparse AFW convergence certificate on Delta_200
    #           (b) Thm 5.1 Thales-ball proximal mapping upper ratio U(eta)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.85), dpi=300)

    afw = res["theorem_41"]["afw_run"]
    ks = np.arange(len(afw["emp_gaps"]))
    ax1.semilogy(ks, afw["ljj_bound"], color="#B91C1C", lw=1.8, ls="--", label="Lacoste-Julien–Jaggi global bound")
    ax1.semilogy(ks, afw["loc_bound"], color="#D97706", lw=1.9, ls="-.", label=r"Thm. 4.1 local support bound $\delta_{\mathrm{loc}}(s_k,d)$")
    ax1.semilogy(ks, afw["bi_bound"], color="#0B5394", lw=2.2, label=r"Thm. 4.1 bi-sparse bound $\delta_{\mathrm{bi}}(s_k,s^*,d)$")
    ax1.semilogy(ks, np.maximum(afw["emp_gaps"], 1e-12), color="#111827", lw=1.5, ls=":", label="Empirical AFW suboptimality $h_k$")
    ax1.set_xlabel("AFW iteration $k$")
    ax1.set_ylabel(r"Suboptimality $f(x_k) - f(x^*)$")
    ax1.set_title(r"(a) Adaptive AFW certificates on $\Delta_{200}$ ($s^* = 5$)")
    ax1.set_ylim(1e-7, 1.5 * afw["h0"])
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92)
    ax1.grid(True, which="both", alpha=0.22)

    # Panel (b): Thm 5.1 U(eta; mu=1, L=10) / L vs naive (1 + rho(eta))/(eta L)
    mu5, L5 = 1.0, 10.0
    eta_crit = math.sqrt(2.0 / (L5 * (mu5 + L5)))
    etas = np.linspace(0.55 / L5, 2.0 / (mu5 + L5), 250)
    u_ex = [thm51_U_exact(float(e), mu5, L5) / L5 for e in etas]
    u_nv = [thm51_U_naive(float(e), mu5, L5) / L5 for e in etas]

    ax2.plot(etas * L5, u_ex, color="#0B5394", lw=2.2, label=r"Thm. 5.1 exact Thales-ball $U(\eta)/L$")
    ax2.plot(etas * L5, u_nv, color="#B45309", lw=1.8, ls="--", label=r"Naive triangle $(1+\rho(\eta))/(\eta L)$")
    ax2.axvline(1.0, color="#6B7280", lw=0.9, ls=":")
    ax2.axvline(eta_crit * L5, color="#0B5394", lw=1.0, ls=":", alpha=0.85)
    ax2.scatter([1.0], [thm51_U_exact(1.0 / L5, mu5, L5) / L5], color="#0B5394", s=28, zorder=5)
    ax2.annotate(
        r"$\eta = 1/L$: $\frac{2\sqrt{\kappa}}{\sqrt{3\kappa+1}}$",
        xy=(1.0, thm51_U_exact(1.0 / L5, mu5, L5) / L5),
        xytext=(0.74, 1.48),
        arrowprops=dict(arrowstyle="->", color="#0B5394", lw=0.9),
        fontsize=8.2,
        color="#0B5394",
    )
    ax2.annotate(
        r"Phase transition $\eta_{\mathrm{crit}}$",
        xy=(eta_crit * L5, 1.0),
        xytext=(1.18, 2.05),
        arrowprops=dict(arrowstyle="->", color="#0B5394", lw=0.9),
        fontsize=8.0,
        color="#0B5394",
    )
    ax2.set_xlabel(r"Normalized step size $\eta L$")
    ax2.set_ylabel(r"Normalized mapping ratio $\|G_\eta(x)\| / (L \|x - x^*\|)$")
    ax2.set_title(r"(b) Thales-ball proximal mapping ratio ($\kappa = 10$)")
    ax2.set_ylim(0.92, 3.6)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax2.grid(True, alpha=0.25)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig2_afw_and_thales_prox.pdf", bbox_inches="tight")
    plt.close(fig)
    print("GENERATED BOTH VECTOR PDF FIGURES FOR TRACK BC!")


if __name__ == "__main__":
    make_figures()
