# Exact Variational-Ball, Gradient-Flow, and Simplex Geometry in Convex Optimization

Reproducible verification suite and manuscript artifacts for **ARR-2026-0W33X6V87M9N9TVA** by Lluis Eriksson (Independent Researcher, Östersund, Sweden).

- **Paper page:** https://airr.science/papers/ARR-2026-0W33X6V87M9N9TVA/
- **License:** MIT (code), CC-BY-4.0 (manuscript)

## Theorems Verified

1. **Theorem 2.1 (Kantorovich-Sphere Relative-Error Inexact Gradient Descent):** Exact worst-case contraction $\rho^*(\kappa, \delta) = \sin(\theta_K + \arcsin\delta)$, optimal step size $\alpha^*(\mu, L, \delta)$, and exact breakdown threshold $\delta_c(\kappa) = \frac{2\sqrt{\kappa}}{\kappa+1}$ ($2\sqrt{\kappa}\times$ wider than the naive $1/\kappa$ triangle-inequality threshold).
2. **Theorem 3.1 (Gradient-Flow $(L_0, L_1)$-Smooth Bregman Enclosure & Optimal Exponential Step):** Exact $d$-dimensional gradient-flow Bregman lower bound $D_f(x, y) \ge \Psi_{L_0 + L_1\|\nabla f(y)\|, L_1}(\|\nabla f(x) - \nabla f(y)\|)$ (up to $2\times$ tighter than the canonical rational bound) and Grönwall-optimal step norm $s^* = \frac{1}{L_1}\ln\frac{L_0 + 2L_1 g}{L_0 + L_1 g}$ (up to $2.10\times$ larger per-step descent than the $c=1$ clipped quadratic envelope).
3. **Theorem 4.1 (Bi-Sparse Simplex Pyramidal Width & Adaptive Away-Step Frank–Wolfe):** Exact pyramidal width $\delta_{\mathrm{bi}}(s, s^*, d)$ strictly tightening Lacoste-Julien–Jaggi's global $\Delta_d$ constant by up to $100\times$ on sparse simplex iterates.
4. **Theorem 5.1 (Thales-Ball Proximal Gradient Mapping Sandwich & Residual Contraction):** Exact optimality residual bound $\operatorname{dist}(0, \partial F(x^+)) \le \rho(\eta)\|G_\eta(x)\|$ ($4\times$–$9\times$ tighter suboptimality than Beck/Nesterov), exact step-cancellation error bound $\|x - x^*\| \le \frac{1}{\mu}\|G_\eta(x)\|$ for $\eta \le \frac{2}{\mu+L}$, and exact Thales-ball mapping ratio $\|G_\eta(x)\| \le U(\eta; \mu, L)\|x - x^*\|$ attaining $\frac{2\sqrt{\kappa}}{\sqrt{3\kappa+1}}L$ at $\eta = 1/L$.

## Quick Start

```bash
python convex_geometry_suite.py
pytest -q
python generate_figures.py
```
