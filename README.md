# dynamic-portfolio-inversion

Domain-agnostic convex optimization library in Python for inferring latent, time-varying portfolio weights from aggregate fund returns and factor benchmarks under collinear fixed-income curves, asynchronous `T+1` stale pricing, heavy-tailed noise, and unfunded derivative overlays.

[![CI](https://github.com/ivheredia/dynamic-portfolio-inversion/actions/workflows/ci.yml/badge.svg)](https://github.com/ivheredia/dynamic-portfolio-inversion/actions/workflows/ci.yml)
[![Coverage: 100% branch](https://img.shields.io/badge/coverage-100%25_branch-0D9488)](docs/BENCHMARKS.md)
[![Typing: mypy --strict](https://img.shields.io/badge/typing-mypy_--strict-0F172A)](pyproject.toml)
[![Python: 3.12 | 3.13](https://img.shields.io/badge/python-3.12_%7C_3.13-3B6998)](pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-64748B)](LICENSE)

![Collinear Yield-Curve & FX Forward Overlay Recovery](docs/assets/fig1_portfolio_share_vs_naive.svg)

*Figure 1. Out-of-sample portfolio recovery across 36 evaluation periods (seed 2026) comparing classical monthly RBSA (Panel A) against causal dynamic CovBlend + Auto-MAD Huber + 2-day block inversion (Panel B): each upper sub-panel plots a 100% stacked area chart of the six funded sleeves ordered by maturity/risk ladder—making adjacent collinear bond substitutions immediately visible—and marks the P26 tactical regime shift (shifting Long and Mid Gov. Bonds (-11 pp, -2 pp) into Global Equities (+8 pp), Inflation-Linked Bonds (+4 pp), and Cash / T-Bills (+1 pp), while flipping the unfunded FX Forward Overlay from +4% to -3%).*

> **60-Second Visual Contrast (`seed=2026`, $\kappa(\Sigma) \approx 4{,}860$):** Classical monthly return-based style analysis (top) hallucinates **`57.90 pp/period`** of phantom collinear weight oscillation across adjacent bond buckets, whereas causal dynamic `CovBlend` + Auto-MAD Huber + `2`-day block inversion with online walk-forward `OOS-CV` and `LM-HAC` break adaptation (bottom) cuts weight MAE by **64.7%** (`6.43 pp` $\to$ `2.27 pp`, `OOS Adj. R2 = 0.9347`) and suppresses phantom oscillation below true buy-and-hold drift turnover (**`2.95 pp` vs. `4.56 pp` true**) while recovering all six funded sleeves, the `P26` tactical regime shift, and the unfunded `FX Forward Overlay`.

---

## Mathematical Problem Formulation

Classical return-based style analysis estimates portfolio weights independently on short rolling windows via constrained quadratic programming. In institutional multi-asset markets, independent window regressions break down under four structural frictions:

1. **Severe Fixed-Income Yield-Curve Collinearity:** Adjacent sovereign, inflation-linked, and corporate duration buckets exhibit covariance condition numbers $\kappa(\Sigma) \in [10^3, 10^4]$, amplifying minor return noise into `50–75 pp` of phantom period-to-period weight oscillation (Sharpe, 1992; Lobosco & DiBartolomeo, 1997; ter Horst, Nijman, & de Roon, 2004).
2. **Asynchronous $T+1$ Stale Pricing & Illiquidity Smoothing:** Less liquid long-duration and credit instruments partially reflect prior-day valuations in daily net asset values, inducing serial correlation and downward attenuation bias in contemporaneous 1-day factor loadings (Scholes & Williams, 1977; Dimson, 1979; Getmansky, Lo, & Makarov, 2004).
3. **Heavy-Tailed Return Innovations & Isolated NAV Outliers:** Fat-tailed market shocks and isolated valuation glitches distort quadratic least-squares surfaces unless bounded by a linear-tail M-estimator (Huber, 1964).
4. **Time-Varying Tactical Allocations, Simplex Drift & Unfunded Overlays:** Portfolio weights evolve across rebalances and drift endogenously on the funded simplex between period cuts, while unfunded derivative overlays contribute return exposure outside the funded capital budget (Fung & Hsieh, 1997; Swinkels & Van der Sluis, 2006; Mamaysky, Spiegel, & Zhang, 2008).

Let $X \in \mathbb{R}^{T \times K}$ denote daily benchmark returns and $y \in \mathbb{R}^T$ denote daily fund returns across $K$ instruments partitioned into funded sleeves $\mathcal{F} \subseteq \lbrace 1, \dots, K \rbrace$ and unfunded overlays $\mathcal{U} = \lbrace 1, \dots, K \rbrace \setminus \mathcal{F}$. At period $m$ ending at trading day $e_m$, a trailing window of $W$ trading days carries normalized exponential decay weights $\omega_i \propto 2^{-(W-i)/h}$ for $i = 1, \dots, W$ (with $\sum _ {i=1}^W \omega_i = 1$ and half-life $h > 0$). To mitigate nonsynchronous stale-pricing attenuation, the window is aggregated into $B_m$ overlapping $k$-day compounded return blocks normalized to daily variance scale,

$$
y_b^{(k)} = \frac{1}{\sqrt{k}}\left(\prod_{j=0}^{k-1}(1 + y_{t_b + j}) - 1\right), \qquad X_{b,i}^{(k)} = \frac{1}{\sqrt{k}}\left(\prod_{j=0}^{k-1}(1 + X_{t_b + j, i}) - 1\right),
$$

with normalized block weights $\tilde{\omega} _ b \ge 0$ (where $\sum _ {b=1}^{B_m} \tilde{\omega} _ b = 1$, reducing to $B_m = W$ and $\tilde{\omega} _ b = \omega_b$ for $k = 1$) and percentage return scale $s = 100$. At each period $m$, the estimator solves the strictly causal convex program

$$
\begin{aligned}
\hat{w}_m = \arg\min_{w \in \mathbb{R}^K,\thinspace \xi \ge 0} \quad & \sum_{b=1}^{B_m} \tilde{\omega}_b \thinspace \rho_{\delta_m}\Bigl(s \bigl(y_b^{(k)} - X_b^{(k)\top} w\bigr)\Bigr) + \lambda_m (w - \hat{w}_{m-1})^\top M_m (w - \hat{w}_{m-1}) \\
& + \gamma \lVert w - w_0 \rVert_2^2 + \sum_{p \in \mathcal{P}_m} \psi_p (a_p^\top w - \mu_p)^2 + \sum_{c \in \mathcal{K}_m} \tau_c \left(s \xi_c + \tfrac{1}{2}(s \xi_c)^2\right)
\end{aligned}
$$

subject to linear budget and box constraints $A _ {\text{eq}} w = b _ {\text{eq}}$ (such as $\sum _ {i \in \mathcal{F}} w_i = 1$), $G _ {\text{ineq}} w \le h _ {\text{ineq}}$, and second-order cone risk bounds $\lVert L_c (w - w _ {c,0}) \rVert _ 2 \le \sigma_c + \xi_c$ for $c \in \mathcal{K} _ m$ (with $\xi_c \equiv 0$ for hard cones and $\xi_c \ge 0$, $\tau_c > 0$ for soft-slack cones; Lobo, Vandenberghe, Boyd, & Lebret, 1998), solved to interior-point optimality via Clarabel (Goulart & Chen, 2026; quadratic baselines cross-checked against OSQP, Stellato et al., 2020):

- **Outlier-Robust Huber Loss ($\rho _ {\delta_m}$):** $\rho _ {\delta_m}(e) = e^2$ for $|e| \le \delta_m$ and $2\delta_m |e| - \delta_m^2$ for $|e| > \delta_m$ (converging smoothly to weighted least squares as $\delta_m \to \infty$), with threshold $\delta_m = 1.345 \times 1.4826 \times \text{MAD}(e_m^{(0)})$ calibrated at 95% asymptotic Gaussian efficiency from trailing percentage residuals $e_m^{(0)}$ (Huber, 1964).
- **Shrinkage-Blended Turnover Metric ($M_m$):** $M_m = (1 - \eta_m)(H_m / \bar{h} _ m) + \eta_m I_K$, where $H_m = s^2 \sum _ {b=1}^{B_m} \tilde{\omega} _ b X_b^{(k)} X_b^{(k)\top}$ is the weighted block Gram matrix, $\bar{h} _ m = \frac{1}{K}\text{tr}(H_m)$, $\lambda_m \ge 0$ governs temporal coupling to $\hat{w} _ {m-1}$, and $\eta_m \in (0, 1]$ is the linear shrinkage intensity toward the identity $I_K$ (Ledoit & Wolf, 2004).
- **Kish-Scaled Linear Gaussian Priors ($\mathcal{P} _ m$) & Anchor Ridge ($\gamma, w_0$):** Soft linear beliefs $a_p^\top w \sim \mathcal{N}(\mu_p, \sigma_p^2)$ enter with precision $\psi_p = \nu_p (s \hat{\sigma} _ {\varepsilon,m})^2 / (W _ {\text{eff},m} \sigma_p^2)$, where $\nu_p \ge 0$ is an optional prior weight multiplier, $\hat{\sigma} _ {\varepsilon,m}$ is the causal normal-consistent MAD residual scale, and $W _ {\text{eff},m} = (\sum _ {i=1}^W \omega_i)^2 / \sum _ {i=1}^W \omega_i^2 = 1 / \sum _ {i=1}^W \omega_i^2$ is the unique-day Kish effective sample size (Kish, 1965); $\gamma \ge 0$ optionally shrinks $w$ toward a fixed anchor vector $w_0 \in \mathbb{R}^K$.
- **Soft-Slack Second-Order Risk Cones ($\mathcal{K} _ m$):** Ellipsoidal volatility or tracking-error bounds $\lVert L_c (w - w _ {c,0}) \rVert _ 2 \le \sigma_c + \xi_c$ with factor $L_c^\top L_c = \Sigma_c$, reference center $w _ {c,0}$, and risk budget $\sigma_c > 0$. Setting $\xi_c \equiv 0$ enforces a hard cone; allowing $\xi_c \ge 0$ with penalty $\tau_c > 0$ adds an exact $L_1 + L_2$ soft-slack penalty $\tau_c (s\xi_c + \tfrac{1}{2}(s\xi_c)^2)$ whose nonzero linear $L_1$ slope ($\tau_c s > 0$) keeps $\xi_c = 0$ exact whenever $\sigma_c$ is feasible and $\tau_c s$ exceeds the hard-cone dual multiplier (unconditionally when $\sigma_c$ is non-binding), while preventing `PrimalInfeasible` solver crashes during extreme volatility surges.
- **Causal Online Self-Tuning & Break Gating:** At periodic intervals, 1-step-ahead walk-forward Huber out-of-sample cross-validation over strictly completed past periods selects $(\lambda_m, \eta_m)$, while an HC2-studentized (MacKinnon & White, 1985), MAD-Winsorized Newey–West HAC Lagrange Multiplier break test (Newey & West, 1987) temporarily relaxes $\lambda_m$ during genuine tactical regime shifts.

> **Online Auto-Calibration vs. User-Configurable Structural Arguments:** Dynamic regularization quantities—turnover penalty $\lambda_m$, covariance shrinkage intensity $\eta_m$, rolling Huber threshold $\delta_m$, normal-consistent residual scale $\hat{\sigma} _ {\varepsilon,m}$, and HAC structural-break relaxation—are calibrated online at period $m$ strictly from past observable returns $(X, y)$ (**blind to unobserved true holdings $w_m^\ast$**). Structural window and test settings ($W$, $h$, $k$, cross-validation search grids, and nominal break significance $\alpha$) are user-configurable API arguments; in the benchmark suite below, they are held constant at their default institutional values ($W = 126$ trading days, $h = 35$ trading days, $k = 2$ days) across all seeds and regimes rather than retuned per seed.

---

## Primary Public API

- **`invert_rolling`:** Causal multi-period rolling engine supporting custom period cuts, pre-evaluation warm-start, overlapping $k$-day block compounding, 1-step-ahead out-of-sample diagnostics, and automatic online self-tuning (`lam_turn="auto"`).
- **`invert_window`:** Unified single-window solver for Auto-MAD Huber, quadratic L2, L1-turnover, and second-order cone risk-constrained portfolio inversion via `Clarabel` (with `OSQP`, `CVXOPT`, and `SciPy` verification backends).
- **`LinearConstraints.from_bounds`:** Ergonomic builder for elementwise box bounds and funded-sleeve budget conservation, $\sum _ {i \in \mathcal{F}} w_i = 1$, alongside unfunded derivative overlays.
- **`GaussianLinearPrior`:** Soft Bayesian linear belief $a_p^\top w \sim \mathcal{N}(\mu_p, \sigma_p^2)$ with automatic Kish effective sample-size scaling and normal-consistent MAD residual noise calibration.
- **`ConicRiskConstraint`:** Hard or exact $L_1 + L_2$ soft-slack ellipsoidal volatility cone $\lVert L_c(w - w _ {c,0}) \rVert _ 2 \le \sigma_c + \xi_c$.
- **`test_lm_hac_structural_break`:** HC2-studentized, MAD-Winsorized Newey–West HAC Lagrange Multiplier structural-break test with Welch–Satterthwaite effective degrees of freedom.

---

## Installation

Install the lightweight core runtime library (`numpy`, `scipy`, `clarabel`, `scikit-learn`):

```bash
pip install .
```

For full benchmark regeneration (`matplotlib`), cross-solver verification (`osqp`, `cvxopt`), static type checking, and property-based tests:

```bash
uv sync --extra benchmarks --extra verification --extra dev
```

---

## Quickstart

### 1. Single-Window Convex Inversion

```python
import numpy as np
from portfolio_inversion import GaussianLinearPrior, LinearConstraints, invert_window

rng = np.random.default_rng(42)
n_days, n_assets = 126, 4

# Simulate 126 days of correlated asset returns (daily decimal returns, 0.01 = 1%) across:
# [Cash / T-Bills, Mid Gov. Bond (3.5y), Long Gov. Bond (8.0y), Equities]
daily_drift = np.array([0.00018, 0.00024, 0.00030, 0.00045])
daily_vol = np.array([0.0003, 0.0035, 0.0065, 0.0110])  # ~3, 35, 65, and 110 bps/day
corr = np.array(
    [
        [1.00, 0.15, 0.10, 0.00],
        [0.15, 1.00, 0.92, -0.15],
        [0.10, 0.92, 1.00, -0.20],
        [0.00, -0.15, -0.20, 1.00],
    ]
)
X_win = rng.multivariate_normal(daily_drift, np.outer(daily_vol, daily_vol) * corr, size=n_days)

w_true = np.array([0.25, 0.35, 0.25, 0.15])
y_win = X_win @ w_true + rng.normal(0.0, 0.0005, size=n_days)  # 5 bps (0.0005) daily tracking noise

# Full-investment long-only simplex: sum(w) == 1 with 0 <= w_i <= 1
constraints = LinearConstraints.from_bounds(n_assets, lower=0.0, upper=1.0, funded_sum=1.0)

duration_prior = GaussianLinearPrior(
    name="portfolio_duration_years",
    a_vec=np.array([0.5, 3.5, 8.0, 0.0]),  # Modified duration (years) per asset sleeve
    target=3.2,  # Prior belief for aggregate portfolio duration (years)
    sigma=0.4,  # 1-SD uncertainty around target duration (+/- 0.4 yr)
)

# Auto-MAD Huber loss operates by default on a standalone window; optional w_prev and lam_turn
# penalize turnover when chaining periods (handled automatically by invert_rolling below).
result = invert_window(
    X_win,
    y_win,
    constraints,
    halflife_days=35.0,
    gaussian_priors=[duration_prior],
)
print(np.round(result.weights, 4), f"violation={result.primal_violation:.2e}")
```

### 2. Multi-Period Causal Rolling Inversion

```python
from portfolio_inversion import (
    SyntheticMarketConfig,
    evaluate_weight_recovery,
    generate_synthetic_fund,
    invert_rolling,
)

dataset = generate_synthetic_fund(SyntheticMarketConfig(seed=2026))

# block_days=2 aggregates overlapping 2-day compounded returns to mitigate T+1 stale pricing.
# By default, lam_turn="auto" and preserve_unblocked_kish=True run causal walk-forward
# OOS-CV + CovBlend + Auto-MAD Huber + LM-HAC break gating with zero manual adapter boilerplate.
rolling = invert_rolling(
    dataset.X_daily,
    dataset.y_daily,
    dataset.constraints,
    period_starts=dataset.period_starts,
    period_ends=dataset.period_ends,
    eval_start_period=dataset.eval_start_period,
    block_days=2,
)

# Evaluate recovered period-end weights against unobserved true drifted holdings over the post-warmup evaluation slice.
metrics = evaluate_weight_recovery(
    rolling.weights,
    dataset.w_true_periods[dataset.eval_start_period :],
)
print(f"Weight MAE: {metrics.mae_pp:.2f} pp | Turnover: {rolling.mean_l1_turnover_pp:.2f} pp")
```

---

## Reproducible Benchmark: Collinear Yield Curve & `T+1` Stale Pricing

[`examples/collinear_curve_benchmark.py`](examples/collinear_curve_benchmark.py) benchmarks three estimators across `36` out-of-sample periods (`12`-period causal warm-up, `21` trading days/period, `seed=2026`) on a non-circular `7`-asset synthetic fund—`Cash / T-Bills`, `Mid-Term Government Bonds (3–5y)`, `Long-Term Government Bonds (7–15y)`, `Inflation-Linked Bonds`, `Corporate Credit`, `Global Equities`, and an unfunded `FX Forward Overlay`—featuring $\kappa(\Sigma) \approx 4{,}860$, `8%` `T+1` stale pricing on long-duration and credit sleeves, Student $t(\nu=5)$ shocks, `55 bps` jump outliers, daily buy-and-hold drift (`4.56 pp` true L1 turnover), and a `31.6 pp` tactical regime shift at `P26`:

| Method | Weight MAE (pp) | Weight RMSE (pp) | Mean L1 Turnover (pp) | IS Adj. R2 | OOS Adj. R2 | OOS TE (bps) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Classical Monthly RBSA (Sharpe 1992) | 6.43 | 9.34 | 57.90 | 0.9555 | 0.9282 | 10.51 |
| Rolling EWMA + Isotropic Turnover QP | 2.76 | 3.32 | 3.56 | 0.9419 | 0.9366 | 9.88 |
| Dynamic CovBlend + Huber + 2d Blocks | 2.27 | 2.95 | 2.95 | 0.9358 | 0.9347 | 10.03 |

![Collinear Yield-Curve Factor Correlations and Signed RMS Weight-Error Coupling](docs/assets/fig2_collinearity_and_error_correlations.svg)

*Figure 2. Multi-asset factor return correlation matrix (Panel A) and signed RMS weight-error coupling under classical monthly RBSA (Panel B) vs. dynamic CovBlend + 2-day block inversion with a noisy lagged duration prior (Panel C).*

- **Zero In-Sample Overfitting (`IS` vs. `OOS Adj. R2`):** Classical 21-day RBSA chases in-sample collinear return noise—posting an inflated `IS Adj. R2 = 0.9555` that collapses by **`-273 bps`** out of sample to `OOS Adj. R2 = 0.9282` on `seed=2026` (and by **`-337 bps`**, from `0.9613` to `0.9276`, across `50` Monte Carlo seeds)—whereas `Dynamic CovBlend + Huber + 2d Blocks` exhibits virtually zero overfitting (`IS Adj. R2 = 0.9358` vs. `OOS Adj. R2 = 0.9347`, a **`-11 bps`** gap on `seed=2026`, and **`-46 bps`**, from `0.9422` to `0.9376`, across `50` seeds).
- **Collinear Curve Identifiability:** `CovBlend` penalizes return-equivalent swaps across adjacent duration buckets, while adding a noisy 2-period-lagged coupon-sleeve duration prior cuts 4-node yield-curve MAE on `seed=2026` by **69.7%** (`8.60 pp` $\to$ `2.60 pp`), extinguishing the `-7.6` to `-9.3 pp` off-diagonal error substitutions in Figure 2.
- **Stale-Pricing & Outlier Robustness:** Although 1-day L2 `Isotropic Turnover QP` overfits lagged daily NAV innovations to post a slightly higher contemporaneous 1-day `OOS Adj. R2` (`0.9366` vs. `0.9347`, dropping `-53 bps` from `IS Adj. R2 = 0.9419`), `2`-day block compounding with Auto-MAD Huber loss lowers weight MAE by **17.6%** (`2.76 pp` $\to$ `2.27 pp`) and RMSE by **11.2%** (`3.32 pp` $\to$ `2.95 pp`).

Reproduce the table verbatim in under `1` second (`--include-timing` appends median per-period solve latency):

```bash
.venv/bin/python examples/collinear_curve_benchmark.py
```

---

## Microstructure Stress, Crisis SOCP Resilience & 4-Solver Speed

![Microstructure T+1 Attenuation, 2.5x Volatility Crisis SOCP Cones, and 4-Solver Speed](docs/assets/fig3_microstructure_crisis_and_solvers.svg)

*Figure 3. Asynchronous T+1 stale-pricing attenuation sweep (Panel A), soft-slack vs. hard SOCP volatility cones during a 2.5x crisis shock (Panel B), and 4-solver QP optimality parity and solve latency (Panel C).*

The `6`-study Monte Carlo validation suite in **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** (including `Figures 4–5`, `[P10, P50, P90]` error intervals, and four falsified negative-control heuristics) confirms out-of-sample robustness blind to true portfolio weights:

- **50-Seed Ablation & Collinearity Sweep (`Studies 1 & 2`):** Cuts mean weight MAE by **69.7%** (`7.19 pp` $\to$ `2.18 pp`, **100.0%** paired win rate) and phantom turnover from `68.04 pp` to `3.06 pp` (`4.40 pp` true), remaining stable across $\kappa(\Sigma) \in [170, 85{,}925]$ and clamping spurious `FX Forward Overlay` exposure to exact **`0.0000 pp`** on cash-only funds.
- **`T+1` Microstructure & Fat-Tailed Break Control (`Studies 3 & 4`):** `2`-day blocks cut 4-node curve MAE at `45%` stale pricing (`7.00 pp` $\to$ `4.60 pp`), unique-day Kish scaling prevents `2.00x` multi-horizon stacking dilution (with $W _ {\text{eff}} = 85.60$ vs. $170.92$), and `LM-HAC` holds Type-I false alarms to **`0.8%` vs. `27.8%`** for homoskedastic $\chi^2$ at nominal significance $\alpha = 0.01$ (`1.0%`) under Student $t(\nu=4)$ tails (**96.8%** power on `+18 pp` shifts).
- **Crisis `SOCP` Resilience (`Study 5`):** Under an invested cash cap (`Cash / T-Bills <= 20%`), exact $L_1 + L_2$ soft-slack volatility cones survive a `2.5x` volatility surge with **`0` vs. `9` `PrimalInfeasible` crashes** while remaining strictly inactive (`0.0000%` slack, $\max \lVert \Delta \hat{w} \rVert _ \infty < 10^{-9}$) in calm markets.
- **Sub-Millisecond `Clarabel` Speed & 4-Solver Parity (`Study 6`):** Solves `7`-asset windows in **`~0.15 ms`** median QP latency (`< 1 ms` up to `K = 40`, `W = 504`) with **`12.5` digits of primal agreement** against `CVXOPT` and `OSQP`.

See **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** for the full `6`-study Monte Carlo report, `Figures 4–5`, numerical guarantees, and developer verification commands, or regenerate and verify the deterministic benchmark suite (`docs/BENCHMARKS.md` and `Figures 1–5`) directly:

```bash
.venv/bin/python -m benchmarks.run_suite --mode full
.venv/bin/python -m benchmarks.run_suite --mode full --check
```

---

## References

1. Sharpe, W. F. (1992). Asset allocation: Management style and performance measurement. *The Journal of Portfolio Management*, 18(2), 7–19. https://doi.org/10.3905/jpm.1992.409394
2. Lobosco, A., & DiBartolomeo, D. (1997). Approximating the confidence intervals for Sharpe style weights. *Financial Analysts Journal*, 53(4), 80–85. https://doi.org/10.2469/faj.v53.n4.2103
3. ter Horst, J. R., Nijman, T. E., & de Roon, F. A. (2004). Evaluating style analysis. *Journal of Empirical Finance*, 11(1), 29–53. https://doi.org/10.1016/j.jempfin.2002.12.003
4. Scholes, M., & Williams, J. (1977). Estimating betas from nonsynchronous data. *Journal of Financial Economics*, 5(3), 309–327. https://doi.org/10.1016/0304-405X(77)90041-1
5. Dimson, E. (1979). Risk measurement when shares are subject to infrequent trading. *Journal of Financial Economics*, 7(2), 197–226. https://doi.org/10.1016/0304-405X(79)90013-8
6. Getmansky, M., Lo, A. W., & Makarov, I. (2004). An econometric model of serial correlation and illiquidity in hedge fund returns. *Journal of Financial Economics*, 74(3), 529–609. https://doi.org/10.1016/j.jfineco.2004.04.001
7. Huber, P. J. (1964). Robust estimation of a location parameter. *The Annals of Mathematical Statistics*, 35(1), 73–101. https://doi.org/10.1214/aoms/1177703732
8. Fung, W., & Hsieh, D. A. (1997). Empirical characteristics of dynamic trading strategies: The case of hedge funds. *The Review of Financial Studies*, 10(2), 275–302. https://doi.org/10.1093/rfs/10.2.275
9. Swinkels, L., & Van der Sluis, P. J. (2006). Return-based style analysis with time-varying exposures. *The European Journal of Finance*, 12(6–7), 529–552. https://doi.org/10.1080/13518470500248508
10. Mamaysky, H., Spiegel, M., & Zhang, H. (2008). Estimating the dynamics of mutual fund alphas and betas. *The Review of Financial Studies*, 21(1), 233–264. https://doi.org/10.1093/rfs/hhm049
11. Lobo, M. S., Vandenberghe, L., Boyd, S., & Lebret, H. (1998). Applications of second-order cone programming. *Linear Algebra and its Applications*, 284(1–3), 193–228. https://doi.org/10.1016/S0024-3795(98)10032-0
12. Goulart, P. J., & Chen, Y. (2026). Clarabel: An interior-point solver for conic programs with quadratic objectives. *Mathematical Programming Computation*, 18(4), 1279–1361. https://doi.org/10.1007/s12532-026-00320-7
13. Stellato, B., Banjac, G., Goulart, P., Bemporad, A., & Boyd, S. (2020). OSQP: An operator splitting solver for quadratic programs. *Mathematical Programming Computation*, 12(4), 637–672. https://doi.org/10.1007/s12532-020-00179-2
14. Ledoit, O., & Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis*, 88(2), 365–411. https://doi.org/10.1016/S0047-259X(03)00096-4
15. Kish, L. (1965). *Survey Sampling*. John Wiley & Sons, New York. ISBN 0-471-48900-X.
16. MacKinnon, J. G., & White, H. (1985). Some heteroskedasticity-consistent covariance matrix estimators with improved finite sample properties. *Journal of Econometrics*, 29(3), 305–325. https://doi.org/10.1016/0304-4076(85)90158-7
17. Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708. https://doi.org/10.2307/1913610

---

## Citation

If you use `dynamic-portfolio-inversion` in academic or institutional quantitative research, please see [`CITATION.cff`](CITATION.cff).

## Author & Links

- **Ivan Heredia de la Cruz** (`ivheredia@gmail.com`)
- GitHub Repository: https://github.com/ivheredia/dynamic-portfolio-inversion
- GitHub Profile: https://github.com/ivheredia
- LinkedIn: https://www.linkedin.com/in/ivheredia/

## License

Licensed under the Apache License, Version 2.0 (`Apache-2.0`).
Copyright 2026 Ivan Heredia de la Cruz. See [LICENSE](LICENSE) for the full text.
