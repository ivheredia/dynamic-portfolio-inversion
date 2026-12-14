# dynamic-portfolio-inversion

Domain-agnostic convex optimization library in Python for inferring latent, time-varying portfolio weights from aggregate fund returns and factor benchmarks under collinear fixed-income curves, asynchronous `T+1` stale pricing, heavy-tailed noise, and unfunded derivative overlays.

[![CI](https://github.com/ivheredia/dynamic-portfolio-inversion/actions/workflows/ci.yml/badge.svg)](https://github.com/ivheredia/dynamic-portfolio-inversion/actions/workflows/ci.yml)
[![Coverage: 100% branch](https://img.shields.io/badge/coverage-100%25_branch-0D9488)](docs/BENCHMARKS.md)
[![Typing: mypy --strict](https://img.shields.io/badge/typing-mypy_--strict-0F172A)](pyproject.toml)
[![Python: 3.12 | 3.13](https://img.shields.io/badge/python-3.12_%7C_3.13-3B6998)](pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-64748B)](LICENSE)

![Collinear Yield-Curve & FX Forward Overlay Recovery](docs/assets/fig1_portfolio_share_vs_naive.svg)

> **60-Second Visual Contrast (`seed=2026`, $\kappa(\Sigma) \approx 4{,}860$):** Classical monthly return-based style analysis (top) hallucinates **`57.90 pp/period`** of phantom collinear weight oscillation across adjacent bond buckets, whereas causal dynamic `CovBlend` + Auto-MAD Huber + `2`-day block inversion with online walk-forward `OOS-CV` and `LM-HAC` break adaptation (bottom) cuts weight MAE by **64.7%** (`6.43 pp` $\to$ `2.27 pp`, `OOS Adj. R2 = 0.9347`) and suppresses phantom oscillation below true buy-and-hold drift turnover (**`2.95 pp` vs. `4.56 pp` true**) while recovering all six funded sleeves, the `P26` tactical regime shift, and the unfunded `FX Forward Overlay`.

---

## Mathematical Problem Formulation

Classical return-based style analysis (Sharpe, 1992) estimates portfolio holdings independently on short rolling windows via constrained ordinary least squares. In multi-asset institutional markets, naive window-by-window regression breaks down under four simultaneous frictions:

1. **Severe Fixed-Income Collinearity:** Adjacent sovereign, inflation-linked, and corporate duration buckets exhibit condition numbers $\kappa(\Sigma) \sim 10^3\text{--}10^4$, amplifying small return perturbations into `50--75 pp` of spurious period-to-period weight oscillation.
2. **Asynchronous `T+1` Stale Pricing:** Less liquid long-duration and credit instruments partially reflect prior-day valuations in daily net asset values (Scholes & Williams, 1977; Getmansky, Lo & Makarov, 2004), inducing systematic downward attenuation bias in 1-day contemporaneous regressions.
3. **Heavy Tails & Isolated NAV Glitches:** Fat-tailed return innovations and isolated valuation outliers distort quadratic loss surfaces.
4. **Intra-Period Buy-and-Hold Drift & Unfunded Overlays:** Funded weights drift endogenously on the simplex $\sum_{j \in \mathcal{F}} w_j = 1$ between rebalance dates, while unfunded derivative overlays (such as currency forwards) contribute return exposure outside the funded capital budget.

At each evaluation period $m$, `dynamic-portfolio-inversion` solves a strictly causal convex program over the trailing exponentially weighted window (optionally aggregated into $k$-day compounded return blocks $r_b^{(k)}$ normalized by $1/\sqrt{k}$):

$$
\hat{w}_m = \arg\min_{w \in \mathcal{C}_m} \; \sum_{b=1}^{B_m} \tilde{\omega}_b \, \rho_{\delta_m}\!\left(s \cdot \bigl(y_b^{(k)} - X_b^{(k)\top} w\bigr)\right) + \lambda_{\text{turn},m} (w - \hat{w}_{m-1})^\top M_m (w - \hat{w}_{m-1}) + \gamma \|w - w_{\text{prior}}\|_2^2 + \sum_{p \in \mathcal{P}_m} \frac{\psi_p}{2} (a_p^\top w - \mu_p)^2
$$

subject to linear equality, simplex, and box constraints $A_{\text{eq}} w = b_{\text{eq}}$, $G_{\text{ineq}} w \le h_{\text{ineq}}$, and optional hard or soft-slack second-order cone risk bounds $\|L_c (w - w_{c,0})\|_2 \le \sigma_c + \xi_c$:

- **Auto-MAD Huber Loss ($\rho_{\delta_m}$):** Causally calibrated at 95% Gaussian efficiency ($\delta_m = 1.345 \times 1.4826 \times \text{MAD}$) from pre-evaluation warm-start or trailing block residuals, formulated as an exact interior-point epigraph program in `Clarabel`.
- **Shrinkage-Blended `CovBlend` Turnover Geometry ($M_m$):** Trace-normalized shrinkage blend $(1 - \eta_m)(H_m / \bar{h}_m) + \eta_m I_K$ (via walk-forward `OOS-CV` or analytical Ledoit–Wolf shrinkage) that strongly penalizes return-equivalent swaps across collinear bond nodes while preserving full-rank identifiability.
- **Kish-Scaled Linear Gaussian Priors ($\mathcal{P}_m$):** Precision weights scaled by rolling normal-consistent residual scale $\sigma_{\varepsilon,m}$ and inversely by the unique-day Kish effective sample size $W_{\text{eff}} = 1 / \sum_i \omega_i^2$ so Bayesian prior influence remains invariant to window length, decay half-life, and overlapping block aggregation.
- **Causal Online Self-Tuning & Break Relaxation (`OOS-CV + LM-HAC`):** Walk-forward 1-step-ahead Huber out-of-sample cross-validation selects $(\lambda_{\text{turn}}, \eta)$ from past returns alone, while `LM-HAC` structural-break detection relaxes $\lambda_{\text{turn},m}$ during genuine tactical reallocations.

> **Transparent Calibration Boundary (Zero Oracle Access):** All dynamic tuning parameters—turnover regularization `lam_turn`, `CovBlend` shrinkage `penalty_blend_eta`, rolling Auto-MAD threshold $\delta_m$, rolling normal-consistent Bayesian residual scale $\sigma_{\varepsilon,m}$, and `LM-HAC` break relaxation—are causally auto-calibrated online from strictly past observable returns `(X, y)` alone (**zero oracle access to `w_true`**). Structural institutional meta-parameters remain fixed by design (`window_days=126`, `halflife_days=35.0`, `block_days=2`, candidate CV grids, and nominal break test level `alpha`).

---

## Core Capabilities

- **Single-Window Convex Inversion (`invert_window`):** Unified interface for quadratic (`loss="l2"`), Auto-MAD Huber (`loss="huber"`), L1-turnover, and second-order cone risk-constrained (`ConicRiskConstraint`) portfolio inversion via `Clarabel`, plus cross-solver parity implementations (`OSQP`, `CVXOPT`, `SciPy`).
- **Causal Multi-Period Rolling Engine (`invert_rolling`):** Supports fixed `step_days` or arbitrary `period_starts` / `period_ends` grids in pure `NumPy`, causal pre-evaluation warm-start, overlapping $k$-day block compounding (`block_days`), 1-step-ahead out-of-sample tracking diagnostics, and an optional read-only `step_adapter` callback with mathematically enforced zero look-ahead ($\max |\Delta \hat{w}| = 0$).
- **Causal Walk-Forward Self-Tuning & Step Adaptation (`tuning`):** 1-step-ahead walk-forward Huber OOS cross-validation (`select_regularization_oos_cv`), normal-consistent $k$-day block MAD residual scale estimation (`estimate_rolling_residual_scale`), and stateful online step adaptation combining periodic `OOS-CV` recalibration, `LM-HAC` structural-break turnover relaxation, and break-guarded Bayesian prior scaling (`DynamicAdaptationConfig`, `build_dynamic_step_adapter`).
- **Econometric & Structural-Break Diagnostics (`diagnostics`):** Multiday compounded block builder (`build_multiday_block_samples`), adjusted $R^2$, tracking error, excess kurtosis, residual autocorrelation (`compute_residual_diagnostics`), and an HC2-studentized, MAD-Winsorized Newey–West HAC Lagrange Multiplier break test with Welch–Satterthwaite effective degrees of freedom (`test_lm_hac_structural_break`).
- **Non-Circular Synthetic Benchmark Laboratory (`synthetic`):** Parametric multi-factor market generator (`generate_synthetic_fund`) featuring collinear yield-curve loadings, daily buy-and-hold drift, `T+1` partial stale pricing, Student-$t$ innovations, basis tracking noise, isolated outliers, tactical regime shifts, and zero-oracle structural constraints.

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
X_win = rng.normal(0.0002, 0.008, size=(n_days, n_assets))
w_true = np.array([0.35, 0.30, 0.20, 0.15])
y_win = X_win @ w_true + rng.normal(0.0, 0.0005, size=n_days)

# Full-investment simplex: 1^T w == 1, 0 <= w_j <= 1
constraints = LinearConstraints(
    A_eq=np.ones((1, n_assets)),
    b_eq=np.array([1.0]),
    G_ineq=np.vstack([-np.eye(n_assets), np.eye(n_assets)]),
    h_ineq=np.concatenate([np.zeros(n_assets), np.ones(n_assets)]),
)

duration_prior = GaussianLinearPrior(
    name="portfolio_duration_years",
    a_vec=np.array([0.5, 3.5, 8.0, 0.0]),
    target=3.2,
    sigma=0.6,
    sig_eps=0.05,
)

result = invert_window(
    X_win,
    y_win,
    constraints,
    loss="huber",
    w_prev=np.full(n_assets, 0.25),
    lam_turn=0.5,
    penalty_metric="cov_blend",
    gaussian_priors=[duration_prior],
)
print(np.round(result.weights, 4), f"violation={result.primal_violation:.2e}")
```

### 2. Multi-Period Causal Rolling Inversion

```python
from portfolio_inversion import (
    DynamicAdaptationConfig,
    SyntheticMarketConfig,
    build_dynamic_step_adapter,
    evaluate_weight_recovery,
    generate_synthetic_fund,
    invert_rolling,
)

dataset = generate_synthetic_fund(SyntheticMarketConfig(seed=2026))
adapt_cfg = DynamicAdaptationConfig(window_days=126, halflife_days=35.0, block_days=2)
step_adapter = build_dynamic_step_adapter(
    dataset.constraints,
    period_starts=dataset.period_starts,
    period_ends=dataset.period_ends,
    config=adapt_cfg,
)

rolling = invert_rolling(
    dataset.X_daily,
    dataset.y_daily,
    dataset.constraints,
    period_starts=dataset.period_starts,
    period_ends=dataset.period_ends,
    eval_start_period=dataset.eval_start_period,
    window_days=adapt_cfg.window_days,
    halflife_days=adapt_cfg.halflife_days,
    warm_start_days=252,
    loss="huber",
    penalty_metric="cov_blend",
    block_days=adapt_cfg.block_days,
    preserve_unblocked_kish=True,
    step_adapter=step_adapter,
)

metrics = evaluate_weight_recovery(
    rolling.weights,
    dataset.w_true_periods[dataset.eval_start_period :],
)
print(f"Weight MAE: {metrics.mae_pp:.2f} pp | Turnover: {rolling.mean_l1_turnover_pp:.2f} pp")
```

---

## Reproducible Benchmark: Collinear Yield Curve & `T+1` Stale Pricing

The executable script [`examples/collinear_curve_benchmark.py`](examples/collinear_curve_benchmark.py) evaluates three estimators across `36` out-of-sample periods (following a `12`-period causal warm-up, `21` trading days per period, `seed=2026`) on a non-circular `7`-asset synthetic fund (`short_rate`, `govt_mid`, `govt_long`, `linker_long`, `corp_credit`, `global_equity`, and unfunded `fx_forward_overlay`) with covariance condition number $\kappa(\Sigma) \approx 4{,}860$, `8%` `T+1` stale pricing on long-duration and credit assets, Student-$t(\nu=5)$ factor/idiosyncratic shocks, `55 bps` jump outliers (`1.4%` daily probability), daily buy-and-hold drift (`4.56 pp` true mean L1 turnover), and a `31.6 pp` L1 tactical target regime shift at period `26`:

| Method | Weight MAE (pp) | Weight RMSE (pp) | Mean L1 Turnover (pp) | OOS Adj. R2 | OOS TE (bps) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Classical Monthly RBSA (Sharpe 1992) | 6.43 | 9.34 | 57.90 | 0.9282 | 10.51 |
| Rolling EWMA + Isotropic Turnover QP | 2.76 | 3.32 | 3.56 | 0.9366 | 9.88 |
| Dynamic CovBlend + Huber + 2d Blocks | 2.27 | 2.95 | 2.95 | 0.9347 | 10.03 |

![Collinear Yield-Curve Factor Correlations and Signed RMS Weight-Error Coupling](docs/assets/fig2_collinearity_and_error_correlations.svg)

**Key Econometric Takeaways:**

- **Elimination of Collinear Phantom Turnover:** `Dynamic CovBlend + Huber + 2d Blocks` (causally self-tuned via walk-forward `OOS-CV` and `LM-HAC` break gating) reduces weight recovery MAE by **64.7%** (`6.43 pp` $\to$ `2.27 pp`), weight RMSE by **68.4%** (`9.34 pp` $\to$ `2.95 pp`), and estimated L1 turnover by **94.9%** (`57.90 pp` $\to$ `2.95 pp`, suppressing phantom oscillation below the true underlying drift-and-shift turnover of `4.56 pp`) relative to classical monthly RBSA. Adding a noisy 2-period-lagged coupon-sleeve duration prior collapses 4-node yield-curve MAE on `seed=2026` by **69.5%** (`8.60 pp` $\to$ `2.62 pp`), extinguishing the large off-diagonal error substitutions (`-7.6` to `-9.3 pp`) visible above.
- **Overcoming `T+1` Stale-Pricing Attenuation & Jump Outliers:** Under `8%` asynchronous `T+1` pricing and `55 bps` jump shocks, 1-day L2 regression (`Rolling EWMA + Isotropic Turnover QP`) attains a slightly higher 1-day contemporaneous $R^2_{\text{adj}}$ (`0.9366` vs. `0.9347`) by fitting lagged daily NAV innovations (`3.32 pp` weight RMSE, `2.76 pp` MAE). Aggregating overlapping `2`-day compounded blocks (`block_days=2`) with `CovBlend`, Auto-MAD Huber loss, and online `OOS-CV + LM-HAC` adaptation mitigates stale-pricing attenuation and jump leverage, lowering weight RMSE from `3.32 pp` to `2.95 pp` (`-11.2%`) and weight MAE from `2.76 pp` to `2.27 pp` (`-17.6%`) while outperforming classical RBSA out of sample (`OOS Adj. R2 = 0.9347` vs. `0.9282`).

Reproduce the table verbatim in under `1` second:

```bash
.venv/bin/python examples/collinear_curve_benchmark.py
```

*(Pass `--include-timing` to append machine-dependent median per-period solve times in milliseconds.)*

---

## Microstructure Stress, Crisis SOCP Resilience & 4-Solver Speed

![Microstructure T+1 Attenuation, 2.5x Volatility Crisis SOCP Cones, and 4-Solver Speed](docs/assets/fig3_microstructure_crisis_and_solvers.svg)

Beyond the single-fund panel above, the full `6`-study Monte Carlo benchmark suite ([`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)) validates multi-seed accuracy, extreme condition numbers, structural-break size control, crisis risk cones, and four falsified negative-control heuristics with zero oracle access to true weights:

- **50-Seed Multi-Asset Ablation & Collinearity Sweep (`Studies 1 & 2`):** Lowers mean weight recovery MAE by **69.5%** (`7.19 pp` $\to$ `2.19 pp`, **100.0%** paired win rate across `50` seeds) and phantom L1 turnover from `68.04 pp` to `3.07 pp` (`4.40 pp` true drift-and-shift turnover), maintaining stable curve recovery across funded covariance condition numbers $\kappa(\Sigma) \in [170, 85{,}925]$ and clamping spurious FX forward hallucination to exact **`0.0000 pp`** on cash-only mandates.
- **`T+1` Stale-Pricing Microstructure & Fat-Tailed Break Detection (`Studies 3 & 4`):** Overlapping `2`-day compounded blocks cut 4-node curve MAE at `45%` `T+1` stale pricing (`7.00 pp` $\to$ `4.60 pp`, outperforming falsified squared-magnitude day weighting at `7.24 pp`), unique-day Kish calibration prevents `2.00x` multi-horizon stacking dilution ($W_{\text{eff}} = 85.60$ vs. $170.92$), and `test_lm_hac_structural_break` holds Type-I false alarms to **`0.80%` vs. `27.80%`** for classical homoskedastic $\chi^2$ at nominal $\alpha = 1.0\%$ under Student-$t(\nu=4)$ tails (**96.8%** detection power on `+18 pp` shifts).
- **Crisis `SOCP` Resilience Under a `2.5x` Volatility Surge (`Study 5`):** Under an invested liquidity cap (`w_short_rate <= 20%`), exact $L_1 + L_2$ soft-slack second-order risk cones incur **`0` vs. `9` `PrimalInfeasible` crashes** compared with hard `SOCP` cones while remaining strictly inactive (`0.0000%` slack, $\max |\Delta \hat{w}| < 10^{-9}$) in calm regimes.
- **Sub-Millisecond `Clarabel` Speed & 4-Solver Optimality Parity (`Study 6`):** Solves `7`-asset windows in **`~0.14 ms`** median QP latency with **`12.5` digits of primal agreement** against `CVXOPT` and `OSQP` (`< 1 ms` median QP latency up to `K = 40` funded assets and `W = 504` days).

Read the complete 6-study quantitative report, `[P10, P50, P90]` confidence intervals, negative-control falsifications, and Figures 4–5 in **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**, or regenerate and verify the entire suite deterministically:

```bash
.venv/bin/python -m benchmarks.run_suite --mode full
.venv/bin/python -m benchmarks.run_suite --mode full --check
```

---

## Quality Assurance & Numerical Guarantees

- **Strict Typing & Zero Escapes:** PEP 561 `py.typed` package checked with `mypy --strict src tests examples benchmarks` (`0` `# type: ignore` directives across `src/`, `examples/`, and `benchmarks/`).
- **Fail-Closed IEEE-754 Validation:** Rejects `NaN`, `±Inf`, dimension mismatches, non-positive scales, and boolean-as-numeric inputs at every public boundary.
- **Property-Based Causal Invariance:** `Hypothesis` test suites verify strict prefix invariance ($\max |\Delta \hat{w}_m| = 0$ when future returns $t > e_m$ are arbitrarily perturbed), daily funded simplex conservation, and cross-solver optimality parity.
- **Automated Documentation & SVG Synchronization:** `tests/test_synthetic_and_benchmark.py` and `benchmarks/run_suite.py --check` verify character-for-character table parity, deterministic pure-vector SVG exports, and `0 px` visual text overlaps across all figures.

Run the full quality gate locally:

```bash
.venv/bin/ruff format --check --no-cache .
.venv/bin/ruff check --no-cache .
.venv/bin/mypy --strict src tests examples benchmarks
.venv/bin/pytest --cov=portfolio_inversion --cov-branch -v
.venv/bin/python examples/collinear_curve_benchmark.py
.venv/bin/python -m benchmarks.run_suite --mode full --check
```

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
