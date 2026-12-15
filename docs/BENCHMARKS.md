# Quantitative Benchmark Suite & Monte Carlo Validation (`dynamic-portfolio-inversion`)

This report is deterministically generated and verified via `python -m benchmarks.run_suite --mode full` (`base_seed=2026`, 100% non-circular synthetic market laboratory, blind to unobserved true portfolio weights).

## Executive Summary

- **Collinear Curve & Overlay Recovery (`Study 1`, `50` seeds):** Reduces mean weight recovery MAE from **`7.19 pp`** (`Classical Monthly RBSA`) to **`2.18 pp`** and eliminates phantom turnover from **`68.04 pp`** down to **`3.06 pp`** (true drift-induced turnover `4.40 pp`, **`100.0%`** paired win rate).
- **Condition-Number Resilience (`Study 2`):** Maintains stable curve recovery across funded covariance condition numbers from **`170`** to **`85,925`**, while clamping spurious unfunded FX overlay hallucination to exact **`0.0000 pp`** on cash-only portfolios.
- **Microstructure & Heavy-Tailed Break Control (`Studies 3 & 4`):** Overlapping `2`-day compounded blocks mitigate `T+1` stale-pricing attenuation bias, unique-day Kish calibration prevents `2.00x` stacking dilution, and `LM-HAC` holds Type-I false alarms near nominal significance (`0.8%` vs `27.8%` for classical chi-square at `alpha = 1.0%`).
- **Crisis Feasibility & Numerical Parity (`Studies 5 & 6`):** Exact `L1 + L2` soft-slack `SOCP` cones survive a `2.5x` volatility shock with **`0` crashes** (vs **`9` `PrimalInfeasible` crashes** for hard `SOCP`), and `Clarabel` matches `CVXOPT`/`OSQP` to `> 12` digits in QP (`> 6` digits in SOCP) at sub-millisecond median QP latencies through `K = 40` assets.

### Online Auto-Calibration vs. User-Configurable Structural Arguments

- **Online Auto-Calibrated Parameters (From Past Returns Alone, Blind to True Holdings $w_m^\ast$):** Turnover regularization $\lambda_m$, `CovBlend` shrinkage intensity $\eta_m$, rolling Auto-MAD Huber threshold $\delta_m$, normal-consistent residual scale $\hat{\sigma} _ {\varepsilon,m}$, and `LM-HAC` structural-break relaxation are calibrated online at each period $m$ strictly from past observable returns $(X, y)$.
- **User-Configurable Structural Arguments (Held Constant at Defaults Across Benchmark Seeds):** Window length $W$ (default $126$ trading days), exponential decay half-life $h$ (default $35$ trading days), multiday block length $k$ (default $2$ days in dynamic benchmarks), candidate `OOS-CV` grids, and nominal break-test level $\alpha$ are user-configurable API arguments; they are not auto-tuned online and are held constant at their default institutional values across all benchmark seeds and regimes.

### Representative Single-Fund Panel (`seed=2026`, `kappa = 4,860`)

| Method | Weight MAE (pp) | Weight RMSE (pp) | Mean L1 Turnover (pp) | IS Adj. R2 | OOS Adj. R2 | OOS TE (bps) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Classical Monthly RBSA (Sharpe 1992) | 6.43 | 9.34 | 57.90 | 0.9555 | 0.9282 | 10.51 |
| Rolling EWMA + Isotropic Turnover QP | 2.76 | 3.32 | 3.56 | 0.9419 | 0.9366 | 9.88 |
| Dynamic CovBlend + Huber + 2d Blocks | 2.27 | 2.95 | 2.95 | 0.9358 | 0.9347 | 10.03 |

## Reproducibility, Quality Gates & Numerical Guarantees

- **Strict Static Typing:** PEP 561 `py.typed` package verified under `mypy --strict src tests examples benchmarks` with `0` `# type: ignore` directives across `src/`, `examples/`, and `benchmarks/`.
- **Fail-Closed IEEE-754 Boundary Validation:** Rejects `NaN`, `+/-Inf`, dimension mismatches, non-positive scales, and boolean-as-numeric inputs at every public API boundary.
- **Property-Based Causal Prefix Invariance:** `Hypothesis` suites verify strict prefix invariance (with $\max \lVert \Delta \hat{w} _ m \rVert _ \infty = 0$ when future returns $t > e_m$ are arbitrarily perturbed), daily funded simplex conservation, and four-solver optimality parity.
- **Deterministic `0 px`-Overlap SVG & Table Sync:** Automated gates execute all `README.md` Python snippets, enforce verbatim Markdown table and bibliography parity, and audit pure-vector SVG figures for `0 px` text collisions.

```bash
# Static formatting, linting, strict typing, and 100% branch-coverage unit/property suite
.venv/bin/ruff format --check --no-cache .
.venv/bin/ruff check --no-cache .
.venv/bin/mypy --strict src tests examples benchmarks
.venv/bin/pytest --cov=portfolio_inversion --cov-branch --cov-fail-under=100 -v

# Single-fund reproducible benchmark (< 1 second) and fast 4-seed CI suite (< 8 seconds)
.venv/bin/python examples/collinear_curve_benchmark.py
.venv/bin/python -m benchmarks.run_suite --mode quick --output-dir /tmp/dpi_quick_bench

# Full 50-seed canonical benchmark regeneration and strict zero-drift sync check
.venv/bin/python -m benchmarks.run_suite --mode full
.venv/bin/python -m benchmarks.run_suite --mode full --check
```

## Study 1: Multi-Seed Ablation Ladder (`50` Monte Carlo Seeds)

Evaluates nine progressive specifications and two falsified negative controls across `50` independent synthetic multi-asset funds (`seeds 2026..2075`, `36` out-of-sample evaluation periods after `12` warm-up periods, `8%` `T+1` stale pricing, Student-`t(nu=5)` shocks, `55 bps` jump outliers, and `4.40 pp` mean true L1 turnover). Specifications 6 to 9 auto-calibrate $(\lambda_m, \eta_m)$ online from past $(X, y)$ alone via walk-forward Huber OOS cross-validation, with `LM-HAC` structural-break turnover relaxation on Specifications 7 to 9. Specification 9 injects a strictly causal 2-period-lagged coupon-sleeve modified duration report, $\tilde{D} _ m^{\text{bond}} = (d _ {\text{true},\mathcal{C}}^\top w _ {m-2,\mathcal{C}}^\ast) / (\mathbf{1} _ {\mathcal{C}}^\top w _ {m-2,\mathcal{C}}^\ast) + \varepsilon_m$ with observation noise $\sigma _ {\varepsilon,\text{dur}} = 0.08$ yr, evaluated against mismatched benchmark proxy durations $d _ {\text{proxy}} \ne d _ {\text{true}}$ with zero access to individual asset weights.

| Method | Role | Weight MAE Mean +/- SD (pp) | MAE [P10, P50, P90] (pp) | Weight RMSE (pp) | Curve 4-Node MAE (pp) | FX Overlay MAE (pp) | Mean L1 Turnover (pp) | IS Adj. R2 | OOS Adj. R2 | OOS TE (bps) | Paired Win vs RBSA (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Classical Monthly RBSA (Sharpe 1992) | Estimator | 7.19 +/- 0.46 | [6.68, 7.12, 7.76] | 10.07 | 9.72 | 2.44 | 68.04 | 0.9613 | 0.9276 | 10.79 | 0.0 |
| [Neg. Control] Cold-Start Turnover QP | Neg. Control | 3.32 +/- 0.77 | [2.49, 3.23, 4.52] | 4.47 | 3.93 | 1.69 | 3.58 | 0.9423 | 0.9365 | 10.10 | 100.0 |
| [Neg. Control] Pure Return-Space Penalty (CovPure, eta=0) | Neg. Control | 3.71 +/- 0.53 | [3.08, 3.69, 4.51] | 5.14 | 4.61 | 1.67 | 8.60 | 0.9427 | 0.9361 | 10.14 | 100.0 |
| Causal Warm-Start + EWMA L2 (No Turnover) | Estimator | 4.78 +/- 0.51 | [4.15, 4.76, 5.52] | 6.91 | 6.39 | 1.45 | 24.30 | 0.9528 | 0.9380 | 9.98 | 100.0 |
| Rolling EWMA + Isotropic Turnover QP | Estimator | 2.60 +/- 0.37 | [2.15, 2.53, 3.15] | 3.34 | 2.76 | 1.43 | 3.73 | 0.9472 | 0.9395 | 9.86 | 100.0 |
| Rolling EWMA + CovBlend Turnover QP | Estimator | 2.84 +/- 0.44 | [2.35, 2.77, 3.35] | 3.71 | 3.14 | 1.55 | 4.32 | 0.9443 | 0.9377 | 10.01 | 100.0 |
| Dynamic CovBlend + Auto-MAD Huber (1d) | Estimator | 2.39 +/- 0.33 | [2.08, 2.34, 2.77] | 3.13 | 2.54 | 1.17 | 3.02 | 0.9436 | 0.9392 | 9.88 | 100.0 |
| Dynamic CovBlend + Huber + 2d Blocks | Estimator | 2.21 +/- 0.37 | [1.80, 2.16, 2.68] | 2.89 | 2.54 | 1.26 | 3.07 | 0.9422 | 0.9376 | 10.02 | 100.0 |
| Dynamic CovBlend + Huber + 2d Blocks + Noisy Lagged Duration Prior | Estimator | 2.18 +/- 0.36 | [1.77, 2.14, 2.67] | 2.85 | 2.46 | 1.26 | 3.06 | 0.9422 | 0.9376 | 10.02 | 100.0 |

![Multi-Seed Monte Carlo Ablation Ladder and Yield-Curve Collinearity Sweep](assets/fig4_multiseed_ablation_and_kappa_sweep.svg)

*Figure 4. 50-seed Monte Carlo ablation ladder with [P10, P90] error ranges (Panel A) and yield-curve collinearity condition-number sweep (Panel B).*

**Takeaway:** Across `50` seeds, `Dynamic CovBlend + Huber + 2d Blocks + Noisy Lagged Duration Prior` reduces mean weight MAE by **69.7%** (`7.19 pp` to `2.18 pp`), cuts collinear 4-node curve MAE from `9.72 pp` to `2.46 pp`, and lowers mean L1 turnover by **95.5%** (`68.04 pp` to `3.06 pp` vs `4.40 pp` true turnover) with a **100.0%** paired win rate.

## Study 2: Yield-Curve Collinearity Sweep (`kappa` in `[170, 85,925]`) & Zero-Overlay Box Clamp

Scales fixed-income specific volatility across `5` collinearity regimes over `20` seeds (`base_seed=2026`), sweeping the funded sample covariance condition number from `169.9` to `85,924.5`.

### Table 2A: Parametric Condition-Number Sweep

| Specific-Vol Scale | Empirical Funded kappa | Population Funded kappa | RBSA MAE (pp) | Isotropic QP MAE (pp) | CovBlend + Huber + 2d MAE (pp) | + Duration Prior MAE (pp) | RBSA Curve MAE (pp) | + Duration Prior Curve MAE (pp) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5.50x | 169.9 | 158.9 | 3.81 | 2.03 | 1.52 | 1.51 | 4.24 | 1.40 |
| 2.20x | 1,036.8 | 979.2 | 5.68 | 2.42 | 1.86 | 1.85 | 7.35 | 1.94 |
| 1.00x | 4,969.2 | 4,697.4 | 7.16 | 2.57 | 2.20 | 2.19 | 9.75 | 2.48 |
| 0.48x | 21,494.0 | 20,309.3 | 8.09 | 2.57 | 2.34 | 2.33 | 11.30 | 2.71 |
| 0.24x | 85,924.5 | 81,147.7 | 8.61 | 2.55 | 2.31 | 2.30 | 12.17 | 2.63 |

### Table 2B: Cash-Only Fund Zero-Overlay Linear Box Clamp ($w _ {\text{FX}}^\ast = 0$)

| Method | Open Box [-15%, +15%] FX MAE (pp) | Clamped [0%, 0%] FX MAE (pp) | Open Box Funded MAE (pp) | Clamped Funded MAE (pp) |
| :--- | ---: | ---: | ---: | ---: |
| Classical Monthly RBSA (Sharpe 1992) | 2.3634 | 0.0000 | 7.9563 | 7.8436 |
| Dynamic CovBlend + Huber + 2d Blocks | 0.6505 | 0.0000 | 2.4057 | 2.4150 |

**Takeaway:** Unconstrained derivative boxes hallucinate spurious currency-forward exposure due to cross-correlation with global equity returns; enforcing linear box bounds `[0.0, 0.0]` guarantees exact **`0.0000 pp`** derivative hallucination while preserving or slightly improving funded accuracy.

## Study 3: `T+1` Stale-Pricing Microstructure, `Mag^2` Failure & Kish Sample-Size Dilution

Evaluates asynchronous `T+1` stale pricing across `4` lag fractions over `20` seeds (`base_seed=2026`), comparing 1-day L2 `CovBlend`, the falsified squared-magnitude day-weighting heuristic, and 2-day overlapping block Huber `CovBlend`.

### Table 3A: `T+1` Stale-Pricing Attenuation Sweep

| Stale Fraction | 1d L2 Curve MAE (pp) | [Neg. Ctrl] Mag^2 Curve MAE (pp) | 2d Huber Curve MAE (pp) | 1d L2 Short-Rate Bias (pp) | 2d Huber Short-Rate Bias (pp) | 1d L2 Turnover (pp) | Mag^2 Turnover (pp) | 2d Huber Turnover (pp) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | 2.98 | 3.29 | 2.45 | +0.29 | +0.15 | 4.06 | 4.89 | 2.35 |
| 15% | 3.50 | 3.76 | 2.72 | +7.49 | +4.38 | 3.88 | 4.75 | 2.10 |
| 30% | 5.06 | 5.34 | 3.49 | +14.85 | +8.71 | 4.56 | 5.67 | 2.40 |
| 45% | 7.00 | 7.24 | 4.60 | +22.19 | +13.02 | 6.09 | 7.46 | 2.96 |

### Table 3B: Multi-Horizon `1d + 2d` Stacked Regression Kish Sample-Size Calibration

| Kish Calibration Mode | Stacked Rows | Effective Sample Size W_eff | Inflation Ratio | Relative Prior Precision | Duration Error (yr) | Curve 4-Node MAE (pp) | Total Weight MAE (pp) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive Row-Wise Stacked Kish | 251 | 170.92 | 2.00x | 0.50x | 0.206 | 2.44 | 2.32 |
| Preserved Unique-Day 1d Kish (`126d`) | 251 | 85.60 | 1.00x | 1.00x | 0.204 | 2.42 | 2.32 |

**Takeaway:** Stacking `126` 1-day rows with `125` overlapping 2-day blocks (`251` total rows) artificially doubles naive row-wise Kish $W _ {\text{eff}}$ from `85.60` to `170.92` (`2.00x`), diluting Gaussian duration-prior precision in half (`0.50x`). Anchoring $W _ {\text{eff},m}$ to the unique 1-day observation count restores intended Bayesian precision.

## Study 4: Structural-Break Size & Power Under Fat Tails (`LM-HAC` vs. Classical Chi-Square)

Evaluates `500` Monte Carlo replications on `42`-day windows under Student-`t(nu=4)` factor/residual shocks, volatility clustering, `T+1` negative first-order serial correlation (`mean ACF(1) = -0.184`), and isolated `65 bps` NAV spikes (`mean excess kurtosis = 11.92`). Under $H_1$, the portfolio executes an abrupt `+18.0 pp` reallocation from Long Gov. Bonds (7-15y) into Global Equities.

| Nominal alpha | Classical Chi-Square H0 False-Alarm (%) | LM-HAC H0 False-Alarm (%) | Classical Chi-Square H1 Power (%) | LM-HAC H1 Power (%) | LM-HAC Full-Vector Shift MAE (pp) | LM-HAC Active-Legs Shift MAE (pp) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.00% (`alpha=0.010`) | 27.8 | 0.8 | 100.0 | 96.8 | 3.67 | 4.63 |
| 0.10% (`alpha=0.001`) | 18.2 | 0.2 | 100.0 | 82.6 | 3.67 | 4.63 |

![LM-HAC Structural-Break Control and Clarabel Latency Scaling](assets/fig5_lm_hac_breaks_and_scaling.svg)

*Figure 5. Type-I false-alarm control and detection power of HC2/Winsorized LM-HAC vs. homoskedastic chi-square under fat tails (Panel A), and Clarabel interior-point solve latency scaling across K x W (Panel B).*

## Study 5: Hard vs. Soft-Slack `L1 + L2` `SOCP` Cones Under a `2.5x` Volatility Crisis

Simulates `36` sequential out-of-sample periods (`seed=2026`) under an institutional invested mandate (`Cash / T-Bills <= 20%`, requiring at least `80%` allocation to risky assets) with ex-ante daily volatility budget $\sigma _ {\text{cap}} = 47.48$ bps (origin-centered cone, $w _ {c,0} = 0$, blind to true holdings). During evaluation periods `P15..P22`, exogenous market volatility surges `2.5x` (`peak true portfolio vol = 106.1 bps`), driving every feasible simplex-and-box portfolio above $\sigma _ {\text{cap}}$.

| Cone Specification | Infeasible Crashes | Peak Realized Vol (bps) | Calm-Regime Max Slack (%) | Calm Max Abs. Weight Diff | Max KKT Complementarity | 36-Period Weight MAE (pp) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unconstrained Volatility (QP Baseline) | 0 | 100.94 | 0.0000 | 0.00e+00 | 0.00e+00 | 2.42 |
| [Neg. Ctrl] Hard SOCP Cone (`xi = 0`) | 9 (P17, P18, P19, P20, P21, P22, P23, P24, P25) | 80.86 | 0.0000 | 0.00e+00 | 1.00e-09 | 4.79 |
| Soft-Slack L1+L2 SOCP (`penalty = 400`) | 0 | 73.07 (max slack `0.256%`) | 0.0000 | 5.72e-10 | 1.00e-09 | 6.88 |

## Study 6: Four-Solver Optimality Parity & `Clarabel` `K x W` Latency Scaling

Verifies primal weight agreement against `CVXOPT` across `5` independent problem instances (`base_seed=2026`) for four QP backends (`Clarabel`, `OSQP`, `CVXOPT`, `SciPy`) and three SOCP backends (`Clarabel`, `CVXOPT`, `SciPy`), followed by a `16`-cell `(K, W)` scaling grid.

### Table 6A: Cross-Solver Primal Agreement & Solve Latency

| Problem | Solver | Median Solve (ms) | P95 Solve (ms) | Max Abs. Diff vs CVXOPT | Agreement Digits | Max Primal Violation |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| QP | Clarabel | 0.136 | 0.205 | 3.12e-13 | 12.5 | 1.11e-16 |
| QP | OSQP | 0.300 | 0.389 | 3.20e-13 | 12.5 | 2.22e-16 |
| QP | CVXOPT | 0.330 | 0.339 | 0.00e+00 | 16.0 | 0.00e+00 |
| QP | SciPy | 0.360 | 0.453 | 9.55e-09 | 8.0 | 0.00e+00 |
| SOCP | Clarabel | 0.339 | 0.368 | 9.79e-07 | 6.0 | 3.33e-16 |
| SOCP | CVXOPT | 0.927 | 0.939 | 0.00e+00 | 16.0 | 1.11e-16 |
| SOCP | SciPy | 0.923 | 1.504 | 7.49e-07 | 6.1 | 4.32e-15 |

### Table 6B: `Clarabel` Solve Latency Grid (`K` Funded Assets x `W` Window Days)

| Funded Assets K | Window Days W | L2 QP Median (ms) | L2 QP P95 (ms) | Auto-MAD Huber Median (ms) | Auto-MAD Huber P95 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 63 | 0.216 | 0.235 | 1.115 | 1.309 |
| 5 | 126 | 0.177 | 0.199 | 1.551 | 1.709 |
| 5 | 252 | 0.186 | 0.227 | 2.630 | 2.753 |
| 5 | 504 | 0.222 | 0.283 | 5.292 | 5.886 |
| 10 | 63 | 0.260 | 0.374 | 1.240 | 1.451 |
| 10 | 126 | 0.247 | 0.302 | 1.843 | 2.120 |
| 10 | 252 | 0.234 | 0.279 | 2.999 | 3.124 |
| 10 | 504 | 0.261 | 0.331 | 5.822 | 5.910 |
| 20 | 63 | 0.347 | 0.459 | 1.663 | 1.905 |
| 20 | 126 | 0.346 | 0.375 | 2.526 | 2.668 |
| 20 | 252 | 0.353 | 0.389 | 4.481 | 4.688 |
| 20 | 504 | 0.381 | 0.500 | 8.219 | 8.522 |
| 40 | 63 | 0.756 | 0.780 | 2.938 | 3.097 |
| 40 | 126 | 0.768 | 0.806 | 4.196 | 4.484 |
| 40 | 252 | 0.770 | 0.897 | 7.847 | 8.085 |
| 40 | 504 | 0.871 | 0.918 | 14.684 | 15.408 |

## Falsified Heuristics & Negative Controls

To guard against survivorship bias in methodological design, four plausible but flawed heuristics are retained as explicit negative controls in the automated test suite:

1. **Cold-Start Turnover Penalization (with $W _ {\text{warm}} = 0$ and $\lambda_m = 1.0$):** Penalizing turnover from an uninitialized first window anchors early estimates to noisy single-period weights, worsening mean MAE to `3.32 pp` (`P90 = 4.52 pp`) versus `2.84 pp` with a causal `252`-day pre-evaluation warm-start.
2. **Pure Return-Space Turnover Penalty (`CovPure`, $\eta_m = 0$):** Using an unblended covariance metric $M_m \propto H_m$ leaves zero-return swaps inside the collinear yield-curve subspace virtually unpenalized, more than doubling turnover (`8.60 pp` vs `4.32 pp`) and degrading 4-node curve MAE to `4.61 pp` (`vs 3.14 pp` for shrinkage-blended `CovBlend`).
3. **Squared-Magnitude Day Weighting, $s_t \propto \omega_t (1 + \lVert x_t \rVert _ 2^2 / \bar{m} _ 2)$:** Up-weighting high-dispersion market days elevates effective fourth-moment outlier leverage to $\lVert x_t \rVert _ 2^4$, inflating curve MAE at `45%` stale pricing to `7.24 pp` (`turnover = 7.46 pp`) compared with `4.60 pp` (`turnover = 2.96 pp`) for `2d Huber + CovBlend`.
4. **Hard `SOCP` Risk Cones ($\xi_c = 0$) in Volatility Shocks & Homoskedastic Chi-Square Break Scores Under Fat Tails:** Under an invested cash cap (`Cash / T-Bills <= 20%`), a `2.5x` volatility surge renders hard `SOCP` cones `PrimalInfeasible` in **`9` periods**, whereas exact `L1 + L2` soft-slack relaxation incurs **`0` crashes** while remaining inactive (`0.0000%` slack, `max abs. weight diff = 5.72e-10`) in calm windows. Likewise, classical homoskedastic chi-square break tests suffer **`27.8%`** Type-I false alarms at nominal `alpha = 1.0%` under Student-`t(nu=4)` tails and `T+1` MA(1) residuals, versus **`0.8%`** for `LM-HAC` (`96.8%` detection power under `+18 pp` shifts).

## References

Full bibliographic citations for all referenced works are listed in order of appearance in [README.md#references](../README.md#references).
