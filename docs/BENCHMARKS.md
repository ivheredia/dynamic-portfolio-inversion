# Quantitative Benchmark Suite & Monte Carlo Validation (`dynamic-portfolio-inversion`)

This report is deterministically generated and verified via `python -m benchmarks.run_suite --mode full` (`base_seed=2026`, 100% non-circular synthetic market laboratory, zero oracle access to true portfolio weights).

## Executive Summary

- **Collinear Curve & Overlay Recovery (`Study 1`, `50` seeds):** Reduces mean weight recovery MAE from **`10.60 pp`** (`Classical Monthly RBSA`) to **`4.08 pp`** and eliminates phantom turnover from **`85.26 pp`** down to **`4.67 pp`** (true drift-induced turnover `3.87 pp`, **`100.0%`** paired win rate).
- **Condition-Number Resilience (`Study 2`):** Maintains stable curve recovery across funded covariance condition numbers from **`157`** to **`80,627`**, while clamping spurious unfunded FX overlay hallucination to exact **`0.0000 pp`** on cash-only portfolios.
- **Microstructure & Heavy-Tailed Break Control (`Studies 3 & 4`):** Overlapping `2`-day compounded blocks mitigate `T+1` stale-pricing attenuation bias, unique-day Kish calibration prevents `2.00x` stacking dilution, and `LM-HAC` holds Type-I false alarms near nominal significance (`0.8%` vs `27.0%` for classical chi-square at `alpha = 1.0%`).
- **Crisis Feasibility & Numerical Parity (`Studies 5 & 6`):** Exact `L1 + L2` soft-slack `SOCP` cones survive a `2.5x` volatility shock with **`0` crashes** (vs **`9` `PrimalInfeasible` crashes** for hard `SOCP`), and `Clarabel` matches `CVXOPT`/`OSQP` to `> 12` digits in QP (`> 6` digits in SOCP) at sub-millisecond median QP latencies through `K = 40` assets.

### Representative Single-Fund Panel (`seed=2026`, `kappa = 4,576`)

| Method | Weight MAE (pp) | Weight RMSE (pp) | Mean L1 Turnover (pp) | OOS Adj. R2 | OOS TE (bps) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Classical Monthly RBSA (Sharpe 1992) | 10.02 | 13.04 | 71.83 | 0.7906 | 15.33 |
| Rolling EWMA + Isotropic Turnover QP | 5.24 | 6.87 | 5.16 | 0.8160 | 14.38 |
| Dynamic CovBlend + Huber + 2d Blocks | 4.39 | 5.30 | 3.92 | 0.8081 | 14.69 |

## Reproducibility & Zero-Drift Verification

```bash
# Fast CI validation (< 8 seconds, 4 seeds)
.venv/bin/python -m benchmarks.run_suite --mode quick --output-dir /tmp/dpi_quick_bench

# Full 50-seed canonical benchmark regeneration (writes docs/BENCHMARKS.md and docs/assets/fig1..5.svg)
.venv/bin/python -m benchmarks.run_suite --mode full

# Strict character-for-character and deterministic SVG sync check (CI / pre-release gate)
.venv/bin/python -m benchmarks.run_suite --mode full --check
```

## Study 1: Multi-Seed Ablation Ladder (`50` Monte Carlo Seeds)

Evaluates nine progressive specifications and two falsified negative controls across `50` independent synthetic multi-asset funds (`seeds 2026..2075`, `36` out-of-sample evaluation periods after `12` warm-up periods, `30%` `T+1` stale pricing, Student-`t(nu=5)` shocks, `65 bps` jump outliers, and `3.87 pp` mean true L1 turnover). Specification 9 injects a strictly causal 2-period-lagged aggregate duration report ($\tilde{D}_m = d_{\text{true}}^\top w_{m-2}^\ast + \varepsilon_m$, $\sigma_{\varepsilon,\text{dur}} = 0.20$ yr) evaluated against mismatched benchmark proxy durations (`d_proxy != d_true`) with zero access to individual asset weights.

| Method | Role | Weight MAE Mean +/- SD (pp) | MAE [P10, P50, P90] (pp) | Weight RMSE (pp) | Curve 4-Node MAE (pp) | FX Overlay MAE (pp) | Mean L1 Turnover (pp) | OOS Adj. R2 | OOS TE (bps) | Paired Win vs RBSA (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Classical Monthly RBSA (Sharpe 1992) | Estimator | 10.60 +/- 0.46 | [10.01, 10.63, 11.25] | 13.70 | 13.05 | 4.12 | 85.26 | 0.7794 | 16.13 | 0.0 |
| [Neg. Control] Cold-Start Turnover QP | Neg. Control | 6.05 +/- 0.66 | [5.36, 5.95, 7.01] | 8.07 | 6.49 | 1.87 | 5.60 | 0.8148 | 14.78 | 100.0 |
| [Neg. Control] Pure Return-Space Penalty (CovPure, eta=0) | Neg. Control | 6.45 +/- 0.57 | [5.69, 6.48, 7.28] | 8.53 | 7.17 | 1.80 | 11.78 | 0.8142 | 14.80 | 100.0 |
| Causal Warm-Start + EWMA L2 (No Turnover) | Estimator | 7.88 +/- 0.50 | [7.25, 7.84, 8.48] | 10.39 | 9.48 | 2.13 | 33.33 | 0.8101 | 14.96 | 100.0 |
| Rolling EWMA + Isotropic Turnover QP | Estimator | 5.18 +/- 0.52 | [4.56, 5.24, 5.83] | 7.00 | 4.93 | 1.92 | 5.31 | 0.8157 | 14.74 | 100.0 |
| Rolling EWMA + CovBlend Turnover QP | Estimator | 5.50 +/- 0.55 | [4.78, 5.48, 6.22] | 7.35 | 5.56 | 1.80 | 5.56 | 0.8156 | 14.74 | 100.0 |
| Dynamic CovBlend + Auto-MAD Huber (1d) | Estimator | 5.04 +/- 0.38 | [4.58, 5.00, 5.56] | 6.81 | 4.86 | 1.59 | 3.90 | 0.8171 | 14.68 | 100.0 |
| Dynamic CovBlend + Huber + 2d Blocks | Estimator | 4.16 +/- 0.65 | [3.45, 4.01, 5.03] | 5.42 | 4.60 | 1.62 | 4.69 | 0.8064 | 15.11 | 100.0 |
| Dynamic CovBlend + Huber + 2d Blocks + Noisy Lagged Duration Prior | Estimator | 4.08 +/- 0.71 | [3.38, 3.91, 5.01] | 5.30 | 4.44 | 1.62 | 4.67 | 0.8043 | 15.19 | 100.0 |

![Multi-Seed Monte Carlo Ablation Ladder and Yield-Curve Collinearity Sweep](assets/fig4_multiseed_ablation_and_kappa_sweep.svg)

**Takeaway:** Across `50` seeds, `Dynamic CovBlend + Huber + 2d Blocks + Noisy Lagged Duration Prior` reduces mean weight MAE by **61.6%** (`10.60 pp` to `4.08 pp`), cuts collinear 4-node curve MAE from `13.05 pp` to `4.44 pp`, and lowers mean L1 turnover by **94.5%** (`85.26 pp` to `4.67 pp` vs `3.87 pp` true turnover) with a **100.0%** paired win rate.

## Study 2: Yield-Curve Collinearity Sweep (`kappa` in `[157, 80,627]`) & Zero-Overlay Box Clamp

Scales fixed-income specific volatility across `5` collinearity regimes over `20` seeds (`base_seed=2026`), sweeping the funded sample covariance condition number from `157.2` to `80,626.8`.

### Table 2A: Parametric Condition-Number Sweep

| Specific-Vol Scale | Empirical Funded kappa | Population Funded kappa | RBSA MAE (pp) | Isotropic QP MAE (pp) | CovBlend + Huber + 2d MAE (pp) | + Duration Prior MAE (pp) | RBSA Curve MAE (pp) | + Duration Prior Curve MAE (pp) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5.50x | 157.2 | 148.2 | 7.33 | 4.58 | 2.90 | 2.75 | 7.61 | 2.43 |
| 2.20x | 968.3 | 917.1 | 9.30 | 4.94 | 3.60 | 3.47 | 10.98 | 3.52 |
| 1.00x | 4,654.8 | 4,409.8 | 10.60 | 5.15 | 4.13 | 4.04 | 13.18 | 4.37 |
| 0.48x | 20,163.4 | 19,094.9 | 11.04 | 5.12 | 4.13 | 4.11 | 13.92 | 4.39 |
| 0.24x | 80,626.8 | 76,332.3 | 11.15 | 5.08 | 4.02 | 4.01 | 14.12 | 4.18 |

### Table 2B: Cash-Only Fund Zero-Overlay Linear Box Clamp (`w_true_overlay == 0`)

| Method | Open Box [-15%, +15%] FX MAE (pp) | Clamped [0%, 0%] FX MAE (pp) | Open Box Funded MAE (pp) | Clamped Funded MAE (pp) |
| :--- | ---: | ---: | ---: | ---: |
| Classical Monthly RBSA (Sharpe 1992) | 4.0510 | 0.0000 | 11.6939 | 11.6376 |
| Dynamic CovBlend + Huber + 2d Blocks | 1.0440 | 0.0000 | 4.5173 | 4.5142 |

**Takeaway:** Unconstrained derivative boxes hallucinate spurious currency-forward exposure due to cross-correlation with global equity returns; enforcing linear box bounds `[0.0, 0.0]` guarantees exact **`0.0000 pp`** derivative hallucination while preserving or slightly improving funded accuracy.

## Study 3: `T+1` Stale-Pricing Microstructure, `Mag^2` Failure & Kish Sample-Size Dilution

Evaluates asynchronous `T+1` stale pricing across `4` lag fractions over `20` seeds (`base_seed=2026`), comparing 1-day L2 `CovBlend`, the falsified squared-magnitude day-weighting heuristic, and 2-day overlapping block Huber `CovBlend`.

### Table 3A: `T+1` Stale-Pricing Attenuation Sweep

| Stale Fraction | 1d L2 Curve MAE (pp) | [Neg. Ctrl] Mag^2 Curve MAE (pp) | 2d Huber Curve MAE (pp) | 1d L2 Short-Rate Bias (pp) | 2d Huber Short-Rate Bias (pp) | 1d L2 Turnover (pp) | Mag^2 Turnover (pp) | 2d Huber Turnover (pp) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | 4.13 | 4.76 | 3.63 | +0.17 | -0.02 | 5.31 | 6.57 | 4.28 |
| 15% | 4.53 | 5.04 | 3.89 | +6.71 | +3.77 | 5.39 | 6.69 | 4.36 |
| 30% | 5.50 | 5.91 | 4.52 | +13.24 | +7.55 | 5.62 | 7.05 | 4.66 |
| 45% | 6.80 | 7.13 | 5.30 | +19.79 | +11.33 | 5.97 | 7.53 | 5.14 |

### Table 3B: Multi-Horizon `1d + 2d` Stacked Regression Kish Sample-Size Calibration

| Kish Calibration Mode | Stacked Rows | Effective Sample Size W_eff | Inflation Ratio | Relative Prior Precision | Duration Error (yr) | Curve 4-Node MAE (pp) | Total Weight MAE (pp) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive Row-Wise Stacked Kish | 251 | 170.92 | 2.00x | 0.50x | 0.752 | 4.69 | 4.59 |
| Preserved Unique-Day 1d Kish (`126d`) | 251 | 85.60 | 1.00x | 1.00x | 0.690 | 4.64 | 4.57 |

**Takeaway:** Stacking `126` 1-day rows with `125` overlapping 2-day blocks (`251` total rows) artificially doubles naive row-wise Kish $W_{\text{eff}}$ from `85.60` to `170.92` (`2.00x`), diluting Gaussian duration-prior precision in half (`0.50x`). Anchoring `effective_sample_size` to the unique 1-day observation count restores intended Bayesian precision.

## Study 4: Structural-Break Size & Power Under Fat Tails (`LM-HAC` vs. Classical Chi-Square)

Evaluates `500` Monte Carlo replications on `42`-day windows under Student-`t(nu=4)` factor/residual shocks, volatility clustering, `T+1` negative first-order serial correlation (`mean ACF(1) = -0.184`), and isolated `65 bps` NAV spikes (`mean excess kurtosis = 11.92`). Under $H_1$, the portfolio executes an abrupt `+18.0 pp` reallocation from `govt_long` into `global_equity`.

| Nominal alpha | Classical Chi-Square H0 False-Alarm (%) | LM-HAC H0 False-Alarm (%) | Classical Chi-Square H1 Power (%) | LM-HAC H1 Power (%) | LM-HAC Full-Vector Shift MAE (pp) | LM-HAC Active-Legs Shift MAE (pp) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.00% (`alpha=0.010`) | 27.0 | 0.8 | 100.0 | 97.2 | 3.69 | 4.50 |
| 0.10% (`alpha=0.001`) | 17.6 | 0.2 | 100.0 | 81.4 | 3.69 | 4.50 |

![LM-HAC Structural-Break Control and Clarabel Latency Scaling](assets/fig5_lm_hac_breaks_and_scaling.svg)

## Study 5: Hard vs. Soft-Slack `L1 + L2` `SOCP` Cones Under a `2.5x` Volatility Crisis

Simulates `36` sequential out-of-sample periods (`seed=2026`) under an institutional invested mandate (`w_short_rate <= 20%`, requiring at least `80%` allocation to risky assets) with ex-ante daily volatility budget `sigma_cap = 43.62 bps` (`w_center=None`, zero oracle centering). During evaluation periods `P15..P22`, exogenous market volatility surges `2.5x` (`peak true portfolio vol = 93.1 bps`), driving every feasible simplex-and-box portfolio above `sigma_cap`.

| Cone Specification | Infeasible Crashes | Peak Realized Vol (bps) | Calm-Regime Max Slack (%) | Calm Max |Delta w| vs Unconstrained | Max KKT Complementarity | 36-Period Weight MAE (pp) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unconstrained Volatility (QP Baseline) | 0 | 87.85 | 0.0000 | 0.00e+00 | 0.00e+00 | 2.54 |
| [Neg. Ctrl] Hard SOCP Cone (`xi = 0`) | 9 (P17, P18, P19, P20, P21, P22, P23, P24, P25) | 74.14 | 0.0000 | 0.00e+00 | 1.84e-09 | 4.48 |
| Soft-Slack L1+L2 SOCP (`penalty = 400`) | 0 | 68.84 (max slack `0.252%`) | 0.0000 | 9.03e-10 | 1.84e-09 | 6.06 |

## Study 6: Four-Solver Optimality Parity & `Clarabel` `K x W` Latency Scaling

Verifies primal weight agreement against `CVXOPT` across `5` independent problem instances (`base_seed=2026`) for four QP backends (`Clarabel`, `OSQP`, `CVXOPT`, `SciPy`) and three SOCP backends (`Clarabel`, `CVXOPT`, `SciPy`), followed by a `16`-cell `(K, W)` scaling grid.

### Table 6A: Cross-Solver Primal Agreement & Solve Latency

| Problem | Solver | Median Solve (ms) | P95 Solve (ms) | Max |w - w_CVXOPT| | Agreement Digits | Max Primal Violation |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| QP | Clarabel | 0.170 | 0.228 | 2.69e-13 | 12.6 | 2.22e-16 |
| QP | OSQP | 0.304 | 0.423 | 2.60e-13 | 12.6 | 2.22e-16 |
| QP | CVXOPT | 0.335 | 0.417 | 0.00e+00 | 16.0 | 1.11e-16 |
| QP | SciPy | 0.392 | 0.474 | 1.38e-08 | 7.9 | 1.11e-16 |
| SOCP | Clarabel | 0.347 | 0.400 | 2.95e-07 | 6.5 | 2.22e-16 |
| SOCP | CVXOPT | 0.941 | 1.078 | 0.00e+00 | 16.0 | 0.00e+00 |
| SOCP | SciPy | 0.892 | 1.156 | 8.70e-07 | 6.1 | 4.63e-15 |

### Table 6B: `Clarabel` Solve Latency Grid (`K` Funded Assets x `W` Window Days)

| Funded Assets K | Window Days W | L2 QP Median (ms) | L2 QP P95 (ms) | Auto-MAD Huber Median (ms) | Auto-MAD Huber P95 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 63 | 0.188 | 0.221 | 1.102 | 1.136 |
| 5 | 126 | 0.180 | 0.207 | 1.597 | 1.702 |
| 5 | 252 | 0.175 | 0.307 | 2.486 | 3.057 |
| 5 | 504 | 0.233 | 0.320 | 5.141 | 6.050 |
| 10 | 63 | 0.220 | 0.241 | 1.198 | 1.321 |
| 10 | 126 | 0.221 | 0.230 | 1.812 | 1.974 |
| 10 | 252 | 0.238 | 0.290 | 3.085 | 3.248 |
| 10 | 504 | 0.290 | 0.365 | 5.701 | 6.006 |
| 20 | 63 | 0.344 | 0.514 | 1.616 | 1.869 |
| 20 | 126 | 0.354 | 0.437 | 2.629 | 2.672 |
| 20 | 252 | 0.377 | 0.575 | 4.478 | 4.963 |
| 20 | 504 | 0.410 | 0.511 | 8.279 | 9.005 |
| 40 | 63 | 0.762 | 0.789 | 2.983 | 3.188 |
| 40 | 126 | 0.750 | 0.957 | 4.120 | 4.449 |
| 40 | 252 | 0.835 | 0.869 | 7.668 | 8.076 |
| 40 | 504 | 0.810 | 0.878 | 14.728 | 15.067 |

## Falsified Heuristics & Negative Controls

To guard against survivorship bias in methodological design, four plausible but flawed heuristics are retained as explicit negative controls in the automated test suite:

1. **Cold-Start Turnover Penalization (`warm_start_days=0`, `lam_turn=1.0`):** Penalizing turnover from an uninitialized first window anchors early estimates to noisy single-period weights, worsening mean MAE to `6.05 pp` (`P90 = 7.01 pp`) versus `5.50 pp` with a causal `252`-day pre-evaluation warm-start.
2. **Pure Return-Space Turnover Penalty (`CovPure`, `eta=0.0`):** Using an unblended covariance metric $M_m \propto H_m$ leaves zero-return swaps inside the collinear yield-curve subspace virtually unpenalized, more than doubling turnover (`11.78 pp` vs `5.56 pp`) and degrading 4-node curve MAE to `7.17 pp` (`vs 5.56 pp` for shrinkage-blended `CovBlend`).
3. **Squared-Magnitude Day Weighting ($s_t \propto \omega_t (1 + \|x_t\|_2^2 / \bar{m}_2)$):** Up-weighting high-dispersion market days elevates effective fourth-moment outlier leverage to $\|x_t\|_2^4$, inflating curve MAE at `45%` stale pricing to `7.13 pp` (`turnover = 7.53 pp`) compared with `5.30 pp` (`turnover = 5.14 pp`) for `2d Huber + CovBlend`.
4. **Hard `SOCP` Risk Cones (`xi = 0`) in Volatility Shocks & Homoskedastic Chi-Square Break Scores Under Fat Tails:** Under an invested cash cap (`w_short_rate <= 20%`), a `2.5x` volatility surge renders hard `SOCP` cones `PrimalInfeasible` in **`9` periods**, whereas exact `L1 + L2` soft-slack relaxation incurs **`0` crashes** while remaining inactive (`0.0000%` slack, `max |Delta w| = 9.03e-10`) in calm windows. Likewise, classical homoskedastic chi-square break tests suffer **`27.0%`** Type-I false alarms at nominal `alpha = 1.0%` under Student-`t(nu=4)` tails and `T+1` MA(1) residuals, versus **`0.8%`** for `LM-HAC` (`97.2%` detection power under `+18 pp` shifts).
