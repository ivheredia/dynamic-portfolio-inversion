"""Studies 5 and 6: Hard vs soft-slack SOCP 2.5x volatility crisis and 4-solver parity/scaling benchmarks."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray
from sklearn.covariance import LedoitWolf

from benchmarks.studies_ablation_and_collinearity import (
    DEFAULT_BASE_SEED,
    _as_readonly_f64,
    _propagate_buy_and_hold_drift,
    _simulate_period_targets,
)
from portfolio_inversion import (
    ConicDiagnostics,
    ConicRiskConstraint,
    FloatArray,
    IntArray,
    LinearConstraints,
    SyntheticMarketConfig,
    build_qp_matrices,
    compute_sample_weights,
    evaluate_weight_recovery,
    generate_synthetic_fund,
    invert_window,
    psd_sqrt_factor,
    select_regularization_oos_cv,
    solve_huber_clarabel,
    solve_qp_clarabel,
    solve_qp_cvxopt,
    solve_qp_osqp,
    solve_qp_scipy,
    solve_socp_clarabel,
    solve_socp_cvxopt,
    solve_socp_scipy_reference,
)
from portfolio_inversion.synthetic import (
    _ALL_ASSET_NAMES,
    _BPS_SCALE,
    _DAILY_DRIFT,
    _EQUITY_COL,
    _FACTOR_LOADINGS,
    _FACTOR_VOLS,
    _N_BASIS,
    _N_FACTORS,
    _OUTLIER_MAGNITUDE_HIGH,
    _OUTLIER_MAGNITUDE_LOW,
    _RET_FLOOR,
    _STALE_COLS,
)
from portfolio_inversion.synthetic import _N_FUNDED as _FUNDED_COUNT
from portfolio_inversion.synthetic import _SPECIFIC_VOLS as _BASE_SPECIFIC_VOLS
from portfolio_inversion.synthetic import _STD_FLOOR as _BASIS_STD_FLOOR
from portfolio_inversion.synthetic import _sample_shocks as _sample_student_or_gaussian

DEFAULT_CRISIS_SEED: Final[int] = DEFAULT_BASE_SEED
DEFAULT_SOLVER_TRIALS: Final[int] = 5

CRISIS_START_EVAL_PERIOD: Final[int] = 15
CRISIS_END_EVAL_PERIOD: Final[int] = 22
CRISIS_VOL_MULTIPLIER: Final[float] = 2.5
CRISIS_SHORT_RATE_CAP: Final[float] = 0.20
SOFT_SLACK_PENALTY: Final[float] = 400.0
CALM_CAP_HEADROOM_MULT: Final[float] = 1.30

SCALING_K_GRID: Final[tuple[int, ...]] = (5, 10, 20, 40)
SCALING_W_GRID: Final[tuple[int, ...]] = (63, 126, 252, 504)

_CRISIS_PANEL_STALE_FRACTION: Final[float] = 0.05
_CRISIS_REGULARIZATION_GAMMA: Final[float] = 0.15
_CRISIS_SINGLE_DAY_BLOCK: Final[int] = 1
_WARMUP_CAP_CALIBRATION_PERIODS: Final[int] = 4
_ROLLING_WINDOW_DAYS: Final[int] = 126
_ROLLING_HALFLIFE_DAYS: Final[float] = 35.0
_SCALING_LAM_TURN: Final[float] = 1.0

_PCT_SCALE: Final[float] = 100.0
_BPS_PER_UNIT: Final[float] = 10000.0
_MS_PER_SECOND: Final[float] = 1000.0
_P95_QUANTILE: Final[float] = 95.0
_MAX_AGREEMENT_DIGITS_FLOOR: Final[float] = 1e-16

_PARITY_WIN_START: Final[int] = 126
_PARITY_WIN_END: Final[int] = 252
_PARITY_PREV_PERIOD: Final[int] = 5
_PARITY_LAM_TURN: Final[float] = 1.5
_PARITY_GAMMA_PRIOR: Final[float] = 0.50
_PARITY_SOCP_CAP_RATIO: Final[float] = 0.80

_SCALING_N_FACTORS: Final[int] = 4
_SCALING_LOADING_STD: Final[float] = 0.006
_SCALING_SPECIFIC_STD: Final[float] = 0.001
_SCALING_IDIO_STD: Final[float] = 0.0005
_SCALING_BOX_UPPER: Final[float] = 0.50
_SCALING_TRUE_CAP: Final[float] = 0.45
_SCALING_DIRICHLET_CONC: Final[float] = 2.0
_SCALING_COV_BLEND_ETA: Final[float] = 0.25
_SCALING_SEED_STRIDE: Final[int] = 100

type _QpSolverCallable = Callable[[FloatArray, FloatArray, LinearConstraints], FloatArray]
type _SocpSolverCallable = Callable[
    [FloatArray, FloatArray, LinearConstraints, Sequence[ConicRiskConstraint]],
    tuple[FloatArray, ConicDiagnostics],
]


@dataclass(frozen=True, slots=True)
class SocpCrisisStudyResult:
    """Complete output of Study 5 (Hard vs Soft-Slack L1+L2 SOCP cones through a 2.5x volatility shock)."""

    seed: int
    n_eval_periods: int
    eval_periods: tuple[int, ...]
    crisis_start_eval_period: int
    crisis_end_eval_period: int
    crisis_vol_multiplier: float
    short_rate_cap: float
    soft_slack_penalty: float
    sigma_cap_bps: float
    true_daily_vol_bps: FloatArray
    nosocp_daily_vol_bps: FloatArray
    hard_socp_daily_vol_bps: FloatArray
    soft_socp_daily_vol_bps: FloatArray
    soft_slack_pct_series: FloatArray
    hard_infeasible_eval_periods: tuple[int, ...]
    calm_eval_periods: tuple[int, ...]
    hard_infeasible_count: int
    soft_infeasible_count: int
    calm_max_slack_pct: float
    calm_max_weight_diff_vs_nosocp: float
    calm_single_step_max_weight_diff: float
    max_complementarity_residual: float
    nosocp_mae_pp: float
    hard_socp_mae_pp: float
    soft_socp_mae_pp: float

    @property
    def hard_infeasible_periods(self) -> int:
        """Alias returning ``hard_infeasible_count``."""
        return self.hard_infeasible_count

    @property
    def soft_infeasible_periods(self) -> int:
        """Alias returning ``soft_infeasible_count``."""
        return self.soft_infeasible_count

    @property
    def calm_max_weight_diff_vs_unconstrained(self) -> float:
        """Alias returning ``calm_max_weight_diff_vs_nosocp``."""
        return self.calm_max_weight_diff_vs_nosocp


@dataclass(frozen=True, slots=True)
class SolverParityRow:
    """Primal weight agreement vs CVXOPT and timing summary for one QP or SOCP optimization backend."""

    problem_class: str
    solver_name: str
    median_solve_ms: float
    p95_solve_ms: float
    max_abs_weight_diff_vs_cvxopt: float
    agreement_digits_vs_cvxopt: float
    max_primal_violation: float


@dataclass(frozen=True, slots=True)
class LatencyGridCell:
    """Clarabel L2 QP and Auto-MAD Huber solve latencies on one ``(K, W)`` scaling cell."""

    n_assets: int
    window_days: int
    qp_median_solve_ms: float
    qp_p95_solve_ms: float
    huber_median_solve_ms: float
    huber_p95_solve_ms: float


@dataclass(frozen=True, slots=True)
class SolverBenchmarkResult:
    """Complete output of Study 6 (4-solver QP parity, 3-solver SOCP parity, and 16-cell K x W scaling)."""

    n_trials: int
    base_seed: int
    qp_parity_rows: tuple[SolverParityRow, ...]
    socp_parity_rows: tuple[SolverParityRow, ...]
    k_grid: tuple[int, ...]
    w_grid: tuple[int, ...]
    scaling_grid: tuple[LatencyGridCell, ...]

    @property
    def parity_rows(self) -> tuple[SolverParityRow, ...]:
        """Concatenated tuple of ``qp_parity_rows`` followed by ``socp_parity_rows``."""
        return (*self.qp_parity_rows, *self.socp_parity_rows)


@dataclass(frozen=True, slots=True)
class _CrisisMarketPanel:
    config: SyntheticMarketConfig
    constraints: LinearConstraints
    x_daily: FloatArray
    y_daily: FloatArray
    w_true_periods: FloatArray
    period_starts: IntArray
    period_ends: IntArray
    vol_multiplier_daily: FloatArray


@dataclass(frozen=True, slots=True)
class _ParityProblemInstance:
    constraints: LinearConstraints
    p_mat: FloatArray
    q_vec: FloatArray
    hard_cone: ConicRiskConstraint


def _build_invested_mandate_constraints(
    funded_mask: NDArray[np.bool_],
    *,
    short_rate_cap: float,
    equity_cap: float,
    overlay_cap: float,
) -> LinearConstraints:
    n_assets = int(funded_mask.shape[0])
    eye_k = np.eye(n_assets, dtype=np.float64)
    lower_neg = np.array(
        [0.0] * _FUNDED_COUNT + ([overlay_cap] if n_assets > _FUNDED_COUNT else []),
        dtype=np.float64,
    )
    middle_ones = [1.0] * (_EQUITY_COL - 1)
    upper_funded = [short_rate_cap, *middle_ones, equity_cap]
    upper_pos = np.array(
        upper_funded + ([overlay_cap] if n_assets > _FUNDED_COUNT else []),
        dtype=np.float64,
    )
    return LinearConstraints(
        A_eq=funded_mask.astype(np.float64)[None, :],
        b_eq=np.array([1.0], dtype=np.float64),
        G_ineq=np.vstack([-eye_k, eye_k]),
        h_ineq=np.concatenate([lower_neg, upper_pos]),
    )


def _generate_crisis_panel(seed: int) -> _CrisisMarketPanel:
    if seed < 0:
        raise ValueError(f"seed must be >= 0, got {seed}.")
    cfg = SyntheticMarketConfig(seed=seed, stale_fraction=_CRISIS_PANEL_STALE_FRACTION)
    n_assets = len(_ALL_ASSET_NAMES)
    funded_mask = np.array([idx < _FUNDED_COUNT for idx in range(n_assets)], dtype=np.bool_)
    rng = np.random.default_rng(cfg.seed)
    total_obs = cfg.n_periods * cfg.days_per_period

    period_starts = np.arange(cfg.n_periods, dtype=np.int64) * cfg.days_per_period
    period_ends = np.arange(1, cfg.n_periods + 1, dtype=np.int64) * cfg.days_per_period
    crisis_start_idx = cfg.warmup_periods + CRISIS_START_EVAL_PERIOD - 1
    crisis_end_idx = cfg.warmup_periods + CRISIS_END_EVAL_PERIOD - 1
    vol_mult = np.ones(total_obs, dtype=np.float64)
    vol_mult[int(period_starts[crisis_start_idx]) : int(period_ends[crisis_end_idx])] = CRISIS_VOL_MULTIPLIER

    z_factors = _sample_student_or_gaussian(rng, (total_obs, _N_FACTORS), cfg.student_df)
    z_specific = _sample_student_or_gaussian(rng, (total_obs, n_assets), cfg.student_df)
    loadings_k = _FACTOR_LOADINGS[:n_assets]
    spec_vols_k = _BASE_SPECIFIC_VOLS[:n_assets]
    drift_k = _DAILY_DRIFT[:n_assets]
    daily_innov = ((z_factors * _FACTOR_VOLS[None, :]) @ loadings_k.T + z_specific * spec_vols_k[None, :]) * vol_mult[
        :, None
    ]
    x_daily = np.maximum(drift_k[None, :] + daily_innov, _RET_FLOOR)

    w_target = _simulate_period_targets(cfg, n_assets, rng)
    w_close, w_daily = _propagate_buy_and_hold_drift(
        w_target,
        x_daily,
        funded_mask,
        period_starts=period_starts,
        period_ends=period_ends,
    )

    x_effective = x_daily.copy()
    x_lagged = np.vstack([np.zeros((1, len(_STALE_COLS))), x_daily[:-1, _STALE_COLS]])
    x_effective[:, _STALE_COLS] = (1.0 - cfg.stale_fraction) * x_daily[:, _STALE_COLS] + cfg.stale_fraction * x_lagged

    basis_factors = z_factors[:, :_N_BASIS]
    basis_std = basis_factors / np.maximum(np.std(basis_factors, axis=0, keepdims=True), _BASIS_STD_FLOOR)
    basis_sigma = (cfg.basis_tracking_noise_bps * _BPS_SCALE) / float(np.sqrt(float(_N_BASIS)))
    basis_parts = [
        basis_std[int(s) : int(e)] @ rng.normal(0.0, basis_sigma, size=_N_BASIS)
        for s, e in zip(period_starts, period_ends, strict=True)
    ]
    idio_noise = (
        _sample_student_or_gaussian(rng, (total_obs,), cfg.student_df)
        * (cfg.idiosyncratic_noise_bps * _BPS_SCALE)
        * vol_mult
    )
    jump_hits = rng.random(size=total_obs) < cfg.outlier_prob
    jump_signs = rng.choice(np.array([-1.0, 1.0]), size=total_obs)
    jump_mags = rng.uniform(_OUTLIER_MAGNITUDE_LOW, _OUTLIER_MAGNITUDE_HIGH, size=total_obs)
    jumps = jump_hits * jump_signs * jump_mags * (cfg.outlier_scale_bps * _BPS_SCALE)
    y_daily = np.asarray(
        np.sum(w_daily * x_effective, axis=1) + np.concatenate(basis_parts) + idio_noise + jumps,
        dtype=np.float64,
    )

    constraints = _build_invested_mandate_constraints(
        funded_mask,
        short_rate_cap=CRISIS_SHORT_RATE_CAP,
        equity_cap=cfg.max_equity_weight,
        overlay_cap=cfg.max_overlay_weight,
    )
    return _CrisisMarketPanel(
        config=cfg,
        constraints=constraints,
        x_daily=x_daily,
        y_daily=y_daily,
        w_true_periods=w_close,
        period_starts=period_starts,
        period_ends=period_ends,
        vol_multiplier_daily=vol_mult,
    )


def _estimate_causal_sqrt_cov(x_win: FloatArray) -> FloatArray:
    cov_lw = np.asarray(LedoitWolf(assume_centered=False).fit(x_win).covariance_, dtype=np.float64)
    return psd_sqrt_factor(cov_lw)


def _calibrate_ex_ante_sigma_cap(panel: _CrisisMarketPanel, w_warm_start: FloatArray) -> float:
    warmup_stop = panel.config.warmup_periods
    warmup_start = max(0, warmup_stop - _WARMUP_CAP_CALIBRATION_PERIODS)
    warmup_vols: list[float] = []
    for p_idx in range(warmup_start, warmup_stop):
        p_end = int(panel.period_ends[p_idx])
        x_win = panel.x_daily[max(0, p_end - _ROLLING_WINDOW_DAYS) : p_end]
        l_fac = _estimate_causal_sqrt_cov(x_win)
        warmup_vols.append(float(np.linalg.norm(l_fac @ w_warm_start, ord=2)))
    return CALM_CAP_HEADROOM_MULT * max(warmup_vols)


def run_socp_crisis_study(*, seed: int = DEFAULT_CRISIS_SEED) -> SocpCrisisStudyResult:
    """Run Study 5: Hard vs Soft-Slack L1+L2 SOCP cones across a 36-period 2.5x volatility shock."""
    panel = _generate_crisis_panel(seed)
    ws_end = int(panel.period_starts[panel.config.warmup_periods])
    p_ws, q_ws = build_qp_matrices(
        panel.x_daily[:ws_end],
        panel.y_daily[:ws_end],
        gamma_prior=_CRISIS_REGULARIZATION_GAMMA,
    )
    w_ws = solve_qp_clarabel(p_ws, q_ws, panel.constraints)
    sigma_cap = _calibrate_ex_ante_sigma_cap(panel, w_ws)
    cv_reg = select_regularization_oos_cv(
        panel.x_daily[:ws_end],
        panel.y_daily[:ws_end],
        panel.constraints,
        period_starts=panel.period_starts[: panel.config.warmup_periods],
        period_ends=panel.period_ends[: panel.config.warmup_periods],
        window_days=_ROLLING_WINDOW_DAYS,
        halflife_days=_ROLLING_HALFLIFE_DAYS,
        block_days=_CRISIS_SINGLE_DAY_BLOCK,
    )

    n_eval = panel.config.n_periods - panel.config.warmup_periods
    eval_periods = tuple(range(1, n_eval + 1))

    w_prev_no = w_ws.copy()
    w_prev_hard = w_ws.copy()
    w_prev_soft = w_ws.copy()

    w_hist_no = np.zeros((n_eval, panel.constraints.n_assets), dtype=np.float64)
    w_hist_hard = np.zeros((n_eval, panel.constraints.n_assets), dtype=np.float64)
    w_hist_soft = np.zeros((n_eval, panel.constraints.n_assets), dtype=np.float64)

    true_vols_bps = np.zeros(n_eval, dtype=np.float64)
    nosocp_vols_bps = np.zeros(n_eval, dtype=np.float64)
    hard_vols_bps = np.zeros(n_eval, dtype=np.float64)
    soft_vols_bps = np.zeros(n_eval, dtype=np.float64)
    soft_slacks_pct = np.zeros(n_eval, dtype=np.float64)

    hard_infeasible_periods: list[int] = []
    calm_periods: list[int] = []
    pre_crisis_diffs: list[float] = []
    calm_single_step_diffs: list[float] = []
    calm_slacks: list[float] = []
    complementarity_residuals: list[float] = []
    soft_infeasible_count = 0

    for step_idx, eval_period in enumerate(eval_periods):
        p_idx = panel.config.warmup_periods + step_idx
        p_end = int(panel.period_ends[p_idx])
        win_start = max(0, p_end - _ROLLING_WINDOW_DAYS)
        x_win = panel.x_daily[win_start:p_end]
        y_win = panel.y_daily[win_start:p_end]
        l_fac = _estimate_causal_sqrt_cov(x_win)

        res_no = invert_window(
            x_win,
            y_win,
            panel.constraints,
            loss="l2",
            w_prev=w_prev_no,
            lam_turn=cv_reg.lam_turn,
            gamma_prior=_CRISIS_REGULARIZATION_GAMMA,
            halflife_days=_ROLLING_HALFLIFE_DAYS,
            penalty_metric="cov_blend",
            penalty_blend_eta=cv_reg.penalty_blend_eta,
        )

        hard_cone = ConicRiskConstraint(L_factor=l_fac, sigma_cap=sigma_cap, soft_slack_penalty=None)
        try:
            res_hard = invert_window(
                x_win,
                y_win,
                panel.constraints,
                loss="l2",
                w_prev=w_prev_hard,
                lam_turn=cv_reg.lam_turn,
                gamma_prior=_CRISIS_REGULARIZATION_GAMMA,
                halflife_days=_ROLLING_HALFLIFE_DAYS,
                penalty_metric="cov_blend",
                penalty_blend_eta=cv_reg.penalty_blend_eta,
                conic_constraints=(hard_cone,),
            )
            w_prev_hard = res_hard.weights
            if res_hard.conic_diagnostics is not None:
                complementarity_residuals.append(res_hard.conic_diagnostics.complementarity_residual)
        except RuntimeError:
            hard_infeasible_periods.append(eval_period)

        soft_cone = ConicRiskConstraint(L_factor=l_fac, sigma_cap=sigma_cap, soft_slack_penalty=SOFT_SLACK_PENALTY)
        try:
            res_soft = invert_window(
                x_win,
                y_win,
                panel.constraints,
                loss="l2",
                w_prev=w_prev_soft,
                lam_turn=cv_reg.lam_turn,
                gamma_prior=_CRISIS_REGULARIZATION_GAMMA,
                halflife_days=_ROLLING_HALFLIFE_DAYS,
                penalty_metric="cov_blend",
                penalty_blend_eta=cv_reg.penalty_blend_eta,
                conic_constraints=(soft_cone,),
            )
            w_prev_soft = res_soft.weights
        except RuntimeError:  # pragma: no cover
            soft_infeasible_count += 1
            raise

        if res_soft.conic_diagnostics is None:
            raise RuntimeError("Expected ConicDiagnostics from soft-slack SOCP solve.")
        complementarity_residuals.append(res_soft.conic_diagnostics.complementarity_residual)
        realized_slack_pct = res_soft.conic_diagnostics.max_cone_violation * _PCT_SCALE

        is_calm_window = bool(np.all(panel.vol_multiplier_daily[win_start:p_end] == 1.0))
        if is_calm_window:
            calm_periods.append(eval_period)
            calm_slacks.append(realized_slack_pct)
            res_soft_same_prev = invert_window(
                x_win,
                y_win,
                panel.constraints,
                loss="l2",
                w_prev=w_prev_no,
                lam_turn=cv_reg.lam_turn,
                gamma_prior=_CRISIS_REGULARIZATION_GAMMA,
                halflife_days=_ROLLING_HALFLIFE_DAYS,
                penalty_metric="cov_blend",
                penalty_blend_eta=cv_reg.penalty_blend_eta,
                conic_constraints=(soft_cone,),
            )
            calm_single_step_diffs.append(float(np.max(np.abs(res_soft_same_prev.weights - res_no.weights))))

        w_prev_no = res_no.weights
        if eval_period < CRISIS_START_EVAL_PERIOD:
            pre_crisis_diffs.append(float(np.max(np.abs(w_prev_soft - w_prev_no))))

        w_hist_no[step_idx] = w_prev_no
        w_hist_hard[step_idx] = w_prev_hard
        w_hist_soft[step_idx] = w_prev_soft

        w_true_m = panel.w_true_periods[p_idx]
        true_vols_bps[step_idx] = float(np.linalg.norm(l_fac @ w_true_m, ord=2)) * _BPS_PER_UNIT
        nosocp_vols_bps[step_idx] = float(np.linalg.norm(l_fac @ w_prev_no, ord=2)) * _BPS_PER_UNIT
        hard_vols_bps[step_idx] = float(np.linalg.norm(l_fac @ w_prev_hard, ord=2)) * _BPS_PER_UNIT
        soft_vols_bps[step_idx] = float(np.linalg.norm(l_fac @ w_prev_soft, ord=2)) * _BPS_PER_UNIT
        soft_slacks_pct[step_idx] = realized_slack_pct

    true_eval = panel.w_true_periods[panel.config.warmup_periods :]
    return SocpCrisisStudyResult(
        seed=seed,
        n_eval_periods=n_eval,
        eval_periods=eval_periods,
        crisis_start_eval_period=CRISIS_START_EVAL_PERIOD,
        crisis_end_eval_period=CRISIS_END_EVAL_PERIOD,
        crisis_vol_multiplier=CRISIS_VOL_MULTIPLIER,
        short_rate_cap=CRISIS_SHORT_RATE_CAP,
        soft_slack_penalty=SOFT_SLACK_PENALTY,
        sigma_cap_bps=sigma_cap * _BPS_PER_UNIT,
        true_daily_vol_bps=_as_readonly_f64(true_vols_bps),
        nosocp_daily_vol_bps=_as_readonly_f64(nosocp_vols_bps),
        hard_socp_daily_vol_bps=_as_readonly_f64(hard_vols_bps),
        soft_socp_daily_vol_bps=_as_readonly_f64(soft_vols_bps),
        soft_slack_pct_series=_as_readonly_f64(soft_slacks_pct),
        hard_infeasible_eval_periods=tuple(hard_infeasible_periods),
        calm_eval_periods=tuple(calm_periods),
        hard_infeasible_count=len(hard_infeasible_periods),
        soft_infeasible_count=soft_infeasible_count,
        calm_max_slack_pct=max(calm_slacks),
        calm_max_weight_diff_vs_nosocp=max(pre_crisis_diffs),
        calm_single_step_max_weight_diff=max(calm_single_step_diffs),
        max_complementarity_residual=max(complementarity_residuals),
        nosocp_mae_pp=evaluate_weight_recovery(w_hist_no, true_eval).mae_pp,
        hard_socp_mae_pp=evaluate_weight_recovery(w_hist_hard, true_eval).mae_pp,
        soft_socp_mae_pp=evaluate_weight_recovery(w_hist_soft, true_eval).mae_pp,
    )


def _compute_agreement_digits(max_abs_diff: float) -> float:
    return float(-np.log10(max(max_abs_diff, _MAX_AGREEMENT_DIGITS_FLOOR)))


def _build_parity_instances(seeds: Sequence[int]) -> tuple[_ParityProblemInstance, ...]:
    instances: list[_ParityProblemInstance] = []
    for seed in seeds:
        ds = generate_synthetic_fund(SyntheticMarketConfig(seed=seed))
        x_win = ds.X_daily[_PARITY_WIN_START:_PARITY_WIN_END]
        y_win = ds.y_daily[_PARITY_WIN_START:_PARITY_WIN_END]
        sw = compute_sample_weights(len(x_win), halflife_days=_ROLLING_HALFLIFE_DAYS)
        p_mat, q_vec = build_qp_matrices(
            x_win,
            y_win,
            sample_w=sw,
            w_prev=ds.w_true_periods[_PARITY_PREV_PERIOD],
            lam_turn=_PARITY_LAM_TURN,
            gamma_prior=_PARITY_GAMMA_PRIOR,
            penalty_metric="isotropic",
        )
        w_unconstrained_cone = solve_qp_clarabel(p_mat, q_vec, ds.constraints)
        l_fac = _estimate_causal_sqrt_cov(x_win)
        cap = _PARITY_SOCP_CAP_RATIO * float(np.linalg.norm(l_fac @ w_unconstrained_cone, ord=2))
        hard_cone = ConicRiskConstraint(L_factor=l_fac, sigma_cap=cap, soft_slack_penalty=None)
        instances.append(
            _ParityProblemInstance(
                constraints=ds.constraints,
                p_mat=p_mat,
                q_vec=q_vec,
                hard_cone=hard_cone,
            )
        )
    return tuple(instances)


def _benchmark_qp_solvers(instances: Sequence[_ParityProblemInstance]) -> tuple[SolverParityRow, ...]:
    qp_solvers: tuple[tuple[str, _QpSolverCallable], ...] = (
        ("Clarabel", solve_qp_clarabel),
        ("OSQP", solve_qp_osqp),
        ("CVXOPT", solve_qp_cvxopt),
        ("SciPy", solve_qp_scipy),
    )
    first = instances[0]
    for _, solver_fn in qp_solvers:
        solver_fn(first.p_mat, first.q_vec, first.constraints)

    cvx_refs = [solve_qp_cvxopt(inst.p_mat, inst.q_vec, inst.constraints) for inst in instances]
    rows: list[SolverParityRow] = []
    for solver_name, solver_fn in qp_solvers:
        timings_ms: list[float] = []
        diffs: list[float] = []
        violations: list[float] = []
        for inst, w_ref in zip(instances, cvx_refs, strict=True):
            t0 = time.perf_counter()
            w_sol = solver_fn(inst.p_mat, inst.q_vec, inst.constraints)
            elapsed_ms = float((time.perf_counter() - t0) * _MS_PER_SECOND)
            timings_ms.append(elapsed_ms)
            diffs.append(0.0 if solver_name == "CVXOPT" else float(np.max(np.abs(w_sol - w_ref))))
            violations.append(inst.constraints.max_violation(w_sol))
        med_ms = float(np.median(timings_ms))
        p95_ms = max(med_ms, float(np.percentile(timings_ms, _P95_QUANTILE)))
        max_diff = max(diffs)
        rows.append(
            SolverParityRow(
                problem_class="QP",
                solver_name=solver_name,
                median_solve_ms=med_ms,
                p95_solve_ms=p95_ms,
                max_abs_weight_diff_vs_cvxopt=max_diff,
                agreement_digits_vs_cvxopt=_compute_agreement_digits(max_diff),
                max_primal_violation=max(violations),
            )
        )
    return tuple(rows)


def _benchmark_socp_solvers(instances: Sequence[_ParityProblemInstance]) -> tuple[SolverParityRow, ...]:
    socp_solvers: tuple[tuple[str, _SocpSolverCallable], ...] = (
        ("Clarabel", solve_socp_clarabel),
        ("CVXOPT", solve_socp_cvxopt),
        ("SciPy", solve_socp_scipy_reference),
    )
    first = instances[0]
    for _, solver_fn in socp_solvers:
        solver_fn(first.p_mat, first.q_vec, first.constraints, (first.hard_cone,))

    cvx_refs = [solve_socp_cvxopt(inst.p_mat, inst.q_vec, inst.constraints, (inst.hard_cone,))[0] for inst in instances]
    rows: list[SolverParityRow] = []
    for solver_name, solver_fn in socp_solvers:
        timings_ms: list[float] = []
        diffs: list[float] = []
        violations: list[float] = []
        for inst, w_ref in zip(instances, cvx_refs, strict=True):
            cones = (inst.hard_cone,)
            t0 = time.perf_counter()
            w_sol, diag = solver_fn(inst.p_mat, inst.q_vec, inst.constraints, cones)
            elapsed_ms = float((time.perf_counter() - t0) * _MS_PER_SECOND)
            timings_ms.append(elapsed_ms)
            diffs.append(0.0 if solver_name == "CVXOPT" else float(np.max(np.abs(w_sol - w_ref))))
            violations.append(max(inst.constraints.max_violation(w_sol), diag.max_cone_violation))
        med_ms = float(np.median(timings_ms))
        p95_ms = max(med_ms, float(np.percentile(timings_ms, _P95_QUANTILE)))
        max_diff = max(diffs)
        rows.append(
            SolverParityRow(
                problem_class="SOCP",
                solver_name=solver_name,
                median_solve_ms=med_ms,
                p95_solve_ms=p95_ms,
                max_abs_weight_diff_vs_cvxopt=max_diff,
                agreement_digits_vs_cvxopt=_compute_agreement_digits(max_diff),
                max_primal_violation=max(violations),
            )
        )
    return tuple(rows)


def _benchmark_single_scaling_cell(n_assets: int, window_days: int, trial_seeds: Sequence[int]) -> LatencyGridCell:
    eye_k = np.eye(n_assets, dtype=np.float64)
    cons_k = LinearConstraints(
        A_eq=np.ones((1, n_assets), dtype=np.float64),
        b_eq=np.array([1.0], dtype=np.float64),
        G_ineq=np.vstack([-eye_k, eye_k]),
        h_ineq=np.concatenate([np.zeros(n_assets), np.full(n_assets, _SCALING_BOX_UPPER)]),
    )
    sw_kw = compute_sample_weights(window_days, halflife_days=_ROLLING_HALFLIFE_DAYS)
    w_prev_k = np.full(n_assets, 1.0 / float(n_assets), dtype=np.float64)

    qp_times: list[float] = []
    huber_times: list[float] = []
    for trial_seed in trial_seeds:
        cell_seed = trial_seed * _SCALING_SEED_STRIDE + n_assets + window_days
        rng = np.random.default_rng(cell_seed)
        loadings = rng.normal(0.0, _SCALING_LOADING_STD, size=(n_assets, _SCALING_N_FACTORS))
        factors = rng.standard_normal((window_days, _SCALING_N_FACTORS))
        x_kw = np.asarray(
            factors @ loadings.T + rng.normal(0.0, _SCALING_SPECIFIC_STD, size=(window_days, n_assets)),
            dtype=np.float64,
        )
        w_true = np.minimum(rng.dirichlet(np.full(n_assets, _SCALING_DIRICHLET_CONC)), _SCALING_TRUE_CAP)
        w_true = np.asarray(w_true / float(np.sum(w_true)), dtype=np.float64)
        y_kw = np.asarray(x_kw @ w_true + rng.normal(0.0, _SCALING_IDIO_STD, size=window_days), dtype=np.float64)

        t_qp = time.perf_counter()
        p_kw, q_kw = build_qp_matrices(
            x_kw,
            y_kw,
            sample_w=sw_kw,
            w_prev=w_prev_k,
            lam_turn=_SCALING_LAM_TURN,
            penalty_metric="cov_blend",
            penalty_blend_eta=_SCALING_COV_BLEND_ETA,
        )
        solve_qp_clarabel(p_kw, q_kw, cons_k)
        qp_times.append(float((time.perf_counter() - t_qp) * _MS_PER_SECOND))

        t_hb = time.perf_counter()
        solve_huber_clarabel(
            x_kw,
            y_kw,
            cons_k,
            w_prev=w_prev_k,
            lam_turn=_SCALING_LAM_TURN,
            sample_w=sw_kw,
            penalty_metric="cov_blend",
            penalty_blend_eta=_SCALING_COV_BLEND_ETA,
        )
        huber_times.append(float((time.perf_counter() - t_hb) * _MS_PER_SECOND))

    qp_med = float(np.median(qp_times))
    qp_p95 = max(qp_med, float(np.percentile(qp_times, _P95_QUANTILE)))
    hb_med = float(np.median(huber_times))
    hb_p95 = max(hb_med, float(np.percentile(huber_times, _P95_QUANTILE)))
    return LatencyGridCell(
        n_assets=n_assets,
        window_days=window_days,
        qp_median_solve_ms=qp_med,
        qp_p95_solve_ms=qp_p95,
        huber_median_solve_ms=hb_med,
        huber_p95_solve_ms=hb_p95,
    )


def run_solver_parity_and_scaling_study(
    *,
    n_trials: int = DEFAULT_SOLVER_TRIALS,
    base_seed: int = DEFAULT_BASE_SEED,
) -> SolverBenchmarkResult:
    """Run Study 6: 4-solver QP parity, 3-solver SOCP parity, and 16-cell Clarabel K x W scaling."""
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}.")
    if base_seed < 0:
        raise ValueError(f"base_seed must be >= 0, got {base_seed}.")
    trial_seeds = tuple(range(base_seed, base_seed + n_trials))

    instances = _build_parity_instances(trial_seeds)
    qp_rows = _benchmark_qp_solvers(instances)
    socp_rows = _benchmark_socp_solvers(instances)

    # Single untimed warm-up call for Clarabel Huber epigraph before K x W latency grid
    _benchmark_single_scaling_cell(SCALING_K_GRID[0], SCALING_W_GRID[0], (base_seed,))
    grid_cells = tuple(
        _benchmark_single_scaling_cell(k_val, w_val, trial_seeds)
        for k_val in SCALING_K_GRID
        for w_val in SCALING_W_GRID
    )
    return SolverBenchmarkResult(
        n_trials=n_trials,
        base_seed=base_seed,
        qp_parity_rows=qp_rows,
        socp_parity_rows=socp_rows,
        k_grid=SCALING_K_GRID,
        w_grid=SCALING_W_GRID,
        scaling_grid=grid_cells,
    )
