"""Studies 1 and 2: Multi-seed ablation ladder, yield-curve collinearity sweep, and zero-overlay clamp."""

from __future__ import annotations

import atexit
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from portfolio_inversion import (
    NORMAL_CONSISTENT_MAD_FACTOR,
    DynamicAdaptationConfig,
    FloatArray,
    GaussianLinearPrior,
    IntArray,
    LinearConstraints,
    PenaltyMetric,
    RollingResult,
    RollingStepContext,
    StepAdapter,
    SyntheticFundDataset,
    SyntheticMarketConfig,
    WindowLossName,
    build_dynamic_step_adapter,
    build_multiday_block_samples,
    build_qp_matrices,
    evaluate_weight_recovery,
    generate_synthetic_fund,
    invert_rolling,
    solve_qp_clarabel,
)
from portfolio_inversion.synthetic import (
    _ALL_ASSET_NAMES,
    _BASE_WEIGHTS_POST_SHIFT,
    _BASE_WEIGHTS_PRE_SHIFT,
    _BPS_SCALE,
    _CYCLE_AMP,
    _CYCLE_FREQ,
    _CYCLE_PHASE,
    _DAILY_DRIFT,
    _EQUITY_COL,
    _FACTOR_LOADINGS,
    _FACTOR_VOLS,
    _GROSS_FLOOR,
    _N_BASIS,
    _N_FACTORS,
    _N_FUNDED,
    _OUTLIER_MAGNITUDE_HIGH,
    _OUTLIER_MAGNITUDE_LOW,
    _OVERLAY_COL,
    _OVERLAY_CYCLE_AMP,
    _OVERLAY_CYCLE_FREQ,
    _OVERLAY_JITTER_STD,
    _OVERLAY_MEAN_POST_SHIFT,
    _OVERLAY_MEAN_PRE_SHIFT,
    _RAW_FUNDED_WEIGHT_MAX,
    _RAW_FUNDED_WEIGHT_MIN,
    _REFERENCE_MAX_OVERLAY_WEIGHT,
    _RET_FLOOR,
    _STALE_COLS,
    _TARGET_CAP_BUFFER_RATIO,
    _TARGET_WEIGHT_JITTER_STD,
)
from portfolio_inversion.synthetic import _SPECIFIC_VOLS as _BASE_SPECIFIC_VOLS
from portfolio_inversion.synthetic import _STD_FLOOR as _BASIS_STD_FLOOR
from portfolio_inversion.synthetic import _sample_shocks as _sample_student_or_gaussian

DURATION_TRUE_YEARS: Final[tuple[float, ...]] = (0.25, 4.5, 11.5, 8.5, 5.5, 0.0, 0.0)
DURATION_PROXY_YEARS: Final[tuple[float, ...]] = (0.30, 4.3, 11.2, 8.7, 5.3, 0.0, 0.0)
DURATION_OBS_NOISE_YEARS: Final[float] = 0.08
DURATION_PRIOR_SIGMA_YEARS: Final[float] = 0.42
DURATION_REPORT_LAG_PERIODS: Final[int] = 2

DEFAULT_ABLATION_SEEDS: Final[int] = 50
DEFAULT_COLLINEARITY_SEEDS: Final[int] = 20
DEFAULT_BASE_SEED: Final[int] = 2026

KAPPA_SWEEP_SPECIFIC_VOL_SCALES: Final[tuple[float, ...]] = (5.5, 2.2, 1.0, 0.48, 0.24)

_PCT_SCALE: Final[float] = 100.0
_SIG_EPS_FLOOR: Final[float] = 1e-6
_STD_FLOOR: Final[float] = 1e-12
_PRIMAL_FEASIBILITY_TOL: Final[float] = 1e-9

_ROLLING_WINDOW_DAYS: Final[int] = 126
_ROLLING_HALFLIFE_DAYS: Final[float] = 35.0
_WARM_START_DAYS: Final[int] = 252
_WARM_START_RIDGE: Final[float] = 0.01
_COLD_START_DAYS: Final[int] = 0
_SINGLE_DAY_BLOCK: Final[int] = 1
_TWO_DAY_BLOCK: Final[int] = 2
_ISOTROPIC_LAM_TURN: Final[float] = 0.25
_NEG_CTRL_LAM_TURN: Final[float] = 1.0
_ZERO_TURNOVER: Final[float] = 0.0
_PURE_COV_ETA: Final[float] = 0.0

_DURATION_BREAK_SIGMA_MULT: Final[float] = 5.0
_COUPON_SLEEVE_WEIGHT_FLOOR: Final[float] = 1e-8
_OBS_DURATION_SEED_OFFSET: Final[int] = 10_000

_QUANTILE_P10: Final[float] = 10.0
_QUANTILE_P50: Final[float] = 50.0
_QUANTILE_P90: Final[float] = 90.0

_CURVE_NODE_COLS: Final[tuple[int, ...]] = (1, 2, 3, 4)
_FIXED_INCOME_COUNT: Final[int] = 5
_FUNDED_COUNT: Final[int] = _N_FUNDED
_OPEN_OVERLAY_CAP: Final[float] = _REFERENCE_MAX_OVERLAY_WEIGHT
_ZERO_OVERLAY_CAP: Final[float] = 0.0
_MAX_BENCHMARK_WORKERS: Final[int] = 6


@dataclass(frozen=True, slots=True)
class AblationRow:
    """Multi-seed Monte Carlo summary metrics for one estimator in the 9-step ablation ladder."""

    method: str
    is_negative_control: bool
    mean_mae_pp: float
    std_mae_pp: float
    p10_mae_pp: float
    p50_mae_pp: float
    p90_mae_pp: float
    mean_rmse_pp: float
    mean_curve_mae_pp: float
    mean_fx_mae_pp: float
    mean_turnover_pp: float
    mean_oos_r2_adj: float
    mean_oos_te_bps: float
    paired_win_rate_vs_rbsa_pct: float


@dataclass(frozen=True, slots=True)
class AblationStudyResult:
    """Complete output of Study 1 (multi-seed ablation ladder across 9 specifications)."""

    n_seeds: int
    base_seed: int
    seeds: tuple[int, ...]
    mean_true_turnover_pp: float
    rows: tuple[AblationRow, ...]


@dataclass(frozen=True, slots=True)
class KappaSweepRow:
    """Estimator accuracy at one parametric fixed-income specific-volatility collinearity scale."""

    specific_vol_scale: float
    condition_number: float
    population_condition_number: float
    rbsa_mae_pp: float
    isotropic_qp_mae_pp: float
    covblend_huber_2d_mae_pp: float
    duration_prior_mae_pp: float
    rbsa_curve_mae_pp: float
    isotropic_qp_curve_mae_pp: float
    covblend_huber_2d_curve_mae_pp: float
    duration_prior_curve_mae_pp: float


@dataclass(frozen=True, slots=True)
class ZeroOverlayClampRow:
    """Spurious unfunded FX overlay hallucination under open box [-15%, +15%] vs zero clamp [0%, 0%]."""

    method: str
    unclamped_fx_mae_pp: float
    clamped_fx_mae_pp: float
    unclamped_funded_mae_pp: float
    clamped_funded_mae_pp: float


@dataclass(frozen=True, slots=True)
class ZeroOverlayClampResult:
    """Aggregated result of the cash-only zero-overlay box-clamp sub-experiment."""

    n_seeds: int
    unclamped_fx_mae_pp: float
    clamped_fx_mae_pp: float
    rows: tuple[ZeroOverlayClampRow, ...]


@dataclass(frozen=True, slots=True)
class CollinearityStudyResult:
    """Complete output of Study 2 (condition-number sweep, 7x7 error-correlation matrices, and FX clamp)."""

    n_seeds: int
    base_seed: int
    kappa_rows: tuple[KappaSweepRow, ...]
    asset_names: tuple[str, ...]
    representative_condition_number: float
    factor_return_corr: FloatArray
    rbsa_weight_error_corr: FloatArray
    prior_model_weight_error_corr: FloatArray
    rbsa_error_signed_rms_pp: FloatArray
    prior_model_error_signed_rms_pp: FloatArray
    rbsa_per_asset_mae_pp: FloatArray
    prior_model_per_asset_mae_pp: FloatArray
    zero_overlay_clamp: ZeroOverlayClampResult
    zero_overlay_rows: tuple[ZeroOverlayClampRow, ...]


@dataclass(frozen=True, slots=True)
class _EstimatorSpec:
    method: str
    is_negative_control: bool
    window_days: int
    halflife_days: float | None
    warm_start_days: int
    loss: WindowLossName
    lam_turn: float
    penalty_metric: PenaltyMetric
    penalty_blend_eta: float | None
    block_days: int
    preserve_unblocked_kish: bool
    use_dynamic_cv: bool
    enable_break_gate: bool
    use_duration_prior: bool


@dataclass(frozen=True, slots=True)
class _SeedMetrics:
    mae_pp: float
    rmse_pp: float
    curve_mae_pp: float
    fx_mae_pp: float
    turnover_pp: float
    oos_r2_adj: float
    oos_te_bps: float


def _as_readonly_f64(arr: FloatArray) -> FloatArray:
    out = np.array(arr, dtype=np.float64, copy=True)
    out.setflags(write=False)
    return out


def _validate_seed_args(n_seeds: int, base_seed: int) -> tuple[int, ...]:
    if n_seeds < 1:
        raise ValueError(f"n_seeds must be >= 1, got {n_seeds}.")
    if base_seed < 0:
        raise ValueError(f"base_seed must be >= 0, got {base_seed}.")
    return tuple(range(base_seed, base_seed + n_seeds))


def calibrate_causal_warm_start_sig_eps(
    x_history: FloatArray,
    y_history: FloatArray,
    constraints: LinearConstraints,
    *,
    first_end: int,
    block_days: int = _TWO_DAY_BLOCK,
) -> float:
    """Calibrate daily decimal residual scale via MAD on the causal warm-start slice ``[:first_end]``."""
    warm_stop = min(first_end, int(x_history.shape[0]))
    x_ws = x_history[:warm_stop]
    y_ws = y_history[:warm_stop]
    x_fit, y_fit = (
        (x_ws, y_ws)
        if block_days == _SINGLE_DAY_BLOCK
        else build_multiday_block_samples(x_ws, y_ws, block_days=block_days)[:2]
    )
    p_ws, q_ws = build_qp_matrices(x_fit, y_fit, gamma_prior=_WARM_START_RIDGE)
    w_ws = solve_qp_clarabel(p_ws, q_ws, constraints)
    residuals = y_fit - x_fit @ w_ws
    mad_decimal = float(np.median(np.abs(residuals - float(np.median(residuals)))))
    overlap_adj = float(np.sqrt(float(block_days)))
    return float(max(NORMAL_CONSISTENT_MAD_FACTOR * mad_decimal / overlap_adj, _SIG_EPS_FLOOR))


def build_coupon_sleeve_mask(n_assets: int) -> FloatArray:
    """Return binary indicator mask selecting the 4 coupon-bearing yield-curve nodes."""
    mask = np.zeros(n_assets, dtype=np.float64)
    for col_idx in _CURVE_NODE_COLS:
        if col_idx < n_assets:
            mask[col_idx] = 1.0
    return mask


def build_coupon_sleeve_duration_prior(
    w_lagged: FloatArray,
    obs_noise_years: float,
    *,
    d_true: FloatArray,
    d_proxy: FloatArray,
    coupon_mask: FloatArray,
    sig_eps: float,
    is_break_regime: bool,
) -> GaussianLinearPrior:
    """Build a linearized Gaussian prior from a lagged noisy coupon-sleeve modified duration report."""
    coupon_weights = w_lagged * coupon_mask
    coupon_share = max(float(np.sum(coupon_weights)), _COUPON_SLEEVE_WEIGHT_FLOOR)
    reported_sleeve_duration = float((coupon_weights @ d_true) / coupon_share + obs_noise_years)
    linearized_vec = (d_proxy - reported_sleeve_duration) * coupon_mask
    eff_sigma = DURATION_PRIOR_SIGMA_YEARS * (_DURATION_BREAK_SIGMA_MULT if is_break_regime else 1.0)
    return GaussianLinearPrior(
        name="duration_years",
        a_vec=linearized_vec,
        target=0.0,
        sigma=eff_sigma,
        sig_eps=sig_eps,
    )


def build_lagged_duration_prior_adapter(
    dataset: SyntheticFundDataset,
    *,
    obs_seed_offset: int = _OBS_DURATION_SEED_OFFSET,
    block_days: int = _TWO_DAY_BLOCK,
) -> StepAdapter:
    """Build a strictly causal dynamic ``StepAdapter`` injecting a 2-period-lagged coupon-sleeve duration prior."""
    n_assets = dataset.constraints.n_assets
    d_true = np.asarray(DURATION_TRUE_YEARS[:n_assets], dtype=np.float64)
    d_proxy = np.asarray(DURATION_PROXY_YEARS[:n_assets], dtype=np.float64)
    coupon_mask = build_coupon_sleeve_mask(n_assets)
    rng_obs = np.random.default_rng(dataset.config.seed + obs_seed_offset)
    obs_noise = rng_obs.normal(0.0, DURATION_OBS_NOISE_YEARS, size=len(dataset.period_ends))
    dynamic_cfg = DynamicAdaptationConfig(
        window_days=_ROLLING_WINDOW_DAYS,
        halflife_days=_ROLLING_HALFLIFE_DAYS,
        block_days=block_days,
    )

    def _prior_builder(
        ctx: RollingStepContext,
        sig_eps_t: float,
        is_break_regime: bool,
    ) -> tuple[GaussianLinearPrior, ...]:
        lag_period = max(0, ctx.step_index - DURATION_REPORT_LAG_PERIODS)
        prior = build_coupon_sleeve_duration_prior(
            dataset.w_true_periods[lag_period],
            float(obs_noise[lag_period]),
            d_true=d_true,
            d_proxy=d_proxy,
            coupon_mask=coupon_mask,
            sig_eps=sig_eps_t,
            is_break_regime=is_break_regime,
        )
        return (prior,)

    return build_dynamic_step_adapter(
        dataset.constraints,
        period_starts=dataset.period_starts,
        period_ends=dataset.period_ends,
        config=dynamic_cfg,
        prior_builder=_prior_builder,
    )


def invert_with_lagged_duration_prior(
    dataset: SyntheticFundDataset,
    *,
    obs_seed_offset: int = _OBS_DURATION_SEED_OFFSET,
) -> RollingResult:
    """Run ``Dynamic CovBlend + Huber + 2d Blocks + Noisy Lagged Duration Prior`` on ``dataset``."""
    adapter = build_lagged_duration_prior_adapter(
        dataset,
        obs_seed_offset=obs_seed_offset,
        block_days=_TWO_DAY_BLOCK,
    )
    return invert_rolling(
        dataset.X_daily,
        dataset.y_daily,
        dataset.constraints,
        period_starts=dataset.period_starts,
        period_ends=dataset.period_ends,
        eval_start_period=dataset.eval_start_period,
        window_days=_ROLLING_WINDOW_DAYS,
        halflife_days=_ROLLING_HALFLIFE_DAYS,
        warm_start_days=_WARM_START_DAYS,
        loss="huber",
        lam_turn=_ZERO_TURNOVER,
        penalty_metric="cov_blend",
        block_days=_TWO_DAY_BLOCK,
        preserve_unblocked_kish=True,
        step_adapter=adapter,
    )


def _build_ablation_specs(days_per_period: int) -> tuple[_EstimatorSpec, ...]:
    return (
        _EstimatorSpec(
            method="Classical Monthly RBSA (Sharpe 1992)",
            is_negative_control=False,
            window_days=days_per_period,
            halflife_days=None,
            warm_start_days=_COLD_START_DAYS,
            loss="l2",
            lam_turn=_ZERO_TURNOVER,
            penalty_metric="isotropic",
            penalty_blend_eta=None,
            block_days=_SINGLE_DAY_BLOCK,
            preserve_unblocked_kish=False,
            use_dynamic_cv=False,
            enable_break_gate=False,
            use_duration_prior=False,
        ),
        _EstimatorSpec(
            method="[Neg. Control] Cold-Start Turnover QP",
            is_negative_control=True,
            window_days=_ROLLING_WINDOW_DAYS,
            halflife_days=_ROLLING_HALFLIFE_DAYS,
            warm_start_days=_COLD_START_DAYS,
            loss="l2",
            lam_turn=_NEG_CTRL_LAM_TURN,
            penalty_metric="cov_blend",
            penalty_blend_eta=None,
            block_days=_SINGLE_DAY_BLOCK,
            preserve_unblocked_kish=False,
            use_dynamic_cv=False,
            enable_break_gate=False,
            use_duration_prior=False,
        ),
        _EstimatorSpec(
            method="[Neg. Control] Pure Return-Space Penalty (CovPure, eta=0)",
            is_negative_control=True,
            window_days=_ROLLING_WINDOW_DAYS,
            halflife_days=_ROLLING_HALFLIFE_DAYS,
            warm_start_days=_WARM_START_DAYS,
            loss="l2",
            lam_turn=_NEG_CTRL_LAM_TURN,
            penalty_metric="cov_blend",
            penalty_blend_eta=_PURE_COV_ETA,
            block_days=_SINGLE_DAY_BLOCK,
            preserve_unblocked_kish=False,
            use_dynamic_cv=False,
            enable_break_gate=False,
            use_duration_prior=False,
        ),
        _EstimatorSpec(
            method="Causal Warm-Start + EWMA L2 (No Turnover)",
            is_negative_control=False,
            window_days=_ROLLING_WINDOW_DAYS,
            halflife_days=_ROLLING_HALFLIFE_DAYS,
            warm_start_days=_WARM_START_DAYS,
            loss="l2",
            lam_turn=_ZERO_TURNOVER,
            penalty_metric="isotropic",
            penalty_blend_eta=None,
            block_days=_SINGLE_DAY_BLOCK,
            preserve_unblocked_kish=False,
            use_dynamic_cv=False,
            enable_break_gate=False,
            use_duration_prior=False,
        ),
        _EstimatorSpec(
            method="Rolling EWMA + Isotropic Turnover QP",
            is_negative_control=False,
            window_days=_ROLLING_WINDOW_DAYS,
            halflife_days=_ROLLING_HALFLIFE_DAYS,
            warm_start_days=_WARM_START_DAYS,
            loss="l2",
            lam_turn=_ISOTROPIC_LAM_TURN,
            penalty_metric="isotropic",
            penalty_blend_eta=None,
            block_days=_SINGLE_DAY_BLOCK,
            preserve_unblocked_kish=False,
            use_dynamic_cv=False,
            enable_break_gate=False,
            use_duration_prior=False,
        ),
        _EstimatorSpec(
            method="Rolling EWMA + CovBlend Turnover QP",
            is_negative_control=False,
            window_days=_ROLLING_WINDOW_DAYS,
            halflife_days=_ROLLING_HALFLIFE_DAYS,
            warm_start_days=_WARM_START_DAYS,
            loss="l2",
            lam_turn=_ZERO_TURNOVER,
            penalty_metric="cov_blend",
            penalty_blend_eta=None,
            block_days=_SINGLE_DAY_BLOCK,
            preserve_unblocked_kish=False,
            use_dynamic_cv=True,
            enable_break_gate=False,
            use_duration_prior=False,
        ),
        _EstimatorSpec(
            method="Dynamic CovBlend + Auto-MAD Huber (1d)",
            is_negative_control=False,
            window_days=_ROLLING_WINDOW_DAYS,
            halflife_days=_ROLLING_HALFLIFE_DAYS,
            warm_start_days=_WARM_START_DAYS,
            loss="huber",
            lam_turn=_ZERO_TURNOVER,
            penalty_metric="cov_blend",
            penalty_blend_eta=None,
            block_days=_SINGLE_DAY_BLOCK,
            preserve_unblocked_kish=False,
            use_dynamic_cv=True,
            enable_break_gate=True,
            use_duration_prior=False,
        ),
        _EstimatorSpec(
            method="Dynamic CovBlend + Huber + 2d Blocks",
            is_negative_control=False,
            window_days=_ROLLING_WINDOW_DAYS,
            halflife_days=_ROLLING_HALFLIFE_DAYS,
            warm_start_days=_WARM_START_DAYS,
            loss="huber",
            lam_turn=_ZERO_TURNOVER,
            penalty_metric="cov_blend",
            penalty_blend_eta=None,
            block_days=_TWO_DAY_BLOCK,
            preserve_unblocked_kish=True,
            use_dynamic_cv=True,
            enable_break_gate=True,
            use_duration_prior=False,
        ),
        _EstimatorSpec(
            method="Dynamic CovBlend + Huber + 2d Blocks + Noisy Lagged Duration Prior",
            is_negative_control=False,
            window_days=_ROLLING_WINDOW_DAYS,
            halflife_days=_ROLLING_HALFLIFE_DAYS,
            warm_start_days=_WARM_START_DAYS,
            loss="huber",
            lam_turn=_ZERO_TURNOVER,
            penalty_metric="cov_blend",
            penalty_blend_eta=None,
            block_days=_TWO_DAY_BLOCK,
            preserve_unblocked_kish=True,
            use_dynamic_cv=True,
            enable_break_gate=True,
            use_duration_prior=True,
        ),
    )


def _run_estimator_spec(dataset: SyntheticFundDataset, spec: _EstimatorSpec) -> RollingResult:
    adapter: StepAdapter | None = None
    if spec.use_duration_prior:
        adapter = build_lagged_duration_prior_adapter(dataset, block_days=spec.block_days)
    elif spec.use_dynamic_cv:
        dynamic_cfg = DynamicAdaptationConfig(
            window_days=spec.window_days,
            halflife_days=spec.halflife_days,
            block_days=spec.block_days,
            enable_break_gate=spec.enable_break_gate,
        )
        adapter = build_dynamic_step_adapter(
            dataset.constraints,
            period_starts=dataset.period_starts,
            period_ends=dataset.period_ends,
            config=dynamic_cfg,
        )
    return invert_rolling(
        dataset.X_daily,
        dataset.y_daily,
        dataset.constraints,
        period_starts=dataset.period_starts,
        period_ends=dataset.period_ends,
        eval_start_period=dataset.eval_start_period,
        window_days=spec.window_days,
        halflife_days=spec.halflife_days,
        warm_start_days=spec.warm_start_days,
        loss=spec.loss,
        lam_turn=spec.lam_turn,
        penalty_metric=spec.penalty_metric,
        penalty_blend_eta=spec.penalty_blend_eta,
        block_days=spec.block_days,
        preserve_unblocked_kish=spec.preserve_unblocked_kish,
        step_adapter=adapter,
    )


def _extract_seed_metrics(res: RollingResult, true_eval: FloatArray) -> _SeedMetrics:
    if res.oos_diagnostics is None:
        raise RuntimeError("Expected out-of-sample diagnostics across >= 2 evaluation periods.")
    rec = evaluate_weight_recovery(res.weights, true_eval)
    err_pp = np.abs(res.weights - true_eval) * _PCT_SCALE
    curve_mae_pp = float(np.mean(err_pp[:, _CURVE_NODE_COLS]))
    fx_mae_pp = float(np.mean(err_pp[:, _OVERLAY_COL])) if err_pp.shape[1] > _FUNDED_COUNT else 0.0
    return _SeedMetrics(
        mae_pp=rec.mae_pp,
        rmse_pp=rec.rmse_pp,
        curve_mae_pp=curve_mae_pp,
        fx_mae_pp=fx_mae_pp,
        turnover_pp=res.mean_l1_turnover_pp,
        oos_r2_adj=res.oos_diagnostics.r2_adj,
        oos_te_bps=res.oos_diagnostics.tracking_error_bps,
    )


def _aggregate_ablation_row(
    spec: _EstimatorSpec,
    samples: Sequence[_SeedMetrics],
    rbsa_maes: FloatArray,
) -> AblationRow:
    maes = np.asarray([m.mae_pp for m in samples], dtype=np.float64)
    std_mae = float(np.std(maes, ddof=1)) if len(maes) > 1 else 0.0
    win_rate = float(np.mean(maes < rbsa_maes) * _PCT_SCALE)
    return AblationRow(
        method=spec.method,
        is_negative_control=spec.is_negative_control,
        mean_mae_pp=float(np.mean(maes)),
        std_mae_pp=std_mae,
        p10_mae_pp=float(np.percentile(maes, _QUANTILE_P10)),
        p50_mae_pp=float(np.percentile(maes, _QUANTILE_P50)),
        p90_mae_pp=float(np.percentile(maes, _QUANTILE_P90)),
        mean_rmse_pp=float(np.mean([m.rmse_pp for m in samples])),
        mean_curve_mae_pp=float(np.mean([m.curve_mae_pp for m in samples])),
        mean_fx_mae_pp=float(np.mean([m.fx_mae_pp for m in samples])),
        mean_turnover_pp=float(np.mean([m.turnover_pp for m in samples])),
        mean_oos_r2_adj=float(np.mean([m.oos_r2_adj for m in samples])),
        mean_oos_te_bps=float(np.mean([m.oos_te_bps for m in samples])),
        paired_win_rate_vs_rbsa_pct=win_rate,
    )


_WORKER_POOL: list[ProcessPoolExecutor] = []


def _shutdown_worker_pool() -> None:
    while _WORKER_POOL:
        _WORKER_POOL.pop().shutdown(wait=True)


atexit.register(_shutdown_worker_pool)


def _get_worker_pool() -> ProcessPoolExecutor:
    if not _WORKER_POOL:
        _WORKER_POOL.append(ProcessPoolExecutor(max_workers=_MAX_BENCHMARK_WORKERS))
    return _WORKER_POOL[0]


def _evaluate_ablation_seed_worker(seed: int) -> tuple[float, tuple[_SeedMetrics, ...]]:
    ds = generate_synthetic_fund(SyntheticMarketConfig(seed=seed))
    specs = _build_ablation_specs(ds.config.days_per_period)
    true_eval = ds.w_true_periods[ds.eval_start_period :]
    true_turn = evaluate_weight_recovery(true_eval, true_eval).true_turnover_pp
    seed_metrics = tuple(_extract_seed_metrics(_run_estimator_spec(ds, spec), true_eval) for spec in specs)
    return true_turn, seed_metrics


def run_ablation_study(
    *,
    n_seeds: int = DEFAULT_ABLATION_SEEDS,
    base_seed: int = DEFAULT_BASE_SEED,
) -> AblationStudyResult:
    """Run Study 1: 9-specification ablation ladder with negative controls across ``n_seeds`` funds."""
    seeds = _validate_seed_args(n_seeds, base_seed)
    first_ds = generate_synthetic_fund(SyntheticMarketConfig(seed=seeds[0]))
    specs = _build_ablation_specs(first_ds.config.days_per_period)

    seed_outputs = (
        [_evaluate_ablation_seed_worker(seeds[0])]
        if len(seeds) == 1
        else list(_get_worker_pool().map(_evaluate_ablation_seed_worker, seeds))
    )

    true_turnovers = [out[0] for out in seed_outputs]
    per_spec_metrics: list[list[_SeedMetrics]] = [
        [out[1][spec_idx] for out in seed_outputs] for spec_idx in range(len(specs))
    ]

    rbsa_maes = np.asarray([m.mae_pp for m in per_spec_metrics[0]], dtype=np.float64)
    rows = tuple(
        _aggregate_ablation_row(spec, samples, rbsa_maes) for spec, samples in zip(specs, per_spec_metrics, strict=True)
    )
    return AblationStudyResult(
        n_seeds=n_seeds,
        base_seed=base_seed,
        seeds=seeds,
        mean_true_turnover_pp=float(np.mean(true_turnovers)),
        rows=rows,
    )


def _build_box_simplex_constraints(
    funded_mask: NDArray[np.bool_],
    *,
    equity_cap: float,
    overlay_cap: float,
) -> LinearConstraints:
    n_assets = int(funded_mask.shape[0])
    eye_k = np.eye(n_assets, dtype=np.float64)
    lower_neg = np.array(
        [0.0] * _FUNDED_COUNT + ([overlay_cap] if n_assets > _FUNDED_COUNT else []),
        dtype=np.float64,
    )
    upper_funded = [1.0] * _EQUITY_COL + [equity_cap]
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


def _simulate_period_targets(
    cfg: SyntheticMarketConfig,
    n_assets: int,
    rng: np.random.Generator,
) -> FloatArray:
    equity_limit = _TARGET_CAP_BUFFER_RATIO * cfg.max_equity_weight
    overlay_scale = cfg.max_overlay_weight / _OPEN_OVERLAY_CAP
    overlay_limit = _TARGET_CAP_BUFFER_RATIO * cfg.max_overlay_weight
    w_target = np.zeros((cfg.n_periods, n_assets), dtype=np.float64)

    for period_idx in range(cfg.n_periods):
        base_w = _BASE_WEIGHTS_PRE_SHIFT if period_idx < cfg.regime_shift_period else _BASE_WEIGHTS_POST_SHIFT
        jitter = rng.normal(0.0, _TARGET_WEIGHT_JITTER_STD, size=_FUNDED_COUNT)
        cycle_offset = _CYCLE_AMP * np.sin(_CYCLE_FREQ * period_idx + _CYCLE_PHASE) + jitter
        raw_funded = np.clip(base_w + cycle_offset, _RAW_FUNDED_WEIGHT_MIN, _RAW_FUNDED_WEIGHT_MAX)
        raw_funded = raw_funded / float(np.sum(raw_funded))
        if raw_funded[_EQUITY_COL] > equity_limit:
            raw_funded[:_EQUITY_COL] *= (1.0 - equity_limit) / float(np.sum(raw_funded[:_EQUITY_COL]))
            raw_funded[_EQUITY_COL] = equity_limit
        w_target[period_idx, :_FUNDED_COUNT] = raw_funded
        if n_assets > _FUNDED_COUNT:
            reg_mean = _OVERLAY_MEAN_PRE_SHIFT if period_idx < cfg.regime_shift_period else _OVERLAY_MEAN_POST_SHIFT
            ov_mean = (reg_mean + _OVERLAY_CYCLE_AMP * np.cos(_OVERLAY_CYCLE_FREQ * period_idx)) * overlay_scale
            ov_draw = ov_mean + float(rng.normal(0.0, _OVERLAY_JITTER_STD * overlay_scale))
            w_target[period_idx, _OVERLAY_COL] = float(np.clip(ov_draw, -overlay_limit, overlay_limit))
    return w_target


def _propagate_buy_and_hold_drift(
    w_target: FloatArray,
    x_daily: FloatArray,
    funded_mask: NDArray[np.bool_],
    *,
    period_starts: IntArray,
    period_ends: IntArray,
) -> tuple[FloatArray, FloatArray]:
    n_periods, n_assets = w_target.shape
    w_daily = np.zeros((x_daily.shape[0], n_assets), dtype=np.float64)
    w_close = np.zeros((n_periods, n_assets), dtype=np.float64)
    for period_idx in range(n_periods):
        w_cur = w_target[period_idx].copy()
        for day_idx in range(int(period_starts[period_idx]), int(period_ends[period_idx])):
            w_daily[day_idx] = w_cur
            gross = np.maximum(1.0 + x_daily[day_idx, funded_mask], _GROSS_FLOOR)
            w_cur = w_cur.copy()
            funded_next = w_cur[funded_mask] * gross
            w_cur[funded_mask] = funded_next / float(np.sum(funded_next))
        w_close[period_idx] = w_cur
    return w_close, w_daily


def generate_collinearity_scaled_fund(
    *,
    seed: int = DEFAULT_BASE_SEED,
    specific_vol_scale: float = 1.0,
) -> SyntheticFundDataset:
    """Generate a non-circular synthetic fund panel with parametric fixed-income specific volatility scaling."""
    if specific_vol_scale <= 0.0 or not np.isfinite(specific_vol_scale):
        raise ValueError(f"specific_vol_scale must be finite and > 0, got {specific_vol_scale}.")
    cfg = SyntheticMarketConfig(seed=seed)
    n_assets = len(_ALL_ASSET_NAMES) if cfg.include_unfunded_overlay else _FUNDED_COUNT
    funded_mask = np.array([idx < _FUNDED_COUNT for idx in range(n_assets)], dtype=np.bool_)
    funded_mask.setflags(write=False)

    loadings_k = _FACTOR_LOADINGS[:n_assets]
    spec_vols_k = _BASE_SPECIFIC_VOLS[:n_assets].copy()
    spec_vols_k[:_FIXED_INCOME_COUNT] *= specific_vol_scale
    drift_k = _DAILY_DRIFT[:n_assets]
    true_cov = np.asarray(
        (loadings_k * (_FACTOR_VOLS**2)) @ loadings_k.T + np.diag(spec_vols_k**2),
        dtype=np.float64,
    )

    rng = np.random.default_rng(cfg.seed)
    total_obs = cfg.n_periods * cfg.days_per_period
    z_factors = _sample_student_or_gaussian(rng, (total_obs, _N_FACTORS), cfg.student_df)
    z_specific = _sample_student_or_gaussian(rng, (total_obs, n_assets), cfg.student_df)
    x_daily = np.maximum(
        drift_k[None, :] + (z_factors * _FACTOR_VOLS[None, :]) @ loadings_k.T + z_specific * spec_vols_k[None, :],
        _RET_FLOOR,
    )

    w_target = _simulate_period_targets(cfg, n_assets, rng)
    period_starts = np.arange(cfg.n_periods, dtype=np.int64) * cfg.days_per_period
    period_ends = np.arange(1, cfg.n_periods + 1, dtype=np.int64) * cfg.days_per_period
    period_starts.setflags(write=False)
    period_ends.setflags(write=False)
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

    idio_noise = _sample_student_or_gaussian(rng, (total_obs,), cfg.student_df) * (
        cfg.idiosyncratic_noise_bps * _BPS_SCALE
    )
    jump_hits = rng.random(size=total_obs) < cfg.outlier_prob
    jump_signs = rng.choice(np.array([-1.0, 1.0]), size=total_obs)
    jump_magnitudes = rng.uniform(_OUTLIER_MAGNITUDE_LOW, _OUTLIER_MAGNITUDE_HIGH, size=total_obs)
    jumps = jump_hits * jump_signs * jump_magnitudes * (cfg.outlier_scale_bps * _BPS_SCALE)
    y_daily = np.asarray(
        np.sum(w_daily * x_effective, axis=1) + np.concatenate(basis_parts) + idio_noise + jumps,
        dtype=np.float64,
    )

    constraints = _build_box_simplex_constraints(
        funded_mask,
        equity_cap=cfg.max_equity_weight,
        overlay_cap=cfg.max_overlay_weight,
    )
    return SyntheticFundDataset(
        config=cfg,
        asset_names=_ALL_ASSET_NAMES[:n_assets],
        funded_mask=funded_mask,
        X_daily=_as_readonly_f64(x_daily),
        y_daily=_as_readonly_f64(y_daily),
        w_target_periods=_as_readonly_f64(w_target),
        w_true_periods=_as_readonly_f64(w_close),
        w_true_daily=_as_readonly_f64(w_daily),
        period_starts=period_starts,
        period_ends=period_ends,
        eval_start_period=cfg.warmup_periods,
        regime_shift_period=cfg.regime_shift_period,
        true_covariance=_as_readonly_f64(true_cov),
        condition_number=float(np.linalg.cond(true_cov)),
        constraints=constraints,
    )


def _safe_correlation_matrix(samples_2d: FloatArray) -> FloatArray:
    centered = samples_2d - np.mean(samples_2d, axis=0, keepdims=True)
    stds = np.std(centered, axis=0)
    denom = np.outer(np.maximum(stds, _STD_FLOOR), np.maximum(stds, _STD_FLOOR))
    cov_num = (centered.T @ centered) / max(float(samples_2d.shape[0]), 1.0)
    corr = np.clip(cov_num / denom, -1.0, 1.0)
    zero_mask = stds <= _STD_FLOOR
    corr[zero_mask, :] = 0.0
    corr[:, zero_mask] = 0.0
    corr_sym = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr_sym, 1.0)
    return _as_readonly_f64(corr_sym)


def _signed_rms_coupling_matrix_pp(errors_decimal: FloatArray) -> FloatArray:
    err_pp = np.asarray(errors_decimal, dtype=np.float64) * _PCT_SCALE
    second_moment = (err_pp.T @ err_pp) / max(float(err_pp.shape[0]), 1.0)
    second_moment_sym = 0.5 * (second_moment + second_moment.T)
    signed_rms = np.sign(second_moment_sym) * np.sqrt(np.abs(second_moment_sym))
    return _as_readonly_f64(signed_rms)


@dataclass(frozen=True, slots=True)
class _RepresentativeErrors:
    err_rbsa: FloatArray
    err_prior: FloatArray


def _evaluate_kappa_scale(
    *,
    specific_vol_scale: float,
    seeds: tuple[int, ...],
    compared_specs: tuple[_EstimatorSpec, ...],
    capture_base_seed: int | None = None,
) -> tuple[KappaSweepRow, _RepresentativeErrors | None]:
    emp_kappas: list[float] = []
    pop_kappas: list[float] = []
    per_method_mae: list[list[float]] = [[] for _ in compared_specs]
    per_method_curve: list[list[float]] = [[] for _ in compared_specs]
    rep_errors: _RepresentativeErrors | None = None

    for seed in seeds:
        ds = generate_collinearity_scaled_fund(seed=seed, specific_vol_scale=specific_vol_scale)
        true_eval = ds.w_true_periods[ds.eval_start_period :]
        funded_cov = np.cov(ds.X_daily[:, :_FUNDED_COUNT], rowvar=False)
        emp_kappas.append(float(np.linalg.cond(funded_cov)))
        pop_kappas.append(float(np.linalg.cond(ds.true_covariance[:_FUNDED_COUNT, :_FUNDED_COUNT])))
        results = [_run_estimator_spec(ds, spec) for spec in compared_specs]
        for idx, res in enumerate(results):
            metrics = _extract_seed_metrics(res, true_eval)
            per_method_mae[idx].append(metrics.mae_pp)
            per_method_curve[idx].append(metrics.curve_mae_pp)
        if capture_base_seed is not None and seed == capture_base_seed:
            rep_errors = _RepresentativeErrors(
                err_rbsa=results[0].weights - true_eval,
                err_prior=results[-1].weights - true_eval,
            )

    m_rbsa, m_iso, m_huber2d, m_prior = per_method_mae
    c_rbsa, c_iso, c_huber2d, c_prior = per_method_curve
    row = KappaSweepRow(
        specific_vol_scale=specific_vol_scale,
        condition_number=float(np.mean(emp_kappas)),
        population_condition_number=float(np.mean(pop_kappas)),
        rbsa_mae_pp=float(np.mean(m_rbsa)),
        isotropic_qp_mae_pp=float(np.mean(m_iso)),
        covblend_huber_2d_mae_pp=float(np.mean(m_huber2d)),
        duration_prior_mae_pp=float(np.mean(m_prior)),
        rbsa_curve_mae_pp=float(np.mean(c_rbsa)),
        isotropic_qp_curve_mae_pp=float(np.mean(c_iso)),
        covblend_huber_2d_curve_mae_pp=float(np.mean(c_huber2d)),
        duration_prior_curve_mae_pp=float(np.mean(c_prior)),
    )
    return row, rep_errors


def _project_overlay_to_box(res: RollingResult, overlay_cap: float) -> FloatArray:
    if res.max_primal_violation > _PRIMAL_FEASIBILITY_TOL:
        raise RuntimeError(f"Solver exceeded primal feasibility tolerance: {res.max_primal_violation:.3e}")
    projected = np.array(res.weights, dtype=np.float64, copy=True)
    projected[:, _OVERLAY_COL] = np.clip(projected[:, _OVERLAY_COL], -overlay_cap, overlay_cap)
    return projected


def _run_zero_overlay_substudy(
    seeds: tuple[int, ...],
    clamp_specs: tuple[_EstimatorSpec, ...],
) -> ZeroOverlayClampResult:
    open_cons = generate_synthetic_fund(
        SyntheticMarketConfig(seed=seeds[0], max_overlay_weight=_OPEN_OVERLAY_CAP)
    ).constraints
    rows: list[ZeroOverlayClampRow] = []

    for spec in clamp_specs:
        unc_fx: list[float] = []
        clp_fx: list[float] = []
        unc_funded: list[float] = []
        clp_funded: list[float] = []

        for seed in seeds:
            ds_zero = generate_synthetic_fund(SyntheticMarketConfig(seed=seed, max_overlay_weight=_ZERO_OVERLAY_CAP))
            true_eval = ds_zero.w_true_periods[ds_zero.eval_start_period :]
            ds_open_view = SyntheticFundDataset(
                config=ds_zero.config,
                asset_names=ds_zero.asset_names,
                funded_mask=ds_zero.funded_mask,
                X_daily=ds_zero.X_daily,
                y_daily=ds_zero.y_daily,
                w_target_periods=ds_zero.w_target_periods,
                w_true_periods=ds_zero.w_true_periods,
                w_true_daily=ds_zero.w_true_daily,
                period_starts=ds_zero.period_starts,
                period_ends=ds_zero.period_ends,
                eval_start_period=ds_zero.eval_start_period,
                regime_shift_period=ds_zero.regime_shift_period,
                true_covariance=ds_zero.true_covariance,
                condition_number=ds_zero.condition_number,
                constraints=open_cons,
            )
            w_unc = _project_overlay_to_box(_run_estimator_spec(ds_open_view, spec), _OPEN_OVERLAY_CAP)
            w_clp = _project_overlay_to_box(_run_estimator_spec(ds_zero, spec), _ZERO_OVERLAY_CAP)

            unc_fx.append(float(np.mean(np.abs(w_unc[:, _OVERLAY_COL] - true_eval[:, _OVERLAY_COL])) * _PCT_SCALE))
            clp_fx.append(float(np.mean(np.abs(w_clp[:, _OVERLAY_COL] - true_eval[:, _OVERLAY_COL])) * _PCT_SCALE))
            unc_funded.append(
                float(np.mean(np.abs(w_unc[:, :_FUNDED_COUNT] - true_eval[:, :_FUNDED_COUNT])) * _PCT_SCALE)
            )
            clp_funded.append(
                float(np.mean(np.abs(w_clp[:, :_FUNDED_COUNT] - true_eval[:, :_FUNDED_COUNT])) * _PCT_SCALE)
            )

        rows.append(
            ZeroOverlayClampRow(
                method=spec.method,
                unclamped_fx_mae_pp=float(np.mean(unc_fx)),
                clamped_fx_mae_pp=float(np.mean(clp_fx)),
                unclamped_funded_mae_pp=float(np.mean(unc_funded)),
                clamped_funded_mae_pp=float(np.mean(clp_funded)),
            )
        )

    primary_row = rows[-1]
    row_tuple = tuple(rows)
    return ZeroOverlayClampResult(
        n_seeds=len(seeds),
        unclamped_fx_mae_pp=primary_row.unclamped_fx_mae_pp,
        clamped_fx_mae_pp=primary_row.clamped_fx_mae_pp,
        rows=row_tuple,
    )


def run_collinearity_and_overlay_study(
    *,
    n_seeds: int = DEFAULT_COLLINEARITY_SEEDS,
    base_seed: int = DEFAULT_BASE_SEED,
) -> CollinearityStudyResult:
    """Run Study 2: parametric condition-number sweep, 7x7 error-correlation diagnostics, and FX clamp."""
    seeds = _validate_seed_args(n_seeds, base_seed)
    ds_rep = generate_synthetic_fund(SyntheticMarketConfig(seed=base_seed))
    all_specs = _build_ablation_specs(ds_rep.config.days_per_period)
    by_method = {spec.method: spec for spec in all_specs}

    rbsa_spec = by_method["Classical Monthly RBSA (Sharpe 1992)"]
    iso_spec = by_method["Rolling EWMA + Isotropic Turnover QP"]
    huber_2d_spec = by_method["Dynamic CovBlend + Huber + 2d Blocks"]
    prior_spec = by_method["Dynamic CovBlend + Huber + 2d Blocks + Noisy Lagged Duration Prior"]
    compared_specs = (rbsa_spec, iso_spec, huber_2d_spec, prior_spec)

    pool = _get_worker_pool()
    kappa_futures = [
        pool.submit(
            _evaluate_kappa_scale,
            specific_vol_scale=sc,
            seeds=seeds,
            compared_specs=compared_specs,
            capture_base_seed=base_seed if sc == 1.0 else None,
        )
        for sc in KAPPA_SWEEP_SPECIFIC_VOL_SCALES
    ]
    zero_future = pool.submit(_run_zero_overlay_substudy, seeds, (rbsa_spec, huber_2d_spec))
    kappa_pairs = [fut.result() for fut in kappa_futures]
    zero_clamp = zero_future.result()

    kappa_rows = tuple(pair[0] for pair in kappa_pairs)
    rep_captured = next((pair[1] for pair in kappa_pairs if pair[1] is not None), None)
    if rep_captured is None:
        true_rep = ds_rep.w_true_periods[ds_rep.eval_start_period :]
        err_rbsa = _run_estimator_spec(ds_rep, rbsa_spec).weights - true_rep
        err_prior = _run_estimator_spec(ds_rep, prior_spec).weights - true_rep
    else:
        err_rbsa = rep_captured.err_rbsa
        err_prior = rep_captured.err_prior

    return CollinearityStudyResult(
        n_seeds=n_seeds,
        base_seed=base_seed,
        kappa_rows=kappa_rows,
        asset_names=ds_rep.asset_names,
        representative_condition_number=ds_rep.condition_number,
        factor_return_corr=_safe_correlation_matrix(ds_rep.X_daily),
        rbsa_weight_error_corr=_safe_correlation_matrix(err_rbsa),
        prior_model_weight_error_corr=_safe_correlation_matrix(err_prior),
        rbsa_error_signed_rms_pp=_signed_rms_coupling_matrix_pp(err_rbsa),
        prior_model_error_signed_rms_pp=_signed_rms_coupling_matrix_pp(err_prior),
        rbsa_per_asset_mae_pp=_as_readonly_f64(np.mean(np.abs(err_rbsa), axis=0) * _PCT_SCALE),
        prior_model_per_asset_mae_pp=_as_readonly_f64(np.mean(np.abs(err_prior), axis=0) * _PCT_SCALE),
        zero_overlay_clamp=zero_clamp,
        zero_overlay_rows=zero_clamp.rows,
    )
