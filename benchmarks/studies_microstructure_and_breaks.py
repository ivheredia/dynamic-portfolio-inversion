"""Studies 3 and 4: T+1 stale-pricing microstructure, Kish stacking dilution, and LM-HAC break detection."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from scipy.stats import chi2

from benchmarks.studies_ablation_and_collinearity import (
    DEFAULT_BASE_SEED,
    DURATION_OBS_NOISE_YEARS,
    DURATION_PROXY_YEARS,
    DURATION_REPORT_LAG_PERIODS,
    DURATION_TRUE_YEARS,
    _get_worker_pool,
    build_coupon_sleeve_duration_prior,
    build_coupon_sleeve_mask,
    calibrate_causal_warm_start_sig_eps,
)
from portfolio_inversion import (
    FloatArray,
    GaussianLinearPrior,
    RegularizationTuningResult,
    RollingResult,
    RollingStepContext,
    RollingStepSpec,
    StepAdapter,
    SyntheticFundDataset,
    SyntheticMarketConfig,
    build_multiday_block_samples,
    compute_kish_effective_sample_size,
    compute_sample_weights,
    estimate_rolling_residual_scale,
    evaluate_weight_recovery,
    generate_synthetic_fund,
    invert_rolling,
    select_regularization_oos_cv,
    test_lm_hac_structural_break,
)

DEFAULT_MICROSTRUCTURE_SEEDS: Final[int] = 20
DEFAULT_BREAK_REPLICATIONS: Final[int] = 500

STALE_FRACTION_GRID: Final[tuple[float, ...]] = (0.00, 0.15, 0.30, 0.45)
BREAK_WINDOW_DAYS: Final[int] = 42
BREAK_ALPHA_LEVELS: Final[tuple[float, ...]] = (0.01, 0.001)
BREAK_TACTICAL_SHIFT_PP: Final[float] = 18.0

_ROLLING_WINDOW_DAYS: Final[int] = 126
_ROLLING_HALFLIFE_DAYS: Final[float] = 35.0
_WARM_START_DAYS: Final[int] = 252
_SINGLE_DAY_BLOCK: Final[int] = 1
_TWO_DAY_BLOCK: Final[int] = 2
_KISH_BREAK_ALPHA: Final[float] = 0.005
_KISH_BREAK_MIN_L1_SHIFT: Final[float] = 0.14

_PCT_SCALE: Final[float] = 100.0
_BPS_SCALE: Final[float] = 1e-4
_SQ_NORM_FLOOR: Final[float] = 1e-18
_VARIANCE_FLOOR: Final[float] = 1e-18
_STD_FLOOR: Final[float] = 1e-12

_SHORT_RATE_COL: Final[int] = 0
_CURVE_NODE_COLS: Final[tuple[int, ...]] = (1, 2, 3, 4)
_GOVT_LONG_COL: Final[int] = 2
_GLOBAL_EQUITY_COL: Final[int] = 5
_ACTIVE_SHIFT_COLS: Final[tuple[int, ...]] = (2, 5)

_OBS_DURATION_SEED_OFFSET: Final[int] = 10_000
_STACKED_HORIZON_WEIGHT: Final[float] = 0.5

_BREAK_STUDENT_DF: Final[float] = 4.0
_MIN_STUDENT_DF: Final[float] = 2.0
_STRESS_DAY_PROB: Final[float] = 0.12
_STRESS_VOL_MULTIPLIER: Final[float] = 4.0
_TRACKING_BASE_SIGMA: Final[float] = 4.2e-4
_STALE_MARK_MA1_THETA: Final[float] = 0.40
_SPIKE_PROB: Final[float] = 0.025
_SPIKE_SCALE_BPS: Final[float] = 65.0
_HAC_LAGS: Final[int] = 2
_CLASSICAL_RIDGE_TRACE_FRAC: Final[float] = 0.05
_KURTOSIS_MOMENT: Final[int] = 4
_NORMAL_KURTOSIS: Final[float] = 3.0


@dataclass(frozen=True, slots=True)
class StalePricingRow:
    """Comparison of 1d L2, squared-magnitude negative control, and 2d Huber at one T+1 stale fraction."""

    stale_fraction: float
    l2_1d_mae_pp: float
    l2_1d_curve_mae_pp: float
    l2_1d_short_rate_bias_pp: float
    l2_1d_turnover_pp: float
    mag2_neg_ctrl_mae_pp: float
    mag2_neg_ctrl_curve_mae_pp: float
    mag2_neg_ctrl_turnover_pp: float
    huber_2d_mae_pp: float
    huber_2d_curve_mae_pp: float
    huber_2d_short_rate_bias_pp: float
    huber_2d_turnover_pp: float


@dataclass(frozen=True, slots=True)
class KishStackingComparison:
    """Naive row-count Kish dilution vs preserved unique-day Kish on stacked 1d+2d windows with duration prior."""

    window_days: int
    halflife_days: float
    stacked_row_count: int
    unblocked_1d_kish: float
    naive_stacked_kish: float
    kish_inflation_ratio: float
    naive_stacked_prior_precision_ratio: float
    naive_stacked_duration_error_years: float
    preserved_kish_duration_error_years: float
    naive_stacked_curve_mae_pp: float
    preserved_kish_curve_mae_pp: float
    naive_stacked_mae_pp: float
    preserved_kish_mae_pp: float

    @property
    def preserved_unblocked_kish(self) -> float:
        """Alias returning the preserved unique-day 1d Kish effective sample size."""
        return self.unblocked_1d_kish


@dataclass(frozen=True, slots=True)
class MicrostructureStudyResult:
    """Complete output of Study 3 (T+1 stale-pricing sweep, Mag^2 negative control, and Kish stacking)."""

    n_seeds: int
    base_seed: int
    seeds: tuple[int, ...]
    stale_rows: tuple[StalePricingRow, ...]
    kish_comparison: KishStackingComparison

    @property
    def rows(self) -> tuple[StalePricingRow, ...]:
        """Alias returning ``stale_rows``."""
        return self.stale_rows


@dataclass(frozen=True, slots=True)
class BreakDetectorRow:
    """Empirical Type-I false-alarm rate under H0 and detection power under H1 at significance ``alpha``."""

    alpha: float
    lm_hac_null_false_alarm_rate: float
    classical_chi2_null_false_alarm_rate: float
    lm_hac_alt_power: float
    classical_chi2_alt_power: float
    lm_hac_shift_mae_pp: float
    lm_hac_active_legs_mae_pp: float

    @property
    def lm_hac_null_false_alarm_pct(self) -> float:
        """LM-HAC empirical Type-I false-alarm percentage under H0."""
        return self.lm_hac_null_false_alarm_rate * _PCT_SCALE

    @property
    def classical_chi2_null_false_alarm_pct(self) -> float:
        """Classical homoskedastic chi-squared Type-I false-alarm percentage under H0."""
        return self.classical_chi2_null_false_alarm_rate * _PCT_SCALE

    @property
    def lm_hac_alt_power_pct(self) -> float:
        """LM-HAC empirical detection power percentage under H1."""
        return self.lm_hac_alt_power * _PCT_SCALE

    @property
    def classical_chi2_alt_power_pct(self) -> float:
        """Classical homoskedastic chi-squared detection power percentage under H1."""
        return self.classical_chi2_alt_power * _PCT_SCALE


@dataclass(frozen=True, slots=True)
class BreakPowerStudyResult:
    """Complete output of Study 4 (heavy-tailed H0 size and H1 +18 pp power for LM-HAC vs classical chi^2)."""

    n_replications: int
    base_seed: int
    window_days: int
    student_df: float
    tactical_shift_pp: float
    mean_null_acf1: float
    mean_null_excess_kurtosis: float
    rows: tuple[BreakDetectorRow, ...]


@dataclass(frozen=True, slots=True)
class _EstimatorPointMetrics:
    mae_pp: float
    curve_mae_pp: float
    short_rate_bias_pp: float
    turnover_pp: float


@dataclass(frozen=True, slots=True)
class _KishSeedSample:
    stacked_row_count: int
    unblocked_1d_kish: float
    naive_stacked_kish: float
    naive_duration_err_years: float
    preserved_duration_err_years: float
    naive_curve_mae_pp: float
    preserved_curve_mae_pp: float
    naive_mae_pp: float
    preserved_mae_pp: float


@dataclass(frozen=True, slots=True)
class _MicrostructureSeedPayload:
    per_level_rows: tuple[StalePricingRow, ...]
    kish_sample: _KishSeedSample


@dataclass(frozen=True, slots=True)
class _BreakWindowPair:
    x_win: FloatArray
    e_null: FloatArray
    e_alt: FloatArray
    acf1: float
    excess_kurtosis: float


def _validate_positive_count(count: int, name: str, base_seed: int) -> tuple[int, ...]:
    if count < 1:
        raise ValueError(f"{name} must be >= 1, got {count}.")
    if base_seed < 0:
        raise ValueError(f"base_seed must be >= 0, got {base_seed}.")
    return tuple(range(base_seed, base_seed + count))


def _build_squared_magnitude_adapter() -> StepAdapter:
    def _adapter(ctx: RollingStepContext) -> RollingStepSpec:
        win_start = max(0, ctx.period_end - _ROLLING_WINDOW_DAYS)
        x_win = ctx.X_history[win_start : ctx.period_end]
        omega = compute_sample_weights(len(x_win), halflife_days=_ROLLING_HALFLIFE_DAYS)
        sq_norms = np.sum(x_win**2, axis=1)
        mean_sq_norm = max(float(np.mean(sq_norms)), _SQ_NORM_FLOOR)
        raw_weights = omega * (1.0 + sq_norms / mean_sq_norm)
        sample_w = np.asarray(raw_weights / float(np.sum(raw_weights)), dtype=np.float64)
        return RollingStepSpec(sample_w=sample_w)

    return _adapter


def _summarize_rolling_point(res: RollingResult, true_eval: FloatArray) -> _EstimatorPointMetrics:
    rec = evaluate_weight_recovery(res.weights, true_eval)
    diff_pp = (res.weights - true_eval) * _PCT_SCALE
    curve_mae = float(np.mean(np.abs(diff_pp[:, _CURVE_NODE_COLS])))
    short_bias = float(np.mean(diff_pp[:, _SHORT_RATE_COL]))
    return _EstimatorPointMetrics(
        mae_pp=rec.mae_pp,
        curve_mae_pp=curve_mae,
        short_rate_bias_pp=short_bias,
        turnover_pp=res.mean_l1_turnover_pp,
    )


@dataclass(frozen=True, slots=True)
class _KishWindowCounts:
    stacked_row_count: int
    unblocked_1d_kish: float
    naive_stacked_kish: float


def _select_warmup_regularization(
    dataset: SyntheticFundDataset,
    *,
    block_days: int = _TWO_DAY_BLOCK,
) -> RegularizationTuningResult:
    first_end = int(dataset.period_starts[dataset.eval_start_period])
    return select_regularization_oos_cv(
        dataset.X_daily[:first_end],
        dataset.y_daily[:first_end],
        dataset.constraints,
        period_starts=dataset.period_starts[: dataset.eval_start_period],
        period_ends=dataset.period_ends[: dataset.eval_start_period],
        window_days=_ROLLING_WINDOW_DAYS,
        halflife_days=_ROLLING_HALFLIFE_DAYS,
        block_days=block_days,
    )


def _evaluate_stale_level_for_seed(seed: int, stale_fraction: float) -> StalePricingRow:
    ds = generate_synthetic_fund(SyntheticMarketConfig(seed=seed, stale_fraction=stale_fraction))
    true_eval = ds.w_true_periods[ds.eval_start_period :]
    cv_1d = _select_warmup_regularization(ds, block_days=_SINGLE_DAY_BLOCK)
    cv_2d = _select_warmup_regularization(ds, block_days=_TWO_DAY_BLOCK)

    res_1d = invert_rolling(
        ds.X_daily,
        ds.y_daily,
        ds.constraints,
        period_starts=ds.period_starts,
        period_ends=ds.period_ends,
        eval_start_period=ds.eval_start_period,
        window_days=_ROLLING_WINDOW_DAYS,
        halflife_days=_ROLLING_HALFLIFE_DAYS,
        warm_start_days=_WARM_START_DAYS,
        loss="l2",
        lam_turn=cv_1d.lam_turn,
        penalty_metric="cov_blend",
        penalty_blend_eta=cv_1d.penalty_blend_eta,
        block_days=_SINGLE_DAY_BLOCK,
    )
    res_mag2 = invert_rolling(
        ds.X_daily,
        ds.y_daily,
        ds.constraints,
        period_starts=ds.period_starts,
        period_ends=ds.period_ends,
        eval_start_period=ds.eval_start_period,
        window_days=_ROLLING_WINDOW_DAYS,
        halflife_days=_ROLLING_HALFLIFE_DAYS,
        warm_start_days=_WARM_START_DAYS,
        loss="l2",
        lam_turn=cv_1d.lam_turn,
        penalty_metric="cov_blend",
        penalty_blend_eta=cv_1d.penalty_blend_eta,
        block_days=_SINGLE_DAY_BLOCK,
        step_adapter=_build_squared_magnitude_adapter(),
    )
    res_2d = invert_rolling(
        ds.X_daily,
        ds.y_daily,
        ds.constraints,
        period_starts=ds.period_starts,
        period_ends=ds.period_ends,
        eval_start_period=ds.eval_start_period,
        window_days=_ROLLING_WINDOW_DAYS,
        halflife_days=_ROLLING_HALFLIFE_DAYS,
        warm_start_days=_WARM_START_DAYS,
        loss="huber",
        lam_turn=cv_2d.lam_turn,
        penalty_metric="cov_blend",
        penalty_blend_eta=cv_2d.penalty_blend_eta,
        block_days=_TWO_DAY_BLOCK,
        preserve_unblocked_kish=True,
    )

    m_1d = _summarize_rolling_point(res_1d, true_eval)
    m_mag2 = _summarize_rolling_point(res_mag2, true_eval)
    m_2d = _summarize_rolling_point(res_2d, true_eval)
    return StalePricingRow(
        stale_fraction=stale_fraction,
        l2_1d_mae_pp=m_1d.mae_pp,
        l2_1d_curve_mae_pp=m_1d.curve_mae_pp,
        l2_1d_short_rate_bias_pp=m_1d.short_rate_bias_pp,
        l2_1d_turnover_pp=m_1d.turnover_pp,
        mag2_neg_ctrl_mae_pp=m_mag2.mae_pp,
        mag2_neg_ctrl_curve_mae_pp=m_mag2.curve_mae_pp,
        mag2_neg_ctrl_turnover_pp=m_mag2.turnover_pp,
        huber_2d_mae_pp=m_2d.mae_pp,
        huber_2d_curve_mae_pp=m_2d.curve_mae_pp,
        huber_2d_short_rate_bias_pp=m_2d.short_rate_bias_pp,
        huber_2d_turnover_pp=m_2d.turnover_pp,
    )


def _is_kish_step_break(ctx: RollingStepContext) -> bool:
    if ctx.w_prev is None or ctx.period_end < BREAK_WINDOW_DAYS:
        return False
    x_brk = ctx.X_history[ctx.period_end - BREAK_WINDOW_DAYS : ctx.period_end]
    y_brk = ctx.y_history[ctx.period_end - BREAK_WINDOW_DAYS : ctx.period_end]
    brk = test_lm_hac_structural_break(x_brk, y_brk - x_brk @ ctx.w_prev, alpha=_KISH_BREAK_ALPHA)
    return bool(brk.detected and float(np.sum(np.abs(brk.estimated_shift))) >= _KISH_BREAK_MIN_L1_SHIFT)


def _resolve_stacked_step_priors(
    ctx: RollingStepContext,
    dataset: SyntheticFundDataset,
    *,
    x_1d: FloatArray,
    y_1d: FloatArray,
    d_true: FloatArray,
    d_proxy: FloatArray,
    coupon_mask: FloatArray,
    obs_noise: FloatArray,
    first_end: int,
) -> tuple[GaussianLinearPrior, ...]:
    if ctx.step_index < DURATION_REPORT_LAG_PERIODS:
        return ()
    if ctx.w_prev is not None:
        sig_eps_t = estimate_rolling_residual_scale(x_1d, y_1d, ctx.w_prev, block_days=_TWO_DAY_BLOCK)
    else:
        cal_end = first_end if first_end > 0 else ctx.period_start
        sig_eps_t = calibrate_causal_warm_start_sig_eps(
            ctx.X_history[:cal_end],
            ctx.y_history[:cal_end],
            dataset.constraints,
            first_end=cal_end,
            block_days=_TWO_DAY_BLOCK,
        )
    lag_period = ctx.step_index - DURATION_REPORT_LAG_PERIODS
    prior = build_coupon_sleeve_duration_prior(
        dataset.w_true_periods[lag_period],
        float(obs_noise[lag_period]),
        d_true=d_true,
        d_proxy=d_proxy,
        coupon_mask=coupon_mask,
        sig_eps=sig_eps_t,
        is_break_regime=_is_kish_step_break(ctx),
    )
    return (prior,)


def _build_stacked_multihorizon_adapter(
    dataset: SyntheticFundDataset,
    *,
    preserve_unblocked_kish: bool,
    kish_stats_sink: list[_KishWindowCounts],
) -> StepAdapter:
    n_assets = dataset.constraints.n_assets
    d_true = np.asarray(DURATION_TRUE_YEARS[:n_assets], dtype=np.float64)
    d_proxy = np.asarray(DURATION_PROXY_YEARS[:n_assets], dtype=np.float64)
    coupon_mask = build_coupon_sleeve_mask(n_assets)
    rng_obs = np.random.default_rng(dataset.config.seed + _OBS_DURATION_SEED_OFFSET)
    obs_noise = rng_obs.normal(0.0, DURATION_OBS_NOISE_YEARS, size=len(dataset.period_ends))
    first_end = int(dataset.period_starts[dataset.eval_start_period])

    def _adapter(ctx: RollingStepContext) -> RollingStepSpec:
        win_start = max(0, ctx.period_end - _ROLLING_WINDOW_DAYS)
        x_1d = ctx.X_history[win_start : ctx.period_end]
        y_1d = ctx.y_history[win_start : ctx.period_end]
        sw_1d = compute_sample_weights(len(x_1d), halflife_days=_ROLLING_HALFLIFE_DAYS)
        x_2d, y_2d, sw_2d = build_multiday_block_samples(x_1d, y_1d, block_days=_TWO_DAY_BLOCK, sample_w=sw_1d)
        x_stacked = np.vstack([x_1d, x_2d])
        y_stacked = np.concatenate([y_1d, y_2d])
        sw_stacked = np.concatenate([_STACKED_HORIZON_WEIGHT * sw_1d, _STACKED_HORIZON_WEIGHT * sw_2d])

        kish_1d = compute_kish_effective_sample_size(sw_1d, len(x_1d))
        kish_naive = compute_kish_effective_sample_size(sw_stacked, len(sw_stacked))
        if not kish_stats_sink:
            kish_stats_sink.append(
                _KishWindowCounts(
                    stacked_row_count=len(sw_stacked),
                    unblocked_1d_kish=kish_1d,
                    naive_stacked_kish=kish_naive,
                )
            )

        priors = _resolve_stacked_step_priors(
            ctx,
            dataset,
            x_1d=x_1d,
            y_1d=y_1d,
            d_true=d_true,
            d_proxy=d_proxy,
            coupon_mask=coupon_mask,
            obs_noise=obs_noise,
            first_end=first_end,
        )
        return RollingStepSpec(
            X_fit=x_stacked,
            y_fit=y_stacked,
            sample_w=sw_stacked,
            recompute_auto_huber_delta=True,
            gaussian_priors=priors,
            effective_sample_size=kish_1d if preserve_unblocked_kish else None,
        )

    return _adapter


def _evaluate_kish_stacking_for_seed(seed: int) -> _KishSeedSample:
    ds = generate_synthetic_fund(SyntheticMarketConfig(seed=seed))
    true_eval = ds.w_true_periods[ds.eval_start_period :]
    d_true = np.asarray(DURATION_TRUE_YEARS[: ds.constraints.n_assets], dtype=np.float64)
    cv_reg = _select_warmup_regularization(ds, block_days=_TWO_DAY_BLOCK)
    kish_sink: list[_KishWindowCounts] = []

    naive_adapter = _build_stacked_multihorizon_adapter(
        ds,
        preserve_unblocked_kish=False,
        kish_stats_sink=kish_sink,
    )
    preserved_adapter = _build_stacked_multihorizon_adapter(
        ds,
        preserve_unblocked_kish=True,
        kish_stats_sink=kish_sink,
    )
    res_naive = invert_rolling(
        ds.X_daily,
        ds.y_daily,
        ds.constraints,
        period_starts=ds.period_starts,
        period_ends=ds.period_ends,
        eval_start_period=ds.eval_start_period,
        window_days=_ROLLING_WINDOW_DAYS,
        halflife_days=_ROLLING_HALFLIFE_DAYS,
        warm_start_days=_WARM_START_DAYS,
        loss="huber",
        lam_turn=cv_reg.lam_turn,
        penalty_metric="cov_blend",
        penalty_blend_eta=cv_reg.penalty_blend_eta,
        step_adapter=naive_adapter,
    )
    res_preserved = invert_rolling(
        ds.X_daily,
        ds.y_daily,
        ds.constraints,
        period_starts=ds.period_starts,
        period_ends=ds.period_ends,
        eval_start_period=ds.eval_start_period,
        window_days=_ROLLING_WINDOW_DAYS,
        halflife_days=_ROLLING_HALFLIFE_DAYS,
        warm_start_days=_WARM_START_DAYS,
        loss="huber",
        lam_turn=cv_reg.lam_turn,
        penalty_metric="cov_blend",
        penalty_blend_eta=cv_reg.penalty_blend_eta,
        step_adapter=preserved_adapter,
    )

    counts = kish_sink[0]
    m_naive = _summarize_rolling_point(res_naive, true_eval)
    m_pres = _summarize_rolling_point(res_preserved, true_eval)
    naive_dur_err = float(np.mean(np.abs((res_naive.weights - true_eval) @ d_true)))
    pres_dur_err = float(np.mean(np.abs((res_preserved.weights - true_eval) @ d_true)))
    return _KishSeedSample(
        stacked_row_count=counts.stacked_row_count,
        unblocked_1d_kish=counts.unblocked_1d_kish,
        naive_stacked_kish=counts.naive_stacked_kish,
        naive_duration_err_years=naive_dur_err,
        preserved_duration_err_years=pres_dur_err,
        naive_curve_mae_pp=m_naive.curve_mae_pp,
        preserved_curve_mae_pp=m_pres.curve_mae_pp,
        naive_mae_pp=m_naive.mae_pp,
        preserved_mae_pp=m_pres.mae_pp,
    )


def _evaluate_microstructure_seed_worker(seed: int) -> _MicrostructureSeedPayload:
    rows = tuple(_evaluate_stale_level_for_seed(seed, sf) for sf in STALE_FRACTION_GRID)
    kish_sample = _evaluate_kish_stacking_for_seed(seed)
    return _MicrostructureSeedPayload(per_level_rows=rows, kish_sample=kish_sample)


def _aggregate_stale_rows(payloads: Sequence[_MicrostructureSeedPayload]) -> tuple[StalePricingRow, ...]:
    aggregated: list[StalePricingRow] = []
    for level_idx, sf in enumerate(STALE_FRACTION_GRID):
        level_samples = [p.per_level_rows[level_idx] for p in payloads]
        aggregated.append(
            StalePricingRow(
                stale_fraction=sf,
                l2_1d_mae_pp=float(np.mean([r.l2_1d_mae_pp for r in level_samples])),
                l2_1d_curve_mae_pp=float(np.mean([r.l2_1d_curve_mae_pp for r in level_samples])),
                l2_1d_short_rate_bias_pp=float(np.mean([r.l2_1d_short_rate_bias_pp for r in level_samples])),
                l2_1d_turnover_pp=float(np.mean([r.l2_1d_turnover_pp for r in level_samples])),
                mag2_neg_ctrl_mae_pp=float(np.mean([r.mag2_neg_ctrl_mae_pp for r in level_samples])),
                mag2_neg_ctrl_curve_mae_pp=float(np.mean([r.mag2_neg_ctrl_curve_mae_pp for r in level_samples])),
                mag2_neg_ctrl_turnover_pp=float(np.mean([r.mag2_neg_ctrl_turnover_pp for r in level_samples])),
                huber_2d_mae_pp=float(np.mean([r.huber_2d_mae_pp for r in level_samples])),
                huber_2d_curve_mae_pp=float(np.mean([r.huber_2d_curve_mae_pp for r in level_samples])),
                huber_2d_short_rate_bias_pp=float(np.mean([r.huber_2d_short_rate_bias_pp for r in level_samples])),
                huber_2d_turnover_pp=float(np.mean([r.huber_2d_turnover_pp for r in level_samples])),
            )
        )
    return tuple(aggregated)


def _aggregate_kish_comparison(payloads: Sequence[_MicrostructureSeedPayload]) -> KishStackingComparison:
    samples = [p.kish_sample for p in payloads]
    kish_1d = float(np.mean([s.unblocked_1d_kish for s in samples]))
    kish_naive = float(np.mean([s.naive_stacked_kish for s in samples]))
    return KishStackingComparison(
        window_days=_ROLLING_WINDOW_DAYS,
        halflife_days=_ROLLING_HALFLIFE_DAYS,
        stacked_row_count=samples[0].stacked_row_count,
        unblocked_1d_kish=kish_1d,
        naive_stacked_kish=kish_naive,
        kish_inflation_ratio=kish_naive / kish_1d,
        naive_stacked_prior_precision_ratio=kish_1d / kish_naive,
        naive_stacked_duration_error_years=float(np.mean([s.naive_duration_err_years for s in samples])),
        preserved_kish_duration_error_years=float(np.mean([s.preserved_duration_err_years for s in samples])),
        naive_stacked_curve_mae_pp=float(np.mean([s.naive_curve_mae_pp for s in samples])),
        preserved_kish_curve_mae_pp=float(np.mean([s.preserved_curve_mae_pp for s in samples])),
        naive_stacked_mae_pp=float(np.mean([s.naive_mae_pp for s in samples])),
        preserved_kish_mae_pp=float(np.mean([s.preserved_mae_pp for s in samples])),
    )


def run_microstructure_and_kish_study(
    *,
    n_seeds: int = DEFAULT_MICROSTRUCTURE_SEEDS,
    base_seed: int = DEFAULT_BASE_SEED,
) -> MicrostructureStudyResult:
    """Run Study 3: T+1 stale-pricing sweep, squared-magnitude negative control, and Kish stacking dilution."""
    seeds = _validate_positive_count(n_seeds, "n_seeds", base_seed)
    payloads = (
        [_evaluate_microstructure_seed_worker(seeds[0])]
        if len(seeds) == 1
        else list(_get_worker_pool().map(_evaluate_microstructure_seed_worker, seeds))
    )
    return MicrostructureStudyResult(
        n_seeds=n_seeds,
        base_seed=base_seed,
        seeds=seeds,
        stale_rows=_aggregate_stale_rows(payloads),
        kish_comparison=_aggregate_kish_comparison(payloads),
    )


def _classical_homoskedastic_lm_pvalue(x_recent: FloatArray, residuals: FloatArray) -> float:
    t_obs, k_assets = x_recent.shape
    xtx = x_recent.T @ x_recent
    eye_k = np.eye(k_assets, dtype=np.float64)
    ridge = _CLASSICAL_RIDGE_TRACE_FRAC * max(float(np.trace(xtx)) / float(k_assets), _VARIANCE_FLOOR) * eye_k
    p_inv = np.asarray(np.linalg.solve(xtx + ridge, eye_k), dtype=np.float64)
    df_eff = float(np.clip(np.trace(p_inv @ xtx), 1.0, float(k_assets)))
    score_g = x_recent.T @ residuals
    beta_ols = p_inv @ score_g
    rss = float(np.sum((residuals - x_recent @ beta_ols) ** 2))
    denom_dof = max(float(t_obs) - df_eff, 1.0)
    sigma2_hat = max(rss / denom_dof, _VARIANCE_FLOOR)
    lm_stat = max(0.0, float(score_g @ beta_ols)) / sigma2_hat
    return float(chi2.sf(lm_stat, df=df_eff))


def _simulate_break_window_pair(
    chol_cov: FloatArray,
    tactical_shift: FloatArray,
    seed: int,
) -> _BreakWindowPair:
    k_assets = int(chol_cov.shape[0])
    rng = np.random.default_rng(seed)
    radial = np.sqrt((_BREAK_STUDENT_DF - _MIN_STUDENT_DF) / rng.chisquare(_BREAK_STUDENT_DF, size=BREAK_WINDOW_DAYS))
    stress_mask = rng.random(BREAK_WINDOW_DAYS) < _STRESS_DAY_PROB
    vol_envelope = np.where(stress_mask, _STRESS_VOL_MULTIPLIER, 1.0) * radial
    x_win = np.asarray((rng.standard_normal((BREAK_WINDOW_DAYS, k_assets)) @ chol_cov.T) * vol_envelope[:, None])

    t_scale = float(np.sqrt((_BREAK_STUDENT_DF - _MIN_STUDENT_DF) / _BREAK_STUDENT_DF))
    z_u = rng.standard_t(_BREAK_STUDENT_DF, size=BREAK_WINDOW_DAYS + 1) * t_scale
    extended_env = np.concatenate([np.ones(1, dtype=np.float64), vol_envelope])
    u_raw = z_u * extended_env * _TRACKING_BASE_SIGMA
    e_ma1 = u_raw[1:] - _STALE_MARK_MA1_THETA * u_raw[:-1]
    spike_hits = rng.random(BREAK_WINDOW_DAYS) < _SPIKE_PROB
    spike_signs = rng.choice(np.array([-1.0, 1.0]), size=BREAK_WINDOW_DAYS)
    spikes = spike_hits * spike_signs * (_SPIKE_SCALE_BPS * _BPS_SCALE)
    e_null = np.asarray(e_ma1 + spikes, dtype=np.float64)
    e_alt = np.asarray(e_null + x_win @ tactical_shift, dtype=np.float64)

    sd_null = float(np.std(e_null))
    acf1 = (
        float(np.corrcoef(e_null[:-1], e_null[1:])[0, 1])
        if float(np.std(e_null[:-1])) > _STD_FLOOR and float(np.std(e_null[1:])) > _STD_FLOOR
        else 0.0
    )
    kurt = (
        float(np.mean(((e_null - np.mean(e_null)) / sd_null) ** _KURTOSIS_MOMENT) - _NORMAL_KURTOSIS)
        if sd_null > _STD_FLOOR
        else 0.0
    )
    return _BreakWindowPair(
        x_win=x_win,
        e_null=e_null,
        e_alt=e_alt,
        acf1=acf1,
        excess_kurtosis=kurt,
    )


def run_break_detector_study(
    *,
    n_replications: int = DEFAULT_BREAK_REPLICATIONS,
    base_seed: int = DEFAULT_BASE_SEED,
) -> BreakPowerStudyResult:
    """Run Study 4: Type-I false-alarm size under H0 and H1 (+18 pp shift) power for LM-HAC vs classical chi^2."""
    rep_seeds = _validate_positive_count(n_replications, "n_replications", base_seed)
    ref_cov = generate_synthetic_fund(SyntheticMarketConfig(seed=base_seed)).true_covariance
    chol_cov = np.asarray(np.linalg.cholesky(ref_cov), dtype=np.float64)
    k_assets = int(chol_cov.shape[0])

    tactical_shift = np.zeros(k_assets, dtype=np.float64)
    shift_decimal = BREAK_TACTICAL_SHIFT_PP / _PCT_SCALE
    tactical_shift[_GOVT_LONG_COL] = -shift_decimal
    tactical_shift[_GLOBAL_EQUITY_COL] = shift_decimal

    hac_null_pvals = np.zeros(n_replications, dtype=np.float64)
    chi2_null_pvals = np.zeros(n_replications, dtype=np.float64)
    hac_alt_pvals = np.zeros(n_replications, dtype=np.float64)
    chi2_alt_pvals = np.zeros(n_replications, dtype=np.float64)
    shift_maes_pp = np.zeros(n_replications, dtype=np.float64)
    active_legs_maes_pp = np.zeros(n_replications, dtype=np.float64)
    null_acf1_vals = np.zeros(n_replications, dtype=np.float64)
    null_kurt_vals = np.zeros(n_replications, dtype=np.float64)

    probe_alpha = BREAK_ALPHA_LEVELS[0]
    for idx, rep_seed in enumerate(rep_seeds):
        win_pair = _simulate_break_window_pair(chol_cov, tactical_shift, rep_seed)
        null_acf1_vals[idx] = win_pair.acf1
        null_kurt_vals[idx] = win_pair.excess_kurtosis

        hac_null = test_lm_hac_structural_break(win_pair.x_win, win_pair.e_null, alpha=probe_alpha, hac_lags=_HAC_LAGS)
        hac_alt = test_lm_hac_structural_break(win_pair.x_win, win_pair.e_alt, alpha=probe_alpha, hac_lags=_HAC_LAGS)
        hac_null_pvals[idx] = hac_null.p_value
        hac_alt_pvals[idx] = hac_alt.p_value
        chi2_null_pvals[idx] = _classical_homoskedastic_lm_pvalue(win_pair.x_win, win_pair.e_null)
        chi2_alt_pvals[idx] = _classical_homoskedastic_lm_pvalue(win_pair.x_win, win_pair.e_alt)

        shift_err_pp = np.abs(hac_alt.estimated_shift - tactical_shift) * _PCT_SCALE
        shift_maes_pp[idx] = float(np.mean(shift_err_pp))
        active_legs_maes_pp[idx] = float(np.mean(shift_err_pp[list(_ACTIVE_SHIFT_COLS)]))

    mean_shift_mae = float(np.mean(shift_maes_pp))
    mean_active_mae = float(np.mean(active_legs_maes_pp))
    rows = tuple(
        BreakDetectorRow(
            alpha=alpha,
            lm_hac_null_false_alarm_rate=float(np.mean(hac_null_pvals < alpha)),
            classical_chi2_null_false_alarm_rate=float(np.mean(chi2_null_pvals < alpha)),
            lm_hac_alt_power=float(np.mean(hac_alt_pvals < alpha)),
            classical_chi2_alt_power=float(np.mean(chi2_alt_pvals < alpha)),
            lm_hac_shift_mae_pp=mean_shift_mae,
            lm_hac_active_legs_mae_pp=mean_active_mae,
        )
        for alpha in BREAK_ALPHA_LEVELS
    )
    return BreakPowerStudyResult(
        n_replications=n_replications,
        base_seed=base_seed,
        window_days=BREAK_WINDOW_DAYS,
        student_df=_BREAK_STUDENT_DF,
        tactical_shift_pp=BREAK_TACTICAL_SHIFT_PP,
        mean_null_acf1=float(np.mean(null_acf1_vals)),
        mean_null_excess_kurtosis=float(np.mean(null_kurt_vals)),
        rows=rows,
    )
