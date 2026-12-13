"""Non-circular multi-factor synthetic fund generator and weight-recovery metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from portfolio_inversion import types as _t

_FUNDED_ASSET_NAMES: Final[tuple[str, ...]] = (
    "short_rate",
    "govt_mid",
    "govt_long",
    "linker_long",
    "corp_credit",
    "global_equity",
)
_ALL_ASSET_NAMES: Final[tuple[str, ...]] = (*_FUNDED_ASSET_NAMES, "fx_forward_overlay")

_N_FUNDED: Final[int] = 6
_N_FACTORS: Final[int] = 5
_N_BASIS: Final[int] = 3
_EQUITY_COL: Final[int] = 5
_OVERLAY_COL: Final[int] = 6
_STALE_COLS: Final[tuple[int, int, int]] = (2, 3, 4)

_MIN_PERIODS: Final[int] = 2
_MIN_DAYS: Final[int] = 2
_MIN_EQ_CAP: Final[float] = 0.10
_MIN_DF: Final[float] = 2.0

_BPS_SCALE: Final[float] = 1e-4
_PCT_SCALE: Final[float] = 100.0
_GROSS_FLOOR: Final[float] = 1e-6
_RET_FLOOR: Final[float] = -0.25
_STD_FLOOR: Final[float] = 1e-8

_TARGET_CAP_BUFFER_RATIO: Final[float] = 0.80
_REFERENCE_MAX_OVERLAY_WEIGHT: Final[float] = 0.15
_TARGET_WEIGHT_JITTER_STD: Final[float] = 0.0025
_RAW_FUNDED_WEIGHT_MIN: Final[float] = 0.02
_RAW_FUNDED_WEIGHT_MAX: Final[float] = 0.85
_OVERLAY_MEAN_PRE_SHIFT: Final[float] = 0.025
_OVERLAY_MEAN_POST_SHIFT: Final[float] = -0.020
_OVERLAY_CYCLE_AMP: Final[float] = 0.012
_OVERLAY_CYCLE_FREQ: Final[float] = 0.30
_OVERLAY_JITTER_STD: Final[float] = 0.002
_OUTLIER_MAGNITUDE_LOW: Final[float] = 0.9
_OUTLIER_MAGNITUDE_HIGH: Final[float] = 1.4

_FACTOR_VOLS: Final[_t.FloatArray] = np.array([0.0042, 0.0022, 0.0018, 0.0105, 0.0060], dtype=np.float64)
_FACTOR_LOADINGS: Final[_t.FloatArray] = np.array(
    [
        [0.04, -0.02, 0.00, 0.00, 0.00],
        [0.75, -0.38, 0.00, 0.00, 0.00],
        [1.35, 0.32, 0.00, 0.00, 0.00],
        [1.15, 0.22, 0.38, 0.02, 0.00],
        [0.90, 0.08, 0.85, 0.10, 0.00],
        [-0.10, 0.05, 0.20, 1.00, 0.10],
        [0.05, 0.00, 0.15, -0.20, 1.00],
    ],
    dtype=np.float64,
)
_SPECIFIC_VOLS: Final[_t.FloatArray] = np.array(
    [0.00016, 0.00050, 0.00060, 0.00070, 0.00075, 0.00180, 0.00120],
    dtype=np.float64,
)
_DAILY_DRIFT: Final[_t.FloatArray] = np.array(
    [0.00016, 0.00020, 0.00024, 0.00023, 0.00026, 0.00038, 0.00004],
    dtype=np.float64,
)
_BASE_WEIGHTS_PRE_SHIFT: Final[_t.FloatArray] = np.array([0.14, 0.22, 0.22, 0.14, 0.10, 0.18], dtype=np.float64)
_BASE_WEIGHTS_POST_SHIFT: Final[_t.FloatArray] = np.array([0.16, 0.21, 0.16, 0.14, 0.10, 0.23], dtype=np.float64)
_CYCLE_AMP: Final[_t.FloatArray] = np.array([-0.018, 0.015, 0.018, -0.012, 0.010, -0.014], dtype=np.float64)
_CYCLE_FREQ: Final[_t.FloatArray] = np.array([0.28, 0.24, 0.22, 0.20, 0.31, 0.25], dtype=np.float64)
_CYCLE_PHASE: Final[_t.FloatArray] = np.array([0.0, 0.5 * np.pi, 0.4, 0.5 * np.pi, 0.0, 0.0], dtype=np.float64)


@dataclass(frozen=True, slots=True)
class SyntheticMarketConfig:
    """Parametric configuration for non-circular collinear fixed-income and multi-asset benchmarks."""

    n_periods: int = 48
    warmup_periods: int = 12
    days_per_period: int = 21
    regime_shift_period: int = 26
    include_unfunded_overlay: bool = True
    max_equity_weight: float = 0.45
    max_overlay_weight: float = 0.15
    stale_fraction: float = 0.30
    student_df: float | None = 5.0
    idiosyncratic_noise_bps: float = 8.0
    basis_tracking_noise_bps: float = 4.0
    outlier_prob: float = 0.015
    outlier_scale_bps: float = 65.0
    seed: int = 2026

    def __post_init__(self) -> None:
        n_periods = _t._require_int(self.n_periods, "n_periods", _MIN_PERIODS)
        warmup_periods = _t._require_int(self.warmup_periods, "warmup_periods", 0)
        regime_shift = _t._require_int(self.regime_shift_period, "regime_shift_period", 0)
        days_per_period = _t._require_int(self.days_per_period, "days_per_period", _MIN_DAYS)
        seed = _t._require_int(self.seed, "seed", 0)
        if warmup_periods >= n_periods or regime_shift >= n_periods:
            bad = "warmup_periods" if warmup_periods >= n_periods else "regime_shift_period"
            raise ValueError(f"{bad} must be < n_periods ({n_periods}).")
        int_fields = (
            ("n_periods", n_periods),
            ("warmup_periods", warmup_periods),
            ("days_per_period", days_per_period),
            ("regime_shift_period", regime_shift),
            ("seed", seed),
        )
        for field_name, int_val in int_fields:
            object.__setattr__(self, field_name, int_val)
        object.__setattr__(
            self,
            "include_unfunded_overlay",
            _t._require_bool(self.include_unfunded_overlay, "include_unfunded_overlay"),
        )
        object.__setattr__(
            self,
            "student_df",
            _t._opt_scalar(self.student_df, "student_df", _MIN_DF, strict=True),
        )
        for field_name in ("max_overlay_weight", "stale_fraction", "outlier_prob"):
            object.__setattr__(self, field_name, _t._require_scalar(getattr(self, field_name), field_name, 0.0, 1.0))
        object.__setattr__(
            self,
            "max_equity_weight",
            _t._require_scalar(self.max_equity_weight, "max_equity_weight", _MIN_EQ_CAP, 1.0),
        )
        for field_name in ("idiosyncratic_noise_bps", "basis_tracking_noise_bps", "outlier_scale_bps"):
            object.__setattr__(self, field_name, _t._require_scalar(getattr(self, field_name), field_name, 0.0))


@dataclass(frozen=True, slots=True)
class SyntheticFundDataset:
    """Simulated multi-period fund returns, drifted daily holdings, and structural constraints."""

    config: SyntheticMarketConfig
    asset_names: tuple[str, ...]
    funded_mask: NDArray[np.bool_]
    X_daily: _t.FloatArray
    y_daily: _t.FloatArray
    w_target_periods: _t.FloatArray
    w_true_periods: _t.FloatArray
    w_true_daily: _t.FloatArray
    period_starts: _t.IntArray
    period_ends: _t.IntArray
    eval_start_period: int
    regime_shift_period: int
    true_covariance: _t.FloatArray
    condition_number: float
    constraints: _t.LinearConstraints


@dataclass(frozen=True, slots=True)
class WeightRecoveryMetrics:
    """Weight estimation accuracy and L1 turnover recovery summary in percentage points."""

    mae_pp: float
    rmse_pp: float
    max_abs_error_pp: float
    estimated_turnover_pp: float
    true_turnover_pp: float

    def __post_init__(self) -> None:
        for field_name in WeightRecoveryMetrics.__slots__:
            object.__setattr__(self, field_name, _t._require_scalar(getattr(self, field_name), field_name, 0.0))


def _sample_shocks(rng: np.random.Generator, shape: tuple[int, ...], df: float | None) -> _t.FloatArray:
    shocks = (
        rng.standard_normal(size=shape) if df is None else rng.standard_t(df, size=shape) * np.sqrt((df - _MIN_DF) / df)
    )
    return np.asarray(shocks, dtype=np.float64)


def _build_structural_constraints(
    funded_mask: NDArray[np.bool_], equity_cap: float, overlay_cap: float
) -> _t.LinearConstraints:
    n_assets = int(funded_mask.shape[0])
    eye_k = np.eye(n_assets, dtype=np.float64)
    lower_neg = np.array([0.0] * _N_FUNDED + ([overlay_cap] if n_assets > _N_FUNDED else []), dtype=np.float64)
    upper_pos = np.array(
        [1.0, 1.0, 1.0, 1.0, 1.0, equity_cap] + ([overlay_cap] if n_assets > _N_FUNDED else []),
        dtype=np.float64,
    )
    a_eq = funded_mask.astype(np.float64)[None, :]
    return _t.LinearConstraints(
        A_eq=a_eq,
        b_eq=np.array([1.0], dtype=np.float64),
        G_ineq=np.vstack([-eye_k, eye_k]),
        h_ineq=np.concatenate([lower_neg, upper_pos]),
    )


def _simulate_targets_and_drift(
    cfg: SyntheticMarketConfig,
    x_daily: _t.FloatArray,
    funded_mask: NDArray[np.bool_],
    rng: np.random.Generator,
) -> tuple[_t.FloatArray, _t.FloatArray, _t.FloatArray, _t.IntArray, _t.IntArray]:
    n_periods = cfg.n_periods
    n_assets = int(funded_mask.shape[0])
    days_per_period = cfg.days_per_period

    equity_limit = _TARGET_CAP_BUFFER_RATIO * cfg.max_equity_weight
    overlay_scale = cfg.max_overlay_weight / _REFERENCE_MAX_OVERLAY_WEIGHT
    overlay_limit = _TARGET_CAP_BUFFER_RATIO * cfg.max_overlay_weight

    w_target = np.zeros((n_periods, n_assets), dtype=np.float64)
    for period_idx in range(n_periods):
        base_weights = _BASE_WEIGHTS_PRE_SHIFT if period_idx < cfg.regime_shift_period else _BASE_WEIGHTS_POST_SHIFT
        cycle_offset = _CYCLE_AMP * np.sin(_CYCLE_FREQ * period_idx + _CYCLE_PHASE) + rng.normal(
            0.0, _TARGET_WEIGHT_JITTER_STD, size=_N_FUNDED
        )
        raw_funded = np.clip(base_weights + cycle_offset, _RAW_FUNDED_WEIGHT_MIN, _RAW_FUNDED_WEIGHT_MAX)
        raw_funded = raw_funded / float(np.sum(raw_funded))
        if raw_funded[_EQUITY_COL] > equity_limit:
            raw_funded[:_EQUITY_COL] *= (1.0 - equity_limit) / float(np.sum(raw_funded[:_EQUITY_COL]))
            raw_funded[_EQUITY_COL] = equity_limit
        w_target[period_idx, :_N_FUNDED] = raw_funded
        if n_assets > _N_FUNDED:
            regime_mean = _OVERLAY_MEAN_PRE_SHIFT if period_idx < cfg.regime_shift_period else _OVERLAY_MEAN_POST_SHIFT
            overlay_mean = (regime_mean + _OVERLAY_CYCLE_AMP * np.cos(_OVERLAY_CYCLE_FREQ * period_idx)) * overlay_scale
            overlay_draw = overlay_mean + float(rng.normal(0.0, _OVERLAY_JITTER_STD * overlay_scale))
            w_target[period_idx, _OVERLAY_COL] = float(np.clip(overlay_draw, -overlay_limit, overlay_limit))

    period_starts = _t._require_int_vector(
        np.arange(n_periods, dtype=np.int64) * days_per_period,
        "period_starts",
        min_value=0,
    )
    period_ends = _t._require_int_vector(
        np.arange(1, n_periods + 1, dtype=np.int64) * days_per_period,
        "period_ends",
        min_value=1,
    )
    w_daily = np.zeros((n_periods * days_per_period, n_assets), dtype=np.float64)
    w_close = np.zeros((n_periods, n_assets), dtype=np.float64)
    for period_idx in range(n_periods):
        w_cur = w_target[period_idx].copy()
        for day_idx in range(int(period_starts[period_idx]), int(period_ends[period_idx])):
            w_daily[day_idx] = w_cur
            gross = np.maximum(1.0 + x_daily[day_idx, funded_mask], _GROSS_FLOOR)
            w_cur = w_cur.copy()
            w_cur[funded_mask] = (w_cur[funded_mask] * gross) / float(np.sum(w_cur[funded_mask] * gross))
        w_close[period_idx] = w_cur
    return w_target, w_close, w_daily, period_starts, period_ends


def generate_synthetic_fund(config: SyntheticMarketConfig | None = None) -> SyntheticFundDataset:
    """Generate a non-circular multi-period synthetic fund benchmark with drift and T+1 stale pricing."""
    cfg = SyntheticMarketConfig() if config is None else config
    if not isinstance(cfg, SyntheticMarketConfig):
        raise ValueError("config must be a SyntheticMarketConfig instance or None.")

    n_assets = len(_ALL_ASSET_NAMES) if cfg.include_unfunded_overlay else _N_FUNDED
    funded_mask = np.array([idx < _N_FUNDED for idx in range(n_assets)], dtype=np.bool_)
    funded_mask.setflags(write=False)

    loadings_k = _FACTOR_LOADINGS[:n_assets]
    spec_vols_k = _SPECIFIC_VOLS[:n_assets]
    drift_k = _DAILY_DRIFT[:n_assets]
    true_cov = np.asarray((loadings_k * (_FACTOR_VOLS**2)) @ loadings_k.T + np.diag(spec_vols_k**2), dtype=np.float64)

    rng = np.random.default_rng(cfg.seed)
    total_obs = cfg.n_periods * cfg.days_per_period
    z_factors = _sample_shocks(rng, (total_obs, _N_FACTORS), cfg.student_df)
    z_specific = _sample_shocks(rng, (total_obs, n_assets), cfg.student_df)
    x_daily = np.maximum(
        drift_k[None, :] + (z_factors * _FACTOR_VOLS[None, :]) @ loadings_k.T + z_specific * spec_vols_k[None, :],
        _RET_FLOOR,
    )

    w_target, w_close, w_daily, period_starts, period_ends = _simulate_targets_and_drift(cfg, x_daily, funded_mask, rng)

    x_effective = x_daily.copy()
    x_lagged = np.vstack([np.zeros((1, len(_STALE_COLS))), x_daily[:-1, _STALE_COLS]])
    x_effective[:, _STALE_COLS] = (1.0 - cfg.stale_fraction) * x_daily[:, _STALE_COLS] + cfg.stale_fraction * x_lagged

    basis_factors = z_factors[:, :_N_BASIS]
    basis_std = basis_factors / np.maximum(np.std(basis_factors, axis=0, keepdims=True), _STD_FLOOR)
    basis_sigma = (cfg.basis_tracking_noise_bps * _BPS_SCALE) / float(np.sqrt(_N_BASIS))
    basis_parts = [
        basis_std[int(s) : int(e)] @ rng.normal(0.0, basis_sigma, size=_N_BASIS)
        for s, e in zip(period_starts, period_ends, strict=True)
    ]

    idio_noise = _sample_shocks(rng, (total_obs,), cfg.student_df) * (cfg.idiosyncratic_noise_bps * _BPS_SCALE)
    jump_hits = rng.random(size=total_obs) < cfg.outlier_prob
    jump_signs = rng.choice(np.array([-1.0, 1.0]), size=total_obs)
    jump_magnitudes = rng.uniform(_OUTLIER_MAGNITUDE_LOW, _OUTLIER_MAGNITUDE_HIGH, size=total_obs)
    jumps = jump_hits * jump_signs * jump_magnitudes * (cfg.outlier_scale_bps * _BPS_SCALE)

    y_daily = np.asarray(
        np.sum(w_daily * x_effective, axis=1) + np.concatenate(basis_parts) + idio_noise + jumps,
        dtype=np.float64,
    )
    constraints = _build_structural_constraints(funded_mask, cfg.max_equity_weight, cfg.max_overlay_weight)
    return SyntheticFundDataset(
        config=cfg,
        asset_names=_ALL_ASSET_NAMES[:n_assets],
        funded_mask=funded_mask,
        X_daily=_t._as_readonly(x_daily),
        y_daily=_t._as_readonly(y_daily),
        w_target_periods=_t._as_readonly(w_target),
        w_true_periods=_t._as_readonly(w_close),
        w_true_daily=_t._as_readonly(w_daily),
        period_starts=period_starts,
        period_ends=period_ends,
        eval_start_period=cfg.warmup_periods,
        regime_shift_period=cfg.regime_shift_period,
        true_covariance=_t._as_readonly(true_cov),
        condition_number=float(np.linalg.cond(true_cov)),
        constraints=constraints,
    )


def evaluate_weight_recovery(estimated_weights: _t.FloatArray, true_weights: _t.FloatArray) -> WeightRecoveryMetrics:
    """Compute MAE, RMSE, max absolute error, and L1 turnover recovery in percentage points."""
    est = _t._require_matrix(estimated_weights, "estimated_weights")
    tru = _t._require_matrix(true_weights, "true_weights")
    if est.shape != tru.shape:
        raise ValueError(f"estimated_weights shape {est.shape} must match true_weights shape {tru.shape}.")
    err_pp = (est - tru) * _PCT_SCALE
    est_turnover = float(np.mean(np.sum(np.abs(np.diff(est, axis=0)), axis=1)) * _PCT_SCALE) if len(est) > 1 else 0.0
    true_turnover = float(np.mean(np.sum(np.abs(np.diff(tru, axis=0)), axis=1)) * _PCT_SCALE) if len(tru) > 1 else 0.0
    return WeightRecoveryMetrics(
        mae_pp=float(np.mean(np.abs(err_pp))),
        rmse_pp=float(np.sqrt(np.mean(err_pp**2))),
        max_abs_error_pp=float(np.max(np.abs(err_pp))),
        estimated_turnover_pp=est_turnover,
        true_turnover_pp=true_turnover,
    )
