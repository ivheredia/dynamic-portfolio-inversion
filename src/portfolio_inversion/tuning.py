"""Causal walk-forward OOS-CV regularization tuning, rolling MAD scale estimation, and LM-HAC step adaptation."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np

from portfolio_inversion import _rolling_core as _rc
from portfolio_inversion import diagnostics as _diag
from portfolio_inversion import huber_socp as _hs
from portfolio_inversion import types as _t

_DEFAULT_LAM_GRID: Final[tuple[float, ...]] = (0.35, 0.65, 1.05)
_DEFAULT_ETA_GRID: Final[tuple[float, ...]] = (0.04, 0.12, 0.25)
_MIN_CV_OOS_PERIODS: Final[int] = 2
_BREAK_COOLDOWN_STEPS: Final[int] = 2
_RESIDUAL_SCALE_FLOOR: Final[float] = 1e-6
_PCT_RESIDUAL_SCALE_FLOOR: Final[float] = 1e-4

DynamicPriorBuilder = Callable[[_t.RollingStepContext, float, bool], Sequence[_t.GaussianLinearPrior]]


def _validate_grid(
    grid: Sequence[float],
    name: str,
    *,
    low: float,
    high: float | None = None,
) -> tuple[float, ...]:
    seq = _t._require_seq(grid, name)
    if len(seq) == 0:
        raise ValueError(f"{name} must be a non-empty sequence.")
    return tuple(_t._require_scalar(val, name, low, high) for val in seq)


def _require_open_unit_alpha(val: float, name: str) -> float:
    scalar = _t._require_scalar(val, name, 0.0, strict=True)
    if scalar >= 1.0:
        raise ValueError(f"{name} must satisfy 0.0 < {name} < 1.0.")
    return scalar


@dataclass(frozen=True, slots=True)
class RegularizationTuningResult:
    """Walk-forward out-of-sample regularization selection result."""

    lam_turn: float
    penalty_blend_eta: float
    best_oos_loss: float
    n_candidates: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "lam_turn", _t._require_scalar(self.lam_turn, "lam_turn", 0.0))
        object.__setattr__(
            self,
            "penalty_blend_eta",
            _t._require_scalar(self.penalty_blend_eta, "penalty_blend_eta", 0.0, 1.0),
        )
        object.__setattr__(self, "best_oos_loss", _t._require_scalar(self.best_oos_loss, "best_oos_loss", 0.0))
        object.__setattr__(self, "n_candidates", _t._require_int(self.n_candidates, "n_candidates", 1))


@dataclass(frozen=True, slots=True)
class DynamicAdaptationConfig:
    """Causal walk-forward OOS-CV and LM-HAC break-gating configuration for ``build_dynamic_step_adapter``."""

    window_days: int = 126
    halflife_days: float | None = 35.0
    warm_start_days: int = 84
    block_days: int = 2
    cv_recalibration_stride: int = 6
    cv_lookback_periods: int = 12
    min_cv_train_periods: int = 4
    lam_grid: tuple[float, ...] = _DEFAULT_LAM_GRID
    eta_grid: tuple[float, ...] = _DEFAULT_ETA_GRID
    enable_break_gate: bool = True
    break_window_days: int = 42
    break_alpha: float = 0.005
    break_min_l1_shift: float = 0.14
    break_lam_factor: float = 0.30
    fast_break_alpha: float = 0.02

    def __post_init__(self) -> None:
        object.__setattr__(self, "window_days", _t._require_int(self.window_days, "window_days", 1))
        object.__setattr__(self, "halflife_days", _t._opt_scalar(self.halflife_days, "halflife_days", strict=True))
        object.__setattr__(self, "warm_start_days", _t._require_int(self.warm_start_days, "warm_start_days", 0))
        object.__setattr__(self, "block_days", _t._require_int(self.block_days, "block_days", 1))
        object.__setattr__(
            self,
            "cv_recalibration_stride",
            _t._require_int(self.cv_recalibration_stride, "cv_recalibration_stride", 1),
        )
        object.__setattr__(
            self,
            "cv_lookback_periods",
            _t._require_int(self.cv_lookback_periods, "cv_lookback_periods", 1),
        )
        object.__setattr__(
            self,
            "min_cv_train_periods",
            _t._require_int(self.min_cv_train_periods, "min_cv_train_periods", 1),
        )
        object.__setattr__(self, "lam_grid", _validate_grid(self.lam_grid, "lam_grid", low=0.0))
        object.__setattr__(self, "eta_grid", _validate_grid(self.eta_grid, "eta_grid", low=0.0, high=1.0))
        object.__setattr__(self, "enable_break_gate", _t._require_bool(self.enable_break_gate, "enable_break_gate"))
        object.__setattr__(self, "break_window_days", _t._require_int(self.break_window_days, "break_window_days", 1))
        object.__setattr__(self, "break_alpha", _require_open_unit_alpha(self.break_alpha, "break_alpha"))
        object.__setattr__(
            self,
            "break_min_l1_shift",
            _t._require_scalar(self.break_min_l1_shift, "break_min_l1_shift", 0.0),
        )
        object.__setattr__(
            self,
            "break_lam_factor",
            _t._require_scalar(self.break_lam_factor, "break_lam_factor", 0.0, 1.0),
        )
        object.__setattr__(
            self,
            "fast_break_alpha",
            _require_open_unit_alpha(self.fast_break_alpha, "fast_break_alpha"),
        )


@dataclass(slots=True)
class _DynamicAdapterState:
    steps_since_cv: int
    current_lam: float
    current_eta: float
    last_break_step: int | None = None
    last_seen_step: int | None = None


def estimate_rolling_residual_scale(
    X_win: _t.FloatArray,
    y_win: _t.FloatArray,
    w_ref: _t.FloatArray,
    *,
    block_days: int = 1,
    floor: float = _RESIDUAL_SCALE_FLOOR,
) -> float:
    """Estimate normal-consistent daily decimal residual scale via MAD on 1-day or k-day block residuals."""
    x_arr = _t._require_matrix(X_win, "X_win")
    y_arr = _t._require_vector(y_win, "y_win", int(x_arr.shape[0]))
    w_arr = _t._require_vector(w_ref, "w_ref", int(x_arr.shape[1]))
    blk_days = _t._require_int(block_days, "block_days", 1)
    min_scale = _t._require_scalar(floor, "floor", 0.0, strict=True)
    x_fit, y_fit = (
        (x_arr, y_arr) if blk_days == 1 else _diag.build_multiday_block_samples(x_arr, y_arr, block_days=blk_days)[:2]
    )
    residuals = y_fit - x_fit @ w_arr
    mad = float(np.median(np.abs(residuals - float(np.median(residuals)))))
    scaled_mad = _hs.NORMAL_CONSISTENT_MAD_FACTOR * mad
    return float(max(scaled_mad, min_scale))


def _huber_oos_loss(residuals: _t.FloatArray, delta: float) -> float:
    abs_res = np.abs(residuals)
    point_loss = np.where(abs_res <= delta, 0.5 * (abs_res**2), delta * (abs_res - 0.5 * delta))
    return float(np.mean(point_loss))


def select_regularization_oos_cv(
    X: _t.FloatArray,
    y: _t.FloatArray,
    constraints: _t.LinearConstraints,
    *,
    step_days: int | None = None,
    period_ends: Sequence[int] | _t.IntArray | None = None,
    period_starts: Sequence[int] | _t.IntArray | None = None,
    lam_grid: Sequence[float] = _DEFAULT_LAM_GRID,
    eta_grid: Sequence[float] = _DEFAULT_ETA_GRID,
    window_days: int = 126,
    halflife_days: float | None = 35.0,
    warm_start_days: int = 84,
    block_days: int = 2,
    min_train_periods: int = 4,
    return_scale: float = 100.0,
) -> RegularizationTuningResult:
    """Select ``(lam_turn, penalty_blend_eta)`` via causal 1-step-ahead walk-forward Huber OOS cross-validation."""
    if not isinstance(constraints, _t.LinearConstraints):
        raise ValueError("constraints must be a LinearConstraints instance.")
    x_arr = _t._require_matrix(X, "X", cols=constraints.n_assets)
    total_obs = int(x_arr.shape[0])
    y_arr = _t._require_vector(y, "y", total_obs)
    win_days = _t._require_int(window_days, "window_days", 1)
    hl_days = _t._opt_scalar(halflife_days, "halflife_days", strict=True)
    ws_days = _t._require_int(warm_start_days, "warm_start_days", 0)
    blk_days = _t._require_int(block_days, "block_days", 1)
    min_train = _t._require_int(min_train_periods, "min_train_periods", 1)
    scale = _t._require_scalar(return_scale, "return_scale", 0.0, strict=True)
    lam_tuple = _validate_grid(lam_grid, "lam_grid", low=0.0)
    eta_tuple = _validate_grid(eta_grid, "eta_grid", low=0.0, high=1.0)
    grid = _rc._resolve_period_grid(
        total_obs=total_obs,
        step_days=step_days,
        period_ends=period_ends,
        period_starts=period_starts,
        eval_start_period=0,
        track_start_period=0,
    )
    n_candidates = len(lam_tuple) * len(eta_tuple)
    mid_lam_idx = len(lam_tuple) // 2
    mid_eta_idx = len(eta_tuple) // 2
    mid_lam = lam_tuple[mid_lam_idx]
    mid_eta = eta_tuple[mid_eta_idx]
    if len(grid.period_ends) < min_train + _MIN_CV_OOS_PERIODS:
        return RegularizationTuningResult(
            lam_turn=mid_lam,
            penalty_blend_eta=mid_eta,
            best_oos_loss=0.0,
            n_candidates=n_candidates,
        )

    candidate_residuals: list[tuple[float, float, _t.FloatArray]] = []
    for lam_val in lam_tuple:
        for eta_val in eta_tuple:
            roll_res = _rc._invert_rolling_fixed(
                x_arr,
                y_arr,
                constraints,
                period_starts=grid.period_starts,
                period_ends=grid.period_ends,
                eval_start_period=min_train,
                window_days=win_days,
                halflife_days=hl_days,
                warm_start_days=ws_days,
                loss="l2",
                lam_turn=lam_val,
                penalty_metric="cov_blend",
                penalty_blend_eta=eta_val,
                block_days=blk_days,
                return_scale=scale,
            )
            candidate_residuals.append((lam_val, eta_val, roll_res.oos_y - roll_res.oos_y_hat))

    mid_res = candidate_residuals[mid_lam_idx * len(eta_tuple) + mid_eta_idx][2]
    mid_mad = float(np.median(np.abs(mid_res - float(np.median(mid_res)))))
    common_delta = max(
        _hs.HUBER_GAUSSIAN_95_EFFICIENCY_K * _hs.NORMAL_CONSISTENT_MAD_FACTOR * mid_mad,
        _PCT_RESIDUAL_SCALE_FLOOR / scale,
    )
    best_lam = mid_lam
    best_eta = mid_eta
    best_loss = _huber_oos_loss(mid_res, common_delta)
    for lam_val, eta_val, res_vec in candidate_residuals:
        cand_loss = _huber_oos_loss(res_vec, common_delta)
        if cand_loss < best_loss:
            best_loss = cand_loss
            best_lam = lam_val
            best_eta = eta_val

    return RegularizationTuningResult(
        lam_turn=best_lam,
        penalty_blend_eta=best_eta,
        best_oos_loss=best_loss,
        n_candidates=n_candidates,
    )


def _detect_shift_break(
    x_slice: _t.FloatArray,
    y_slice: _t.FloatArray,
    w_prev: _t.FloatArray,
    *,
    alpha: float,
    min_l1_shift: float,
) -> bool:
    residuals = y_slice - x_slice @ w_prev
    brk = _diag.test_lm_hac_structural_break(x_slice, residuals, alpha=alpha)
    return bool(brk.detected and float(np.sum(np.abs(brk.estimated_shift))) >= min_l1_shift)


def _recalibrate_cv_if_due(
    state: _DynamicAdapterState,
    ctx: _t.RollingStepContext,
    constraints: _t.LinearConstraints,
    *,
    starts: _t.IntArray,
    ends: _t.IntArray,
    cfg: DynamicAdaptationConfig,
    return_scale: float,
) -> None:
    if state.steps_since_cv < cfg.cv_recalibration_stride:
        return
    completed_count = int(np.count_nonzero(ends <= ctx.period_start))
    if completed_count < cfg.min_cv_train_periods + _MIN_CV_OOS_PERIODS:
        return
    state.steps_since_cv = 0
    start_p = max(0, completed_count - cfg.cv_lookback_periods)
    history_pad = max(cfg.window_days, cfg.warm_start_days)
    day0 = max(0, int(starts[start_p]) - history_pad)
    day1 = int(ends[completed_count - 1])
    cv_res = select_regularization_oos_cv(
        ctx.X_history[day0:day1],
        ctx.y_history[day0:day1],
        constraints,
        period_starts=starts[start_p:completed_count] - day0,
        period_ends=ends[start_p:completed_count] - day0,
        lam_grid=cfg.lam_grid,
        eta_grid=cfg.eta_grid,
        window_days=cfg.window_days,
        halflife_days=cfg.halflife_days,
        warm_start_days=cfg.warm_start_days,
        block_days=cfg.block_days,
        min_train_periods=cfg.min_cv_train_periods,
        return_scale=return_scale,
    )
    state.current_lam = cv_res.lam_turn
    state.current_eta = cv_res.penalty_blend_eta


def _evaluate_break_gate(
    state: _DynamicAdapterState,
    ctx: _t.RollingStepContext,
    *,
    cfg: DynamicAdaptationConfig,
) -> tuple[float, bool]:
    if not cfg.enable_break_gate or ctx.w_prev is None:
        return state.current_lam, False
    lam_step = state.current_lam
    if ctx.period_end >= cfg.break_window_days and _detect_shift_break(
        ctx.X_history[ctx.period_end - cfg.break_window_days : ctx.period_end],
        ctx.y_history[ctx.period_end - cfg.break_window_days : ctx.period_end],
        ctx.w_prev,
        alpha=cfg.break_alpha,
        min_l1_shift=cfg.break_min_l1_shift,
    ):
        lam_step = cfg.break_lam_factor * state.current_lam
        state.last_break_step = ctx.step_index
    fast_jump = _detect_shift_break(
        ctx.X_history[ctx.period_start : ctx.period_end],
        ctx.y_history[ctx.period_start : ctx.period_end],
        ctx.w_prev,
        alpha=cfg.fast_break_alpha,
        min_l1_shift=cfg.break_min_l1_shift,
    )
    recent_break = (
        state.last_break_step is not None and 0 <= (ctx.step_index - state.last_break_step) <= _BREAK_COOLDOWN_STEPS
    )
    return lam_step, bool(recent_break or fast_jump)


def build_dynamic_step_adapter(
    constraints: _t.LinearConstraints,
    *,
    period_starts: Sequence[int] | _t.IntArray,
    period_ends: Sequence[int] | _t.IntArray,
    config: DynamicAdaptationConfig | None = None,
    prior_builder: DynamicPriorBuilder | None = None,
    return_scale: float = 100.0,
) -> _t.StepAdapter:
    """Build a strictly causal ``StepAdapter`` combining walk-forward OOS-CV, LM-HAC break gating, and rolling MAD."""
    if not isinstance(constraints, _t.LinearConstraints):
        raise ValueError("constraints must be a LinearConstraints instance.")
    ends = _t._require_int_vector(np.asarray(period_ends), "period_ends", min_value=1)
    starts, ends = _t._require_period_bounds(np.asarray(period_starts), ends, len(ends))
    if np.any(np.diff(ends) <= 0) or np.any(starts[1:] < ends[:-1]):
        raise ValueError("period_starts and period_ends must form a non-overlapping increasing schedule.")
    if config is not None and not isinstance(config, DynamicAdaptationConfig):
        raise ValueError("config must be a DynamicAdaptationConfig instance or None.")
    if prior_builder is not None and not callable(prior_builder):
        raise ValueError("prior_builder must be callable or None.")
    scale = _t._require_scalar(return_scale, "return_scale", 0.0, strict=True)
    scale_floor = _PCT_RESIDUAL_SCALE_FLOOR / scale

    cfg = DynamicAdaptationConfig() if config is None else config
    mid_lam = cfg.lam_grid[len(cfg.lam_grid) // 2]
    mid_eta = cfg.eta_grid[len(cfg.eta_grid) // 2]
    state = _DynamicAdapterState(
        steps_since_cv=cfg.cv_recalibration_stride,
        current_lam=mid_lam,
        current_eta=mid_eta,
    )

    def _adapter(ctx: _t.RollingStepContext) -> _t.RollingStepSpec:
        if len(ctx.weights_history) == 0 or (
            state.last_seen_step is not None and ctx.step_index <= state.last_seen_step
        ):
            state.steps_since_cv = cfg.cv_recalibration_stride
            state.current_lam = mid_lam
            state.current_eta = mid_eta
            state.last_break_step = None
        state.last_seen_step = ctx.step_index
        _recalibrate_cv_if_due(state, ctx, constraints, starts=starts, ends=ends, cfg=cfg, return_scale=scale)
        state.steps_since_cv += 1
        lam_step, is_break_regime = _evaluate_break_gate(state, ctx, cfg=cfg)
        priors: tuple[_t.GaussianLinearPrior, ...] | None = None
        if prior_builder is not None:
            if ctx.w_prev is None:
                priors = ()
            else:
                win_start = max(0, ctx.period_end - cfg.window_days)
                sig_eps_t = estimate_rolling_residual_scale(
                    ctx.X_history[win_start : ctx.period_end],
                    ctx.y_history[win_start : ctx.period_end],
                    ctx.w_prev,
                    block_days=cfg.block_days,
                    floor=scale_floor,
                )
                priors = tuple(prior_builder(ctx, sig_eps_t, is_break_regime))
        return _t.RollingStepSpec(
            lam_turn=lam_step,
            penalty_blend_eta=state.current_eta,
            recompute_auto_huber_delta=True,
            gaussian_priors=priors,
        )

    return _adapter
