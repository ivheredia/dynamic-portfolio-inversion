"""Fixed-regularization causal multi-period rolling portfolio weight inversion core."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np

from portfolio_inversion import diagnostics as _diag
from portfolio_inversion import huber_socp as _hs
from portfolio_inversion import qp_solvers as _qp
from portfolio_inversion import regularization as _reg
from portfolio_inversion import types as _t
from portfolio_inversion.window import invert_window

_DEFAULT_STEP_DAYS: Final[int] = 21
_PCT_SCALE: Final[float] = 100.0
_P95_QUANTILE: Final[float] = 95.0
_EMPTY_SPEC: Final[_t.RollingStepSpec] = _t.RollingStepSpec()

type _PeriodBounds = Sequence[int] | _t.IntArray | None


@dataclass(frozen=True, slots=True)
class _PeriodGrid:
    period_starts: _t.IntArray
    period_ends: _t.IntArray
    track_start_period: int
    eval_start_period: int


@dataclass(frozen=True, slots=True)
class _ValidatedRollingInputs:
    x_arr: _t.FloatArray
    y_arr: _t.FloatArray
    constraints: _t.LinearConstraints
    grid: _PeriodGrid
    win_days: int
    blk_days: int
    hl_days: float | None
    lam1: float
    keep_kish: bool
    scale: float


@dataclass(frozen=True, slots=True)
class _WarmStartOutput:
    w_prev: _t.FloatArray | None
    base_delta_pct: float | None
    top_delta_pct: float | None


@dataclass(frozen=True, slots=True)
class _StepStats:
    solve_ms: float
    primal_violation: float
    prior_tensions: dict[str, float]


def _pick[T](val: T | None, default: T) -> T:
    return default if val is None else val


def _resolve_period_grid(
    *,
    total_obs: int,
    step_days: int | None,
    period_ends: _PeriodBounds,
    period_starts: _PeriodBounds,
    eval_start_period: int,
    track_start_period: int | None,
) -> _PeriodGrid:
    if (step_days is not None and period_ends is not None) or (period_ends is None and period_starts is not None):
        raise ValueError("Pass step_days alone, or period_ends (with optional period_starts), not both.")
    if period_ends is None:
        eff_step = _DEFAULT_STEP_DAYS if step_days is None else _t._require_int(step_days, "step_days", 1)
        n_periods = total_obs // eff_step
        if n_periods < 1:
            raise ValueError(
                f"Observation count ({total_obs}) must contain at least one step_days ({eff_step}) period."
            )
        ends = np.arange(1, n_periods + 1, dtype=np.int64) * eff_step
        starts = ends - eff_step
    else:
        ends = _t._require_int_vector(np.asarray(period_ends), "period_ends", min_value=1)
        if int(ends[-1]) > total_obs or np.any(np.diff(ends) <= 0):
            raise ValueError("period_ends must be strictly increasing within (0, T].")
        raw_starts = (
            np.concatenate([np.zeros(1, dtype=np.int64), ends[:-1]])
            if period_starts is None
            else np.asarray(period_starts)
        )
        starts, ends = _t._require_period_bounds(raw_starts, ends, len(ends))
        if np.any(starts[1:] < ends[:-1]):
            raise ValueError("period_starts must satisfy end_{m-1} <= start_m.")
    eval_idx = _t._require_int(eval_start_period, "eval_start_period", 0)
    track_idx = eval_idx if track_start_period is None else _t._require_int(track_start_period, "track_start_period", 0)
    if eval_idx >= len(ends) or track_idx > eval_idx:
        raise ValueError("Require 0 <= track_start_period <= eval_start_period < total periods.")
    return _PeriodGrid(
        period_starts=starts,
        period_ends=ends,
        track_start_period=track_idx,
        eval_start_period=eval_idx,
    )


def _validate_rolling_inputs(
    X: _t.FloatArray,
    y: _t.FloatArray,
    constraints: _t.LinearConstraints,
    *,
    step_days: int | None,
    period_ends: _PeriodBounds,
    period_starts: _PeriodBounds,
    eval_start_period: int,
    track_start_period: int | None,
    window_days: int,
    halflife_days: float | None,
    block_days: int,
    l1_turnover: float,
    preserve_unblocked_kish: bool,
    step_adapter: _t.StepAdapter | None,
    on_infeasible: _t.InfeasiblePolicy,
    return_scale: float,
) -> _ValidatedRollingInputs:
    if not isinstance(constraints, _t.LinearConstraints):
        raise ValueError("constraints must be a LinearConstraints instance.")
    if on_infeasible not in _t.VALID_INFEASIBLE_POLICIES or (step_adapter is not None and not callable(step_adapter)):
        raise ValueError("Invalid on_infeasible policy or non-callable step_adapter.")
    x_arr = _t._require_matrix(X, "X", cols=constraints.n_assets)
    total_obs = int(x_arr.shape[0])
    y_arr = _t._require_vector(y, "y", total_obs)
    scale = _t._require_scalar(return_scale, "return_scale", 0.0, strict=True)
    win_days = _t._require_int(window_days, "window_days", 1)
    blk_days = _t._require_int(block_days, "block_days", 1)
    hl_days = _t._opt_scalar(halflife_days, "halflife_days", strict=True)
    lam1 = _t._require_scalar(l1_turnover, "l1_turnover", 0.0)
    keep_kish = _t._require_bool(preserve_unblocked_kish, "preserve_unblocked_kish")
    grid = _resolve_period_grid(
        total_obs=total_obs,
        step_days=step_days,
        period_ends=period_ends,
        period_starts=period_starts,
        eval_start_period=eval_start_period,
        track_start_period=track_start_period,
    )
    return _ValidatedRollingInputs(
        x_arr=x_arr,
        y_arr=y_arr,
        constraints=constraints,
        grid=grid,
        win_days=win_days,
        blk_days=blk_days,
        hl_days=hl_days,
        lam1=lam1,
        keep_kish=keep_kish,
        scale=scale,
    )


def _run_causal_warm_start(
    *,
    x_arr: _t.FloatArray,
    y_arr: _t.FloatArray,
    constraints: _t.LinearConstraints,
    warm_start_constraints: _t.LinearConstraints | None,
    w_init: _t.FloatArray | None,
    warm_start_days: int | None,
    warm_start_end: int | None,
    warm_start_ridge: float,
    default_end: int,
    max_end: int,
    loss: _t.WindowLossName,
    solver: _t.QpSolverName,
    need_w_prev: bool,
    delta_pct: float | None,
    return_scale: float,
) -> _WarmStartOutput:
    top_delta = _t._opt_scalar(delta_pct, "delta_pct", strict=True)
    ridge_val = _t._require_scalar(warm_start_ridge, "warm_start_ridge", 0.0)
    if loss not in ("l2", "huber") or (loss == "l2" and top_delta is not None):
        raise ValueError("delta_pct is only supported when loss='huber'." if loss == "l2" else "Invalid loss.")
    if solver not in _t.VALID_QP_SOLVERS or (loss == "huber" and solver != "clarabel"):
        raise ValueError(f"Unsupported solver={solver!r} for loss={loss!r}.")
    n_assets = constraints.n_assets
    ws_days = None if warm_start_days is None else _t._require_int(warm_start_days, "warm_start_days", 0)
    ws_end = default_end if warm_start_end is None else _t._require_int(warm_start_end, "warm_start_end", 0)
    if ws_end > max_end:
        raise ValueError(f"warm_start_end ({ws_end}) must be <= first tracked period_end ({max_end}).")
    if warm_start_constraints is not None and (
        not isinstance(warm_start_constraints, _t.LinearConstraints) or warm_start_constraints.n_assets != n_assets
    ):
        raise ValueError("warm_start_constraints must be a LinearConstraints instance matching n_assets.")
    ws_start = 0 if ws_days is None else max(0, ws_end - ws_days)
    x_ws = x_arr[ws_start:ws_end]
    y_ws = y_arr[ws_start:ws_end]
    w_prev = _t._require_vector(w_init, "w_init", n_assets, copy=True) if w_init is not None else None
    if w_init is None and ws_end > ws_start and need_w_prev:
        p_ws, q_ws = _reg.build_qp_matrices(x_ws, y_ws, gamma_prior=ridge_val, return_scale=return_scale)
        w_prev = _qp.solve_qp(p_ws, q_ws, _pick(warm_start_constraints, constraints), solver=solver)
    if loss == "huber" and top_delta is None and ws_end > ws_start:
        assert w_prev is not None
        base_delta = float(_hs.resolve_huber_delta(x_ws, y_ws, w_prev, None, return_scale=return_scale)[0])
        return _WarmStartOutput(w_prev=w_prev, base_delta_pct=base_delta, top_delta_pct=top_delta)
    return _WarmStartOutput(w_prev=w_prev, base_delta_pct=None, top_delta_pct=top_delta)


def _adapt_rolling_step(
    *,
    step_adapter: _t.StepAdapter | None,
    x_arr: _t.FloatArray,
    y_arr: _t.FloatArray,
    w_prev: _t.FloatArray | None,
    weights_history: Sequence[_t.FloatArray],
    step_index: int,
    period_start: int,
    period_end: int,
    top_delta_pct: float | None,
    base_delta_pct: float | None,
    context_delta_pct: float | None,
    block_days: int,
) -> tuple[_t.RollingStepSpec, float | _t.FloatArray | None]:
    spec = _EMPTY_SPEC
    if step_adapter is not None:
        ctx = _t.RollingStepContext(
            step_index=step_index,
            period_start=period_start,
            period_end=period_end,
            X_history=_t._as_readonly(x_arr[:period_end]),
            y_history=_t._as_readonly(y_arr[:period_end]),
            w_prev=w_prev,
            weights_history=tuple(weights_history),
            resolved_huber_delta_pct=context_delta_pct,
        )
        spec = step_adapter(ctx)
        if not isinstance(spec, _t.RollingStepSpec):
            raise ValueError("step_adapter must return a RollingStepSpec instance.")
    auto_delta = None if (block_days > 1 or spec.recompute_auto_huber_delta) else base_delta_pct
    default_delta = top_delta_pct if top_delta_pct is not None else auto_delta
    resolved_step_delta = _pick(spec.delta_pct, default_delta)
    return spec, resolved_step_delta


def _build_rolling_result(
    *,
    x_arr: _t.FloatArray,
    y_arr: _t.FloatArray,
    grid: _PeriodGrid,
    tracked_weights: Sequence[_t.FloatArray],
    tracked_stats: Sequence[_StepStats],
    infeasible_periods: int,
) -> _t.RollingResult:
    eval_offset = grid.eval_start_period - grid.track_start_period
    eval_starts = grid.period_starts[grid.eval_start_period :]
    eval_ends = grid.period_ends[grid.eval_start_period :]
    w_all = np.vstack(tracked_weights)
    w_eval = w_all[eval_offset:]
    eval_stats = tracked_stats[eval_offset:]
    n_assets = int(w_all.shape[1])

    in_sample_y = np.concatenate([y_arr[s:e] for s, e in zip(eval_starts, eval_ends, strict=True)])
    in_sample_y_hat = np.concatenate([x_arr[s:e] @ w for s, e, w in zip(eval_starts, eval_ends, w_eval, strict=True)])
    in_sample_diag = _diag.compute_residual_diagnostics(in_sample_y, in_sample_y_hat, n_features=n_assets)

    if len(w_eval) > 1:
        oos_indices = np.concatenate(
            [np.arange(s, e, dtype=np.int64) for s, e in zip(eval_starts[1:], eval_ends[1:], strict=True)]
        )
        oos_y_hat = np.concatenate(
            [x_arr[s:e] @ w for s, e, w in zip(eval_starts[1:], eval_ends[1:], w_eval[:-1], strict=True)]
        )
        oos_y = y_arr[oos_indices]
        oos_diag = _diag.compute_residual_diagnostics(oos_y, oos_y_hat, n_features=n_assets)
        turnover_pp = float(np.mean(np.sum(np.abs(np.diff(w_eval, axis=0)), axis=1)) * _PCT_SCALE)
    else:
        oos_indices = np.empty(0, dtype=np.int64)
        oos_y = np.empty(0, dtype=np.float64)
        oos_y_hat = np.empty(0, dtype=np.float64)
        oos_diag = None
        turnover_pp = 0.0

    solve_ms_arr = np.asarray([stat.solve_ms for stat in eval_stats], dtype=np.float64)
    p95_solve_ms = float(np.percentile(solve_ms_arr, _P95_QUANTILE))
    return _t.RollingResult(
        period_starts=eval_starts,
        period_ends=eval_ends,
        weights=w_eval,
        all_period_starts=grid.period_starts[grid.track_start_period :],
        all_period_ends=grid.period_ends[grid.track_start_period :],
        all_weights=w_all,
        mean_l1_turnover_pp=turnover_pp,
        in_sample_y=in_sample_y,
        in_sample_y_hat=in_sample_y_hat,
        in_sample_diagnostics=in_sample_diag,
        oos_indices=oos_indices,
        oos_y=oos_y,
        oos_y_hat=oos_y_hat,
        oos_diagnostics=oos_diag,
        solve_ms_per_period=solve_ms_arr,
        median_solve_ms=float(np.median(solve_ms_arr)),
        p95_solve_ms=p95_solve_ms,
        max_primal_violation=max(stat.primal_violation for stat in eval_stats),
        infeasible_periods=infeasible_periods,
        prior_tensions_per_period=tuple(stat.prior_tensions for stat in eval_stats),
    )


def _execute_rolling_fixed(
    inp: _ValidatedRollingInputs,
    *,
    loss: _t.WindowLossName,
    lam_turn: float,
    penalty_metric: _t.PenaltyMetric,
    penalty_blend_eta: float | None,
    delta_pct: float | None,
    gaussian_priors: Sequence[_t.GaussianLinearPrior],
    conic_constraints: Sequence[_t.ConicRiskConstraint],
    step_adapter: _t.StepAdapter | None,
    warm_start_days: int | None,
    warm_start_ridge: float,
    warm_start_end: int | None,
    warm_start_constraints: _t.LinearConstraints | None,
    w_init: _t.FloatArray | None,
    gamma_prior: float,
    w_prior: _t.FloatArray | None,
    turn_diag_weights: _t.FloatArray | None,
    on_infeasible: _t.InfeasiblePolicy,
    solver: _t.QpSolverName,
) -> _t.RollingResult:
    grid = inp.grid
    warm_out = _run_causal_warm_start(
        x_arr=inp.x_arr,
        y_arr=inp.y_arr,
        constraints=inp.constraints,
        warm_start_constraints=warm_start_constraints,
        w_init=w_init,
        warm_start_days=warm_start_days,
        warm_start_end=warm_start_end,
        warm_start_ridge=warm_start_ridge,
        default_end=int(grid.period_starts[grid.track_start_period]),
        max_end=int(grid.period_ends[grid.track_start_period]),
        loss=loss,
        solver=solver,
        need_w_prev=lam_turn > 0.0 or inp.lam1 > 0.0 or loss == "huber" or step_adapter is not None,
        delta_pct=delta_pct,
        return_scale=inp.scale,
    )

    w_prev = warm_out.w_prev
    context_delta = _pick(warm_out.top_delta_pct, warm_out.base_delta_pct) if loss == "huber" else None
    infeasible_count = 0
    tracked_weights: list[_t.FloatArray] = []
    tracked_stats: list[_StepStats] = []

    for period_idx in range(grid.track_start_period, len(grid.period_ends)):
        period_start = int(grid.period_starts[period_idx])
        period_end = int(grid.period_ends[period_idx])
        win_start = max(0, period_end - inp.win_days)
        x_win = inp.x_arr[win_start:period_end]
        y_win = inp.y_arr[win_start:period_end]
        sw_1d = _reg.compute_sample_weights(len(x_win), inp.hl_days)
        eff_n = _reg.compute_kish_effective_sample_size(sw_1d, len(x_win)) if inp.keep_kish else None
        x_fit, y_fit, sw_fit = (
            (x_win, y_win, sw_1d)
            if inp.blk_days == 1
            else _diag.build_multiday_block_samples(x_win, y_win, inp.blk_days, sample_w=sw_1d)
        )
        spec, step_delta = _adapt_rolling_step(
            step_adapter=step_adapter,
            x_arr=inp.x_arr,
            y_arr=inp.y_arr,
            w_prev=w_prev,
            weights_history=tracked_weights,
            step_index=period_idx,
            period_start=period_start,
            period_end=period_end,
            top_delta_pct=warm_out.top_delta_pct,
            base_delta_pct=warm_out.base_delta_pct,
            context_delta_pct=context_delta,
            block_days=inp.blk_days,
        )
        x_step = _pick(spec.X_fit, x_fit)
        y_step = _pick(spec.y_fit, y_fit)
        step_constraints = _pick(spec.constraints, inp.constraints)
        default_sw = sw_fit if len(x_step) == len(sw_fit) else _reg.compute_sample_weights(len(x_step), inp.hl_days)
        default_eff_n = eff_n if spec.X_fit is None else None
        try:
            win_res = invert_window(
                x_step,
                y_step,
                step_constraints,
                loss=loss,
                w_prev=w_prev,
                lam_turn=_pick(spec.lam_turn, lam_turn),
                penalty_metric=penalty_metric,
                penalty_blend_eta=_pick(spec.penalty_blend_eta, penalty_blend_eta),
                delta_pct=step_delta,
                gaussian_priors=_pick(spec.gaussian_priors, gaussian_priors),
                conic_constraints=_pick(spec.conic_constraints, conic_constraints),
                sample_w=_pick(spec.sample_w, default_sw),
                turn_diag_weights=_pick(spec.turn_diag_weights, turn_diag_weights),
                gamma_prior=_pick(spec.gamma_prior, gamma_prior),
                w_prior=_pick(spec.w_prior, w_prior),
                l1_turnover=inp.lam1,
                effective_sample_size=_pick(spec.effective_sample_size, default_eff_n),
                solver=solver,
                return_scale=inp.scale,
            )
            w_hat = win_res.weights
            step_stat = _StepStats(
                solve_ms=win_res.solve_ms,
                primal_violation=win_res.primal_violation,
                prior_tensions=win_res.prior_tensions,
            )
        except RuntimeError:
            if on_infeasible != "carry_forward" or w_prev is None:
                raise
            infeasible_count += 1
            w_hat = w_prev.copy()
            step_stat = _StepStats(
                solve_ms=0.0,
                primal_violation=step_constraints.max_violation(w_prev),
                prior_tensions={},
            )
        w_prev = w_hat
        tracked_weights.append(_t._as_readonly(w_hat.copy()))
        tracked_stats.append(step_stat)

    return _build_rolling_result(
        x_arr=inp.x_arr,
        y_arr=inp.y_arr,
        grid=grid,
        tracked_weights=tracked_weights,
        tracked_stats=tracked_stats,
        infeasible_periods=infeasible_count,
    )


def _invert_rolling_fixed(
    X: _t.FloatArray,
    y: _t.FloatArray,
    constraints: _t.LinearConstraints,
    *,
    step_days: int | None = None,
    period_ends: _PeriodBounds = None,
    period_starts: _PeriodBounds = None,
    eval_start_period: int = 0,
    window_days: int = 126,
    halflife_days: float | None = 35.0,
    block_days: int = 1,
    loss: _t.WindowLossName = "huber",
    lam_turn: float = 0.0,
    penalty_metric: _t.PenaltyMetric = "cov_blend",
    penalty_blend_eta: float | None = None,
    delta_pct: float | None = None,
    gaussian_priors: Sequence[_t.GaussianLinearPrior] = (),
    conic_constraints: Sequence[_t.ConicRiskConstraint] = (),
    step_adapter: _t.StepAdapter | None = None,
    warm_start_days: int | None = 252,
    warm_start_ridge: float = 0.01,
    warm_start_end: int | None = None,
    warm_start_constraints: _t.LinearConstraints | None = None,
    w_init: _t.FloatArray | None = None,
    track_start_period: int | None = None,
    gamma_prior: float = 0.0,
    w_prior: _t.FloatArray | None = None,
    l1_turnover: float = 0.0,
    turn_diag_weights: _t.FloatArray | None = None,
    preserve_unblocked_kish: bool = True,
    on_infeasible: _t.InfeasiblePolicy = "raise",
    solver: _t.QpSolverName = "clarabel",
    return_scale: float = 100.0,
) -> _t.RollingResult:
    lam = _t._require_scalar(lam_turn, "lam_turn", 0.0)
    inp = _validate_rolling_inputs(
        X,
        y,
        constraints,
        step_days=step_days,
        period_ends=period_ends,
        period_starts=period_starts,
        eval_start_period=eval_start_period,
        track_start_period=track_start_period,
        window_days=window_days,
        halflife_days=halflife_days,
        block_days=block_days,
        l1_turnover=l1_turnover,
        preserve_unblocked_kish=preserve_unblocked_kish,
        step_adapter=step_adapter,
        on_infeasible=on_infeasible,
        return_scale=return_scale,
    )
    return _execute_rolling_fixed(
        inp,
        loss=loss,
        lam_turn=lam,
        penalty_metric=penalty_metric,
        penalty_blend_eta=penalty_blend_eta,
        delta_pct=delta_pct,
        gaussian_priors=gaussian_priors,
        conic_constraints=conic_constraints,
        step_adapter=step_adapter,
        warm_start_days=warm_start_days,
        warm_start_ridge=warm_start_ridge,
        warm_start_end=warm_start_end,
        warm_start_constraints=warm_start_constraints,
        w_init=w_init,
        gamma_prior=gamma_prior,
        w_prior=w_prior,
        turn_diag_weights=turn_diag_weights,
        on_infeasible=on_infeasible,
        solver=solver,
    )
