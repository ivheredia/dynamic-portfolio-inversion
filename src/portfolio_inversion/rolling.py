"""Causal multi-period rolling portfolio weight inversion engine."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np

from portfolio_inversion import diagnostics as _d
from portfolio_inversion import huber_socp as _h
from portfolio_inversion import qp_solvers as _q
from portfolio_inversion import regularization as _r
from portfolio_inversion import types as _t
from portfolio_inversion.window import invert_window

_DEFAULT_STEP_DAYS: Final[int] = 21
_PCT_SCALE, _P95_QUANTILE, _EMPTY_SPEC, _rb = 100.0, 95.0, _t.RollingStepSpec(), _t._require_bool
_ri, _rs, _os, _blk = _t._require_int, _t._require_scalar, _t._opt_scalar, _d.build_multiday_block_samples
type _FA = _t.FloatArray
type _LC = _t.LinearConstraints
type _Grid = tuple[_t.IntArray, _t.IntArray, int, int]
type _StepStat = tuple[float, float, dict[str, float]]
type _WsB = tuple[int | None, int | None, float, int, int]
type _WsO = tuple[str, _t.QpSolverName, bool, float | None, float]
type _WsOut = tuple[_FA | None, float | None, float | None]
type _SCfg = tuple[int, int, int, float | None, float | None, float | None, int]
type _SOut = tuple[_t.RollingStepSpec, float | _FA | None]


type _PBounds = Sequence[int] | _t.IntArray | None


def _pick[T](val: T | None, default: T) -> T:
    return default if val is None else val


def _grid(t: int, s: int | None, pe: _PBounds, ps: _PBounds, ev: int, tr: int | None) -> _Grid:
    if (s is not None and pe is not None) or (pe is None and ps is not None):
        raise ValueError("Pass step_days alone, or period_ends (with optional period_starts), not both.")
    if pe is None:
        eff_s = _DEFAULT_STEP_DAYS if s is None else _ri(s, "step_days", 1)
        if (m_cnt := t // eff_s) < 1:
            raise ValueError(f"Observation count ({t}) must contain at least one step_days ({eff_s}) period.")
        starts = (ends := np.arange(1, m_cnt + 1, dtype=np.int64) * eff_s) - eff_s
    else:
        ends = _t._require_int_vector(np.asarray(pe), "period_ends", min_value=1)
        if int(ends[-1]) > t or np.any(np.diff(ends) <= 0):
            raise ValueError("period_ends must be strictly increasing within (0, T].")
        raw_s = np.concatenate([np.zeros(1, dtype=np.int64), ends[:-1]]) if ps is None else np.asarray(ps)
        starts, ends = _t._require_period_bounds(raw_s, ends, len(ends))
        if np.any(starts[1:] < ends[:-1]):
            raise ValueError("period_starts must satisfy end_{m-1} <= start_m.")
    ev_i, tr_i = (e0 := _ri(ev, "eval_start_period", 0)), (e0 if tr is None else _ri(tr, "track_start_period", 0))
    if ev_i >= len(ends) or tr_i > ev_i:
        raise ValueError("Require 0 <= track_start_period <= eval_start_period < total periods.")
    return starts, ends, tr_i, ev_i


def _warm_start(x: _FA, y: _FA, c: _LC, wc: _LC | None, wi: _FA | None, wb: _WsB, wo: _WsO) -> _WsOut:
    (raw_days, raw_end, raw_ridge, def_end, max_end), (loss, sv, need_prev, raw_d, sc) = wb, wo
    d_pct, rg = _os(raw_d, "delta_pct", strict=True), _rs(raw_ridge, "warm_start_ridge", 0.0)
    if loss not in ("l2", "huber") or (loss == "l2" and d_pct is not None):
        raise ValueError("delta_pct is only supported when loss='huber'." if loss == "l2" else "Invalid loss.")
    if sv not in _t.VALID_QP_SOLVERS or (loss == "huber" and sv != "clarabel"):
        raise ValueError(f"Unsupported solver={sv!r} for loss={loss!r}.")
    k, ws_days = c.n_assets, (None if raw_days is None else _ri(raw_days, "warm_start_days", 0))
    if (ws_end := def_end if raw_end is None else _ri(raw_end, "warm_start_end", 0)) > max_end:
        raise ValueError(f"warm_start_end ({ws_end}) must be <= first tracked period_end ({max_end}).")
    if wc is not None and (not isinstance(wc, _t.LinearConstraints) or wc.n_assets != k):
        raise ValueError("warm_start_constraints must be a LinearConstraints instance matching n_assets.")
    xw, yw = x[(ws_s := 0 if ws_days is None else max(0, ws_end - ws_days)) : ws_end], y[ws_s:ws_end]
    w_prev = _t._require_vector(wi, "w_init", k, copy=True) if wi is not None else None
    if wi is None and ws_end > ws_s and need_prev:
        w_prev = _q.solve_qp(*_r.build_qp_matrices(xw, yw, gamma_prior=rg, return_scale=sc), _pick(wc, c), solver=sv)
    if loss == "huber" and d_pct is None and ws_end > ws_s:
        assert w_prev is not None
        return w_prev, float(_h.resolve_huber_delta(xw, yw, w_prev, None, return_scale=sc)[0]), d_pct
    return w_prev, None, d_pct


def _adapt(fn: _t.StepAdapter | None, x: _FA, y: _FA, wp: _FA | None, hs: Sequence[_FA], cfg: _SCfg) -> _SOut:
    m, s, e, top_d, base_d, cd, blk_d = cfg
    spec, auto_d = _EMPTY_SPEC, (top_d if top_d is not None else (None if blk_d > 1 else base_d))
    if fn is not None:
        ctx = _t.RollingStepContext(m, s, e, _t._as_readonly(x[:e]), _t._as_readonly(y[:e]), wp, tuple(hs), cd)
        if not isinstance(spec := fn(ctx), _t.RollingStepSpec):
            raise ValueError("step_adapter must return a RollingStepSpec instance.")
    return spec, _pick(spec.delta_pct, None if spec.recompute_auto_huber_delta else auto_d)


def _build_result(x: _FA, y: _FA, grid: _Grid, ws: Sequence[_FA], st: Sequence[_StepStat], ic: int) -> _t.RollingResult:
    starts, ends, tr_i, ev_i = grid
    ev_s, ev_e, w_ev, ev_st = starts[ev_i:], ends[ev_i:], (w_all := np.vstack(ws))[ev_i - tr_i :], st[ev_i - tr_i :]
    k, in_y = int(w_all.shape[1]), np.concatenate([y[s:e] for s, e in zip(ev_s, ev_e, strict=True)])
    in_yh = np.concatenate([x[s:e] @ w for s, e, w in zip(ev_s, ev_e, w_ev, strict=True)])
    if len(w_ev) > 1:
        oos_idx = np.concatenate([np.arange(s, e, dtype=np.int64) for s, e in zip(ev_s[1:], ev_e[1:], strict=True)])
        oos_yh = np.concatenate([x[s:e] @ w for s, e, w in zip(ev_s[1:], ev_e[1:], w_ev[:-1], strict=True)])
        oos_y, oos_diag = y[oos_idx], _d.compute_residual_diagnostics(y[oos_idx], oos_yh, n_features=k)
        turn_pp = float(np.mean(np.sum(np.abs(np.diff(w_ev, axis=0)), axis=1)) * _PCT_SCALE)
    else:
        oos_idx, oos_y, oos_yh, oos_diag, turn_pp = np.empty(0, dtype=np.int64), np.empty(0), np.empty(0), None, 0.0
    p95 = float(np.percentile(ms := np.asarray([s[0] for s in ev_st], dtype=np.float64), _P95_QUANTILE))
    mid = (in_y, in_yh, _d.compute_residual_diagnostics(in_y, in_yh, n_features=k), oos_idx, oos_y, oos_yh, oos_diag)
    tail = (ms, float(np.median(ms)), p95, max(s[1] for s in ev_st), ic, tuple(s[2] for s in ev_st))
    return _t.RollingResult(ev_s, ev_e, w_ev, starts[tr_i:], ends[tr_i:], w_all, turn_pp, *mid, *tail)


def invert_rolling(
    X: _t.FloatArray,
    y: _t.FloatArray,
    constraints: _t.LinearConstraints,
    *,
    step_days: int | None = None,
    period_ends: _PBounds = None,
    period_starts: _PBounds = None,
    eval_start_period: int = 0,
    track_start_period: int | None = None,
    window_days: int = 126,
    halflife_days: float | None = 35.0,
    warm_start_days: int | None = 252,
    warm_start_end: int | None = None,
    warm_start_ridge: float = 0.01,
    warm_start_constraints: _t.LinearConstraints | None = None,
    w_init: _t.FloatArray | None = None,
    block_days: int = 1,
    preserve_unblocked_kish: bool = False,
    loss: _t.WindowLossName = "huber",
    solver: _t.QpSolverName = "clarabel",
    lam_turn: float = 0.0,
    l1_turnover: float = 0.0,
    delta_pct: float | None = None,
    gamma_prior: float = 0.0,
    w_prior: _t.FloatArray | None = None,
    penalty_metric: _t.PenaltyMetric = "cov_blend",
    penalty_blend_eta: float | None = None,
    turn_diag_weights: _t.FloatArray | None = None,
    gaussian_priors: Sequence[_t.GaussianLinearPrior] = (),
    conic_constraints: Sequence[_t.ConicRiskConstraint] = (),
    step_adapter: _t.StepAdapter | None = None,
    on_infeasible: _t.InfeasiblePolicy = "raise",
    return_scale: float = 100.0,
) -> _t.RollingResult:
    """Invert aggregate portfolio returns causally across rolling multi-period windows."""
    if not isinstance(constraints, _t.LinearConstraints):
        raise ValueError("constraints must be a LinearConstraints instance.")
    if on_infeasible not in _t.VALID_INFEASIBLE_POLICIES or (step_adapter is not None and not callable(step_adapter)):
        raise ValueError("Invalid on_infeasible policy or non-callable step_adapter.")
    t_obs = int((x_arr := _t._require_matrix(X, "X", cols=constraints.n_assets)).shape[0])
    y_arr, scale = _t._require_vector(y, "y", t_obs), _rs(return_scale, "return_scale", 0.0, strict=True)
    win_d, blk_d = _ri(window_days, "window_days", 1), _ri(block_days, "block_days", 1)
    hl_d, lam = _os(halflife_days, "halflife_days", strict=True), _rs(lam_turn, "lam_turn", 0.0)
    lam1, keep_k = _rs(l1_turnover, "l1_turnover", 0.0), _rb(preserve_unblocked_kish, "preserve_unblocked_kish")
    s_a, e_a, tr_i, ev_i = _grid(t_obs, step_days, period_ends, period_starts, eval_start_period, track_start_period)
    wb: _WsB = (warm_start_days, warm_start_end, warm_start_ridge, int(s_a[tr_i]), int(e_a[tr_i]))
    wo: _WsO = (loss, solver, lam > 0.0 or lam1 > 0.0 or loss == "huber", delta_pct, scale)
    w_prev, base_d, top_d = _warm_start(x_arr, y_arr, constraints, warm_start_constraints, w_init, wb, wo)
    ctx_d, inf_cnt, ws, stats = (_pick(top_d, base_d) if loss == "huber" else None), 0, list[_FA](), list[_StepStat]()
    for m in range(tr_i, len(e_a)):
        x_w, y_w = x_arr[(w_s := max(0, (e_m := int(e_a[m])) - win_d)) : e_m], y_arr[w_s:e_m]
        sw_1d = _r.compute_sample_weights(len(x_w), hl_d)
        eff_n = _r.compute_kish_effective_sample_size(sw_1d, len(x_w)) if keep_k else None
        x_f, y_f, sw_f = (x_w, y_w, sw_1d) if blk_d == 1 else _blk(x_w, y_w, blk_d, sample_w=sw_1d)
        spec, d_s = _adapt(step_adapter, x_arr, y_arr, w_prev, ws, (m, int(s_a[m]), e_m, top_d, base_d, ctx_d, blk_d))
        x_s, y_s, step_cons = _pick(spec.X_fit, x_f), _pick(spec.y_fit, y_f), _pick(spec.constraints, constraints)
        sw_def = sw_f if len(x_s) == len(sw_f) else _r.compute_sample_weights(len(x_s), hl_d)
        try:
            wr = invert_window(
                x_s,
                y_s,
                step_cons,
                loss=loss,
                solver=solver,
                w_prev=w_prev,
                lam_turn=_pick(spec.lam_turn, lam),
                l1_turnover=lam1,
                delta_pct=d_s,
                sample_w=_pick(spec.sample_w, sw_def),
                gamma_prior=_pick(spec.gamma_prior, gamma_prior),
                w_prior=_pick(spec.w_prior, w_prior),
                penalty_metric=penalty_metric,
                penalty_blend_eta=penalty_blend_eta,
                turn_diag_weights=_pick(spec.turn_diag_weights, turn_diag_weights),
                gaussian_priors=_pick(spec.gaussian_priors, gaussian_priors),
                conic_constraints=_pick(spec.conic_constraints, conic_constraints),
                effective_sample_size=_pick(spec.effective_sample_size, eff_n),
                return_scale=scale,
            )
            w_hat, step_stat = wr.weights, (wr.solve_ms, wr.primal_violation, wr.prior_tensions)
        except RuntimeError:
            if on_infeasible != "carry_forward" or w_prev is None:
                raise
            inf_cnt += 1
            w_hat, step_stat = w_prev.copy(), (0.0, step_cons.max_violation(w_prev), {})
        ws.append(_t._as_readonly((w_prev := w_hat).copy()))
        stats.append(step_stat)
    return _build_result(x_arr, y_arr, (s_a, e_a, tr_i, ev_i), ws, stats, inf_cnt)
