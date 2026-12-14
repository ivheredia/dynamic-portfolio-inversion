"""Unified single-window convex portfolio weight inversion facade."""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np

from portfolio_inversion import huber_socp as _hs
from portfolio_inversion import qp_solvers as _qp
from portfolio_inversion import regularization as _reg
from portfolio_inversion import types as _t


def _validate_window_options(
    loss: _t.WindowLossName,
    solver: _t.QpSolverName,
    *,
    lam1: float,
    w_prev: _t.FloatArray | None,
    both_sw: bool,
    has_conic: bool,
    has_quad_extra: bool,
    has_delta_pct: bool,
) -> None:
    if loss not in ("l2", "huber"):
        raise ValueError(f"loss must be 'l2' or 'huber', got {loss!r}.")
    if loss == "l2" and has_delta_pct:
        raise ValueError("delta_pct is only supported when loss='huber'.")
    if solver not in _t.VALID_QP_SOLVERS:
        raise ValueError(f"Unsupported solver '{solver}'; choose from {_t.VALID_QP_SOLVERS}.")
    if both_sw:
        raise ValueError("Pass either explicit sample_w or halflife_days, not both.")
    if (loss == "huber" and solver != "clarabel") or (has_conic and solver == "osqp"):
        raise ValueError(f"Unsupported solver={solver!r} for loss={loss!r} / conic_constraints (osqp lacks SOCP).")
    if lam1 > 0.0 and (loss != "l2" or has_conic or solver != "clarabel" or has_quad_extra or w_prev is None):
        raise ValueError("l1_turnover > 0 requires w_prev, loss='l2', solver='clarabel', and no conic/extra terms.")


def invert_window(
    X_win: _t.FloatArray,
    y_win: _t.FloatArray,
    constraints: _t.LinearConstraints,
    *,
    halflife_days: float | None = None,
    loss: _t.WindowLossName = "huber",
    w_prev: _t.FloatArray | None = None,
    lam_turn: float = 0.0,
    penalty_metric: _t.PenaltyMetric = "cov_blend",
    penalty_blend_eta: float | None = None,
    delta_pct: float | _t.FloatArray | Sequence[float] | None = None,
    gaussian_priors: Sequence[_t.GaussianLinearPrior] = (),
    conic_constraints: Sequence[_t.ConicRiskConstraint] = (),
    sample_w: _t.FloatArray | None = None,
    penalty_sample_w: _t.FloatArray | None = None,
    turn_diag_weights: _t.FloatArray | None = None,
    gamma_prior: float = 0.0,
    w_prior: _t.FloatArray | None = None,
    l1_turnover: float = 0.0,
    effective_sample_size: float | None = None,
    solver: _t.QpSolverName = "clarabel",
    return_scale: float = 100.0,
) -> _t.WindowResult:
    """Invert aggregate portfolio returns over a single observation window under convex constraints."""
    if not isinstance(constraints, _t.LinearConstraints):
        raise ValueError("constraints must be a LinearConstraints instance.")
    if penalty_metric not in _t.VALID_PENALTY_METRICS:
        raise ValueError(f"penalty_metric must be in {_t.VALID_PENALTY_METRICS}.")
    k = constraints.n_assets
    x_arr = _t._require_matrix(X_win, "X_win", cols=k)
    w_len = int(x_arr.shape[0])
    y_arr = _t._require_vector(y_win, "y_win", w_len)
    scale = _t._require_scalar(return_scale, "return_scale", 0.0, strict=True)
    lam = _t._require_scalar(lam_turn, "lam_turn", 0.0)
    lam1 = _t._require_scalar(l1_turnover, "l1_turnover", 0.0)
    gam = _t._require_scalar(gamma_prior, "gamma_prior", 0.0)
    quad_extra = (
        lam > 0.0
        or bool(gaussian_priors)
        or any(v is not None for v in (penalty_blend_eta, penalty_sample_w, turn_diag_weights))
    )
    _validate_window_options(
        loss,
        solver,
        lam1=lam1,
        w_prev=w_prev,
        both_sw=sample_w is not None and halflife_days is not None,
        has_conic=bool(conic_constraints),
        has_quad_extra=quad_extra,
        has_delta_pct=delta_pct is not None,
    )
    eff_sw = (
        _reg._normalize_sample_weights(sample_w, w_len, "sample_w")
        if sample_w is not None
        else (_reg.compute_sample_weights(w_len, halflife_days=halflife_days) if halflife_days is not None else None)
    )
    eff_n = (
        _reg.compute_kish_effective_sample_size(eff_sw, w_len)
        if effective_sample_size is None
        else _t._require_scalar(effective_sample_size, "effective_sample_size", 0.0, strict=True)
    )
    t0, resolved_delta, conic_diag = time.perf_counter(), None, None
    if loss == "l2" and lam1 > 0.0:
        assert w_prev is not None
        w_sol = _qp.solve_l1_turnover_clarabel(
            x_arr,
            y_arr,
            constraints,
            w_prev,
            lam1,
            sample_w=eff_sw,
            gamma_prior=gam,
            w_prior=w_prior,
            return_scale=scale,
        )
    elif loss == "l2":
        def_sig = _hs._resolve_prior_default_sig_eps(
            x_arr,
            y_arr,
            constraints,
            sample_w=eff_sw,
            priors=gaussian_priors,
            return_scale=scale,
        )
        p_mat, q_vec = _reg.build_qp_matrices(
            x_arr,
            y_arr,
            sample_w=eff_sw,
            w_prev=w_prev,
            lam_turn=lam,
            gamma_prior=gam,
            w_prior=w_prior,
            penalty_metric=penalty_metric,
            penalty_blend_eta=penalty_blend_eta,
            penalty_sample_w=penalty_sample_w,
            turn_diag_weights=turn_diag_weights,
            gaussian_priors=gaussian_priors,
            default_sig_eps=def_sig,
            effective_sample_size=effective_sample_size,
            return_scale=scale,
        )
        socp_map = {
            "clarabel": _hs.solve_socp_clarabel,
            "cvxopt": _hs.solve_socp_cvxopt,
            "scipy_slsqp": _hs.solve_socp_scipy_reference,
        }
        w_sol, conic_diag = (
            (_qp.solve_qp(p_mat, q_vec, constraints, solver=solver), None)
            if not conic_constraints
            else socp_map[solver](p_mat, q_vec, constraints, conic_constraints, return_scale=scale)
        )
    else:
        w_init = np.full(k, 1.0 / k) if w_prev is None else _t._require_vector(w_prev, "w_prev", k)
        eff_delta = _hs.resolve_huber_delta(x_arr, y_arr, w_init, delta_pct, return_scale=scale)
        resolved_delta = float(np.median(eff_delta)) if eff_delta.shape[0] > 1 else float(eff_delta[0])
        w_sol, raw_diag = _hs.solve_huber_socp_clarabel(
            x_arr,
            y_arr,
            constraints,
            w_prev,
            lam,
            conic_constraints=conic_constraints,
            delta_pct=eff_delta,
            sample_w=eff_sw,
            gamma_prior=gam,
            w_prior=w_prior,
            penalty_metric=penalty_metric,
            penalty_blend_eta=penalty_blend_eta,
            penalty_sample_w=penalty_sample_w,
            turn_diag_weights=turn_diag_weights,
            gaussian_priors=gaussian_priors,
            effective_sample_size=effective_sample_size,
            return_scale=scale,
        )
        conic_diag = raw_diag if conic_constraints else None
    status = conic_diag.status if isinstance(conic_diag, _t.ConicDiagnostics) else "Solved"
    return _t.WindowResult(
        weights=w_sol,
        status=status,
        solve_ms=float((time.perf_counter() - t0) * 1e3),
        primal_violation=constraints.max_violation(w_sol),
        effective_sample_size=eff_n,
        prior_tensions=_reg.compute_gaussian_prior_tensions(w_sol, gaussian_priors),
        resolved_huber_delta_pct=resolved_delta,
        conic_diagnostics=conic_diag,
    )
