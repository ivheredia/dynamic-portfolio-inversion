"""Auto-MAD Huber epigraph solvers and hard/soft-slack second-order cone risk solvers."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import clarabel
import numpy as np
from scipy import sparse as _sp
from scipy.optimize import linprog, minimize

from portfolio_inversion import qp_solvers as _qp
from portfolio_inversion import regularization as _reg
from portfolio_inversion import types as _t

HUBER_GAUSSIAN_95_EFFICIENCY_K: Final[float] = 1.345
NORMAL_CONSISTENT_MAD_FACTOR: Final[float] = 1.4826
_HUBER_FLOOR: Final[float] = 1e-4
_RIDGE_EPS: Final[float] = 1e-12
_CONIC_TOL: Final[float] = 1e-10
_HUBER_SOCP_TOL: Final[float] = 1e-9
_ALMOST_FEAS_TOL: Final[float] = 1e-6
_BIND_DUAL_TOL: Final[float] = 1e-6
_BIND_PRIM_TOL: Final[float] = 1e-5
_CVXOPT_TOLS: Final[tuple[float, float, float]] = (1e-10, 1e-8, 1e-7)
_SCIPY_TOLS: Final[tuple[float, float, float]] = (1e-12, 1e-10, 1e-8)
_SCIPY_MAXITER: Final[int] = 1000
_SCIPY_FEAS_GUARD: Final[float] = 1e-4
_SMOOTH_EPS: Final[float] = 1e-16
_SLACK_PAD: Final[float] = 0.5
_HUBER_EPIGRAPH_BLOCKS: Final[int] = 3
_PRIOR_REF_RIDGE_GAMMA: Final[float] = 1e-4
_PRIOR_PCT_SIG_EPS_FLOOR: Final[float] = 1e-4


def _resolve_prior_default_sig_eps(
    x_arr: _t.FloatArray,
    y_arr: _t.FloatArray,
    constraints: _t.LinearConstraints,
    *,
    sample_w: _t.FloatArray | None,
    priors: Sequence[_t.GaussianLinearPrior],
    return_scale: float,
) -> float | None:
    for prior in _t._require_seq(priors, "gaussian_priors"):
        if not isinstance(prior, _t.GaussianLinearPrior):
            raise ValueError("gaussian_priors must contain GaussianLinearPrior instances.")
    if not any(p.sig_eps is None for p in priors):
        return None
    p_ref, q_ref = _reg.build_qp_matrices(
        x_arr,
        y_arr,
        sample_w=sample_w,
        gamma_prior=_PRIOR_REF_RIDGE_GAMMA,
        return_scale=return_scale,
    )
    w_ref = _qp.solve_qp_clarabel(p_ref, q_ref, constraints)
    res = y_arr - x_arr @ w_ref
    mad = float(np.median(np.abs(res - float(np.median(res)))))
    return float(max(NORMAL_CONSISTENT_MAD_FACTOR * mad, _PRIOR_PCT_SIG_EPS_FLOOR / return_scale))


@dataclass(frozen=True, slots=True)
class _PreparedSocpProblem:
    p_sym: _t.FloatArray
    q_arr: _t.FloatArray
    scale: float
    soft_map: dict[int, int]
    p_full: _t.FloatArray
    q_full: _t.FloatArray
    g_lin: _t.FloatArray
    h_lin: _t.FloatArray
    soc_mats: list[_t.FloatArray]
    soc_rhs: list[_t.FloatArray]
    soc_dims: list[int]


def resolve_huber_delta(
    X_win: _t.FloatArray,
    y_win: _t.FloatArray,
    w_init: _t.FloatArray,
    delta_pct: float | _t.FloatArray | Sequence[float] | None = None,
    *,
    return_scale: float = 100.0,
) -> _t.FloatArray:
    """Resolve positive per-observation Huber thresholds in percentage units (Auto-MAD when ``None``)."""
    x_arr = _t._require_matrix(X_win, "X_win")
    w_len, k_assets = x_arr.shape
    y_arr = _t._require_vector(y_win, "y_win", w_len)
    w_arr = _t._require_vector(w_init, "w_init", k_assets)
    scale = _t._require_scalar(return_scale, "return_scale", 0.0, strict=True)
    if delta_pct is None:
        res_pct = (y_arr - x_arr @ w_arr) * scale
        mad = float(np.median(np.abs(res_pct - float(np.median(res_pct)))))
        return np.full(
            w_len, float(max(HUBER_GAUSSIAN_95_EFFICIENCY_K * (NORMAL_CONSISTENT_MAD_FACTOR * mad), _HUBER_FLOOR))
        )
    if isinstance(delta_pct, (bool, np.bool_)):
        raise ValueError("delta_pct must be a positive real scalar or 1D array, not bool.")
    raw = np.asarray(delta_pct)
    if isinstance(delta_pct, (int, float, np.integer, np.floating)) or raw.ndim == 0:
        val = float(delta_pct) if isinstance(delta_pct, (int, float, np.integer, np.floating)) else float(raw)
        return np.full(w_len, _t._require_scalar(val, "delta_pct", 0.0, strict=True))
    return _t._require_vector(raw, "delta_pct", w_len, pos=True, copy=True)


def _validate_cones(cones: Sequence[_t.ConicRiskConstraint], n_assets: int) -> dict[int, int]:
    for cone in cones:
        if not isinstance(cone, _t.ConicRiskConstraint) or cone.L_factor.shape[1] != n_assets:
            raise ValueError(f"Invalid ConicRiskConstraint or L_factor column count != {n_assets}.")
    return {idx: pos for pos, idx in enumerate(i for i, c in enumerate(cones) if c.soft_slack_penalty is not None)}


def _build_soc_blocks(
    *,
    cones: Sequence[_t.ConicRiskConstraint],
    soft_map: dict[int, int],
    k: int,
    s_off: int,
    n_vars: int,
    scale: float,
) -> tuple[list[_t.FloatArray], list[_t.FloatArray], list[int]]:
    mats: list[_t.FloatArray] = []
    rhs_list: list[_t.FloatArray] = []
    dims: list[int] = []
    for c_idx, cone in enumerate(cones):
        l_s = cone.L_factor * scale
        cap_s = float(cone.sigma_cap) * scale
        a_top = np.zeros((1, n_vars))
        if c_idx in soft_map:
            a_top[0, s_off + soft_map[c_idx]] = -1.0
        mats.append(np.vstack([a_top, np.hstack([-l_s, np.zeros((l_s.shape[0], n_vars - k))])]))
        rhs_list.append(
            np.concatenate([[cap_s], np.zeros(l_s.shape[0]) if cone.w_center is None else -(l_s @ cone.w_center)])
        )
        dims.append(1 + l_s.shape[0])
    return mats, rhs_list, dims


def _prepare_socp_problem(
    P: _t.FloatArray,
    q: _t.FloatArray,
    cons: _t.LinearConstraints,
    cones: Sequence[_t.ConicRiskConstraint],
    return_scale: float,
) -> _PreparedSocpProblem:
    p_sym, q_arr = _qp._validate_qp_inputs(P, q, cons)
    scale = _t._require_scalar(return_scale, "return_scale", 0.0, strict=True)
    soft_map = _validate_cones(cones, len(q_arr))
    k = len(q_arr)
    n_soft = len(soft_map)
    n_in = len(cons.h_ineq)
    p_full = np.zeros((k + n_soft, k + n_soft))
    q_full = np.zeros(k + n_soft)
    p_full[:k, :k] = p_sym
    q_full[:k] = q_arr
    for c_idx, s_idx in soft_map.items():
        slack_pen = float(cones[c_idx].soft_slack_penalty or 0.0)
        p_full[k + s_idx, k + s_idx] = slack_pen
        q_full[k + s_idx] = slack_pen
    g_p = ([np.hstack([cons.G_ineq, np.zeros((n_in, n_soft))])] if n_in else []) + (
        [np.hstack([np.zeros((n_soft, k)), -np.eye(n_soft)])] if n_soft else []
    )
    h_p = ([cons.h_ineq] if n_in else []) + ([np.zeros(n_soft)] if n_soft else [])
    g_lin = np.vstack(g_p) if g_p else np.zeros((0, k + n_soft))
    h_lin = np.concatenate(h_p) if h_p else np.zeros(0)
    soc_mats, soc_rhs, soc_dims = _build_soc_blocks(
        cones=cones,
        soft_map=soft_map,
        k=k,
        s_off=k,
        n_vars=k + n_soft,
        scale=scale,
    )
    return _PreparedSocpProblem(
        p_sym=p_sym,
        q_arr=q_arr,
        scale=scale,
        soft_map=soft_map,
        p_full=p_full,
        q_full=q_full,
        g_lin=g_lin,
        h_lin=h_lin,
        soc_mats=soc_mats,
        soc_rhs=soc_rhs,
        soc_dims=soc_dims,
    )


def _eff_cone_viol(
    w: _t.FloatArray,
    slacks: _t.FloatArray,
    cones: Sequence[_t.ConicRiskConstraint],
    soft_map: dict[int, int],
    scale: float,
) -> float:
    return max(
        (
            max(
                0.0,
                c.risk_value(w)
                - (c.sigma_cap + (max(0.0, float(slacks[soft_map[i]])) / scale if i in soft_map else 0.0)),
            )
            for i, c in enumerate(cones)
        ),
        default=0.0,
    )


def _primal_socp_diag(
    w_sol: _t.FloatArray,
    slacks: _t.FloatArray,
    cones: Sequence[_t.ConicRiskConstraint],
    t0: float,
    comp_res: float = 0.0,
) -> tuple[_t.FloatArray, _t.ConicDiagnostics]:
    bind_cnt = sum(int(c.risk_value(w_sol) >= c.sigma_cap - _BIND_PRIM_TOL) for c in cones)
    max_viol = float(max((c.violation(w_sol) for c in cones), default=0.0))
    max_slk = float(np.max(np.maximum(0.0, slacks))) if len(slacks) else 0.0
    diag = _t.ConicDiagnostics(
        status="Solved",
        solve_ms=float((time.perf_counter() - t0) * 1e3),
        max_cone_violation=max_viol,
        max_slack_pct=max_slk,
        binding_count=bind_cnt,
        dual_z_norm=0.0,
        complementarity_residual=comp_res,
    )
    return w_sol, diag


def _solve_clarabel_socp(
    *,
    p_sp: _sp.csc_matrix,
    q_full: _t.FloatArray,
    a_blocks: list[_sp.csc_matrix],
    b_blocks: list[_t.FloatArray],
    cones_cl: list[object],
    soc_dims: list[int],
    cons: _t.LinearConstraints,
    cones: Sequence[_t.ConicRiskConstraint],
    soft_map: dict[int, int],
    k: int,
    s_off: int,
    lin_rows: int,
    scale: float,
    tol: float,
    t0: float,
    label: str,
) -> tuple[_t.FloatArray, _t.ConicDiagnostics]:
    solver = clarabel.DefaultSolver(
        P=p_sp,
        q=q_full,
        A=_sp.vstack(a_blocks, format="csc"),
        b=np.concatenate(b_blocks),
        cones=cones_cl,
        settings=_qp._clarabel_settings(tol),
    )
    res = solver.solve()
    elapsed_ms = float((time.perf_counter() - t0) * 1e3)
    status_str = str(res.status)
    if status_str not in ("Solved", "AlmostSolved"):
        raise RuntimeError(f"Clarabel {label} failed with status: {status_str}")
    x_sol = np.asarray(res.x, dtype=np.float64).ravel()
    w_sol = np.asarray(x_sol[:k], dtype=np.float64)
    slacks = x_sol[s_off : s_off + len(soft_map)] if soft_map else np.zeros(0)
    eff_v = _eff_cone_viol(w_sol, slacks, cones, soft_map, scale)
    if status_str == "AlmostSolved" and (cons.max_violation(w_sol) > _ALMOST_FEAS_TOL or eff_v > _ALMOST_FEAS_TOL):
        raise RuntimeError(f"Clarabel {label} AlmostSolved exceeded feasibility tolerance ({eff_v:.2e}).")
    s_all = np.asarray(res.s, dtype=np.float64).ravel()
    z_all = np.asarray(res.z, dtype=np.float64).ravel()
    off = lin_rows
    comp_res = 0.0
    dual_sq = 0.0
    bind_cnt = 0
    for dim_c, cone in zip(soc_dims, cones, strict=True):
        s_b = s_all[off : off + dim_c]
        z_b = z_all[off : off + dim_c]
        off += dim_c
        comp_res = max(comp_res, float(abs(np.dot(s_b, z_b))))
        dual_sq += float(np.dot(z_b, z_b))
        bind_cnt += int(
            float(z_b[0]) > _BIND_DUAL_TOL
            or (
                cone.soft_slack_penalty is None and abs(float(s_b[0]) - float(np.linalg.norm(s_b[1:]))) < _BIND_PRIM_TOL
            )
        )
    max_viol = float(max((c.violation(w_sol) for c in cones), default=0.0))
    max_slk = float(np.max(np.maximum(0.0, slacks))) if len(slacks) else 0.0
    diag = _t.ConicDiagnostics(
        status=status_str,
        solve_ms=elapsed_ms,
        max_cone_violation=max_viol,
        max_slack_pct=max_slk,
        binding_count=bind_cnt,
        dual_z_norm=float(np.sqrt(dual_sq)),
        complementarity_residual=comp_res,
    )
    return w_sol, diag


def solve_socp_clarabel(
    P: _t.FloatArray,
    q: _t.FloatArray,
    constraints: _t.LinearConstraints,
    conic_constraints: Sequence[_t.ConicRiskConstraint] = (),
    *,
    return_scale: float = 100.0,
) -> tuple[_t.FloatArray, _t.ConicDiagnostics]:
    """Solve canonical QP with native Clarabel second-order cone risk constraints (hard or soft-slack)."""
    t0 = time.perf_counter()
    prep = _prepare_socp_problem(P, q, constraints, conic_constraints, return_scale)
    if not conic_constraints:
        empty_diag = _t.ConicDiagnostics(
            status="Solved",
            solve_ms=float((time.perf_counter() - t0) * 1e3),
            max_cone_violation=0.0,
            max_slack_pct=0.0,
            binding_count=0,
        )
        return _qp.solve_qp_clarabel(prep.p_sym, prep.q_arr, constraints), empty_diag
    k = len(prep.q_arr)
    n_soft = len(prep.soft_map)
    n_eq = len(constraints.b_eq)
    eq_a = (
        [_sp.hstack([_sp.csc_matrix(constraints.A_eq), _sp.csc_matrix((n_eq, n_soft))], format="csc")] if n_eq else []
    )
    a_blks = (
        eq_a + ([_sp.csc_matrix(prep.g_lin)] if len(prep.h_lin) else []) + [_sp.csc_matrix(m) for m in prep.soc_mats]
    )
    b_blks = ([constraints.b_eq] if n_eq else []) + ([prep.h_lin] if len(prep.h_lin) else []) + prep.soc_rhs
    cones: list[object] = (
        ([clarabel.ZeroConeT(n_eq)] if n_eq else [])
        + ([clarabel.NonnegativeConeT(len(prep.h_lin))] if len(prep.h_lin) else [])
        + [clarabel.SecondOrderConeT(d) for d in prep.soc_dims]
    )
    return _solve_clarabel_socp(
        p_sp=_sp.csc_matrix(np.triu(prep.p_full)),
        q_full=prep.q_full,
        a_blocks=a_blks,
        b_blocks=b_blks,
        cones_cl=cones,
        soc_dims=prep.soc_dims,
        cons=constraints,
        cones=conic_constraints,
        soft_map=prep.soft_map,
        k=k,
        s_off=k,
        lin_rows=n_eq + len(prep.h_lin),
        scale=prep.scale,
        tol=_CONIC_TOL,
        t0=t0,
        label="SOCP",
    )


def solve_socp_cvxopt(
    P: _t.FloatArray,
    q: _t.FloatArray,
    constraints: _t.LinearConstraints,
    conic_constraints: Sequence[_t.ConicRiskConstraint] = (),
    *,
    return_scale: float = 100.0,
) -> tuple[_t.FloatArray, _t.ConicDiagnostics]:
    """Solve canonical QP with second-order cone constraints via ``cvxopt.solvers.coneqp`` verification backend."""
    t0 = time.perf_counter()
    prep = _prepare_socp_problem(P, q, constraints, conic_constraints, return_scale)
    try:
        import cvxopt
    except ImportError as exc:
        raise ImportError(f"Optional backend 'cvxopt' missing; run `{_qp._VERIFICATION_INSTALL_HINT}`.") from exc
    if not conic_constraints:
        empty_diag = _t.ConicDiagnostics(
            status="Solved",
            solve_ms=float((time.perf_counter() - t0) * 1e3),
            max_cone_violation=0.0,
            max_slack_pct=0.0,
            binding_count=0,
        )
        return _qp.solve_qp_cvxopt(prep.p_sym, prep.q_arr, constraints), empty_diag
    k = len(prep.q_arr)
    n_soft = len(prep.soft_map)
    n_eq = len(constraints.b_eq)
    g_all = np.vstack([prep.g_lin, *prep.soc_mats])
    h_all = np.concatenate([prep.h_lin, *prep.soc_rhs])
    a_arg, b_arg = (
        (cvxopt.matrix(np.hstack([constraints.A_eq, np.zeros((n_eq, n_soft))])), cvxopt.matrix(constraints.b_eq))
        if n_eq
        else (None, None)
    )
    dims = {"l": len(prep.h_lin), "q": prep.soc_dims, "s": []}
    prev_opts = dict(cvxopt.solvers.options)
    sol = None
    try:
        for tol in _CVXOPT_TOLS:
            cvxopt.solvers.options.update({"show_progress": False, "abstol": tol, "reltol": tol, "feastol": tol})
            sol = cvxopt.solvers.coneqp(
                P=cvxopt.matrix(prep.p_full),
                q=cvxopt.matrix(prep.q_full),
                G=cvxopt.matrix(g_all),
                h=cvxopt.matrix(h_all),
                dims=dims,
                A=a_arg,
                b=b_arg,
            )
            if sol["status"] == "optimal":
                break
    except (ValueError, ArithmeticError) as exc:
        raise RuntimeError(f"CVXOPT coneqp failed: {exc}") from exc
    finally:
        cvxopt.solvers.options.clear()
        cvxopt.solvers.options.update(prev_opts)
    if sol is None or sol["status"] != "optimal":
        raise RuntimeError(f"CVXOPT coneqp failed with status: {None if sol is None else sol['status']}")
    x_sol = np.asarray(sol["x"], dtype=np.float64).ravel()
    gap_val = sol.get("gap")
    return _primal_socp_diag(
        np.asarray(x_sol[:k], dtype=np.float64),
        x_sol[k:] if n_soft else np.zeros(0),
        conic_constraints,
        t0,
        float(abs(gap_val)) if isinstance(gap_val, (int, float)) else 0.0,
    )


def _scipy_cone_dict(
    *,
    l_s: _t.FloatArray,
    cap_s: float,
    w_c: _t.FloatArray,
    s_col: int | None,
    k: int,
    n_vars: int,
) -> dict[str, object]:
    def _fun(x: _t.FloatArray) -> float:
        diff = l_s @ (x[:k] - w_c)
        slack_term = float(x[s_col]) if s_col is not None else 0.0
        return float(cap_s + slack_term - float(np.sqrt(np.dot(diff, diff) + _SMOOTH_EPS)))

    def _jac(x: _t.FloatArray) -> _t.FloatArray:
        grad = np.zeros(n_vars)
        diff = l_s @ (x[:k] - w_c)
        grad[:k] = -(l_s.T @ diff) / float(np.sqrt(np.dot(diff, diff) + _SMOOTH_EPS))
        if s_col is not None:
            grad[s_col] = 1.0
        return grad

    return {"type": "ineq", "fun": _fun, "jac": _jac}


def solve_socp_scipy_reference(
    P: _t.FloatArray,
    q: _t.FloatArray,
    constraints: _t.LinearConstraints,
    conic_constraints: Sequence[_t.ConicRiskConstraint] = (),
    *,
    return_scale: float = 100.0,
) -> tuple[_t.FloatArray, _t.ConicDiagnostics]:
    """Solve canonical QP with second-order cone constraints via nonlinear SciPy SLSQP reference baseline."""
    t0 = time.perf_counter()
    prep = _prepare_socp_problem(P, q, constraints, conic_constraints, return_scale)
    k = len(prep.q_arr)
    n_soft = len(prep.soft_map)
    n_eq = len(constraints.b_eq)
    n_in = len(constraints.h_ineq)
    lp = linprog(
        np.zeros(k),
        A_ub=constraints.G_ineq if n_in else None,
        b_ub=constraints.h_ineq if n_in else None,
        A_eq=constraints.A_eq if n_eq else None,
        b_eq=constraints.b_eq if n_eq else None,
        bounds=(None, None),
    )
    w0 = (
        np.asarray(lp.x, dtype=np.float64)
        if lp.success and lp.x is not None
        else np.linalg.lstsq(constraints.A_eq, constraints.b_eq, rcond=None)[0]
    )
    s0 = np.array(
        [
            max(
                _SLACK_PAD,
                float((conic_constraints[i].risk_value(w0) - conic_constraints[i].sigma_cap) * prep.scale + _SLACK_PAD),
            )
            for i in sorted(prep.soft_map, key=lambda idx: prep.soft_map[idx])
        ]
    )
    x0 = np.concatenate([w0, s0]) if n_soft else w0
    a_eq_p = np.hstack([constraints.A_eq, np.zeros((n_eq, n_soft))])
    cons: list[dict[str, object]] = (
        ([{"type": "eq", "fun": lambda x: a_eq_p @ x - constraints.b_eq, "jac": lambda _x: a_eq_p}] if n_eq else [])
        + (
            [{"type": "ineq", "fun": lambda x: prep.h_lin - prep.g_lin @ x, "jac": lambda _x: -prep.g_lin}]
            if len(prep.h_lin)
            else []
        )
        + [
            _scipy_cone_dict(
                l_s=c.L_factor * prep.scale,
                cap_s=float(c.sigma_cap) * prep.scale,
                w_c=np.zeros(k) if c.w_center is None else c.w_center,
                s_col=k + prep.soft_map[i] if i in prep.soft_map else None,
                k=k,
                n_vars=k + n_soft,
            )
            for i, c in enumerate(conic_constraints)
        ]
    )
    obj_s = float(
        max(
            1.0,
            float(np.max(np.abs(np.diag(prep.p_full)))),
            float(np.max(np.abs(prep.q_full))),
            abs(0.5 * float(x0 @ prep.p_full @ x0) + float(prep.q_full @ x0)),
        )
    )
    res = None
    for ftol in _SCIPY_TOLS:
        res = minimize(
            lambda x: (0.5 * float(x @ prep.p_full @ x) + float(prep.q_full @ x)) / obj_s,
            x0,
            jac=lambda x: (prep.p_full @ x + prep.q_full) / obj_s,
            method="SLSQP",
            constraints=cons,
            options={"ftol": ftol, "maxiter": _SCIPY_MAXITER},
        )
        if res.success:
            break
    if res is None or not res.success:
        raise RuntimeError(f"SciPy SOCP SLSQP failed: {None if res is None else res.message}")
    w_sol = np.asarray(res.x[:k], dtype=np.float64).ravel()
    slacks = np.asarray(res.x[k:], dtype=np.float64).ravel() if n_soft else np.zeros(0)
    if (
        constraints.max_violation(w_sol) > _SCIPY_FEAS_GUARD
        or _eff_cone_viol(w_sol, slacks, conic_constraints, prep.soft_map, prep.scale) > _SCIPY_FEAS_GUARD
    ):
        raise RuntimeError("SciPy SOCP SLSQP terminated at an infeasible point.")
    return _primal_socp_diag(w_sol, slacks, conic_constraints, t0)


def solve_huber_socp_clarabel(
    X_win: _t.FloatArray,
    y_win: _t.FloatArray,
    constraints: _t.LinearConstraints,
    w_prev: _t.FloatArray | None = None,
    lam_turn: float = 0.0,
    *,
    conic_constraints: Sequence[_t.ConicRiskConstraint] = (),
    delta_pct: float | _t.FloatArray | Sequence[float] | None = None,
    sample_w: _t.FloatArray | None = None,
    gamma_prior: float = 0.0,
    w_prior: _t.FloatArray | None = None,
    penalty_metric: _t.PenaltyMetric = "isotropic",
    penalty_blend_eta: float | None = None,
    penalty_sample_w: _t.FloatArray | None = None,
    turn_diag_weights: _t.FloatArray | None = None,
    gaussian_priors: Sequence[_t.GaussianLinearPrior] = (),
    effective_sample_size: float | None = None,
    return_scale: float = 100.0,
) -> tuple[_t.FloatArray, _t.ConicDiagnostics]:
    """Solve joint outlier-robust Huber tracking loss + regularized turnover + SOCP risk cones via Clarabel."""
    t0 = time.perf_counter()
    if not isinstance(constraints, _t.LinearConstraints):
        raise ValueError("constraints must be a LinearConstraints instance.")
    k = constraints.n_assets
    soft_map = _validate_cones(conic_constraints, k)
    x_arr = _t._require_matrix(X_win, "X_win", cols=k)
    w_len = int(x_arr.shape[0])
    y_arr = _t._require_vector(y_win, "y_win", w_len)
    scale = _t._require_scalar(return_scale, "return_scale", 0.0, strict=True)
    sw = (
        _reg.compute_sample_weights(w_len)
        if sample_w is None
        else _reg._normalize_sample_weights(sample_w, w_len, "sample_w")
    )
    w_init = np.full(k, 1.0 / k) if w_prev is None else _t._require_vector(w_prev, "w_prev", k)
    huber_lin = 2.0 * resolve_huber_delta(x_arr, y_arr, w_init, delta_pct, return_scale=scale) * sw
    def_sig = _resolve_prior_default_sig_eps(
        x_arr,
        y_arr,
        constraints,
        sample_w=sw,
        priors=gaussian_priors,
        return_scale=scale,
    )
    xs = x_arr * scale
    ys = y_arr * scale
    p_top, q_w = _reg._assemble_regularization_terms(
        x_arr,
        (xs * sw[:, None]).T @ xs,
        sample_w=sw,
        w_prev=w_prev,
        lam_turn=lam_turn,
        gamma_prior=gamma_prior,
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
    n_aux = _HUBER_EPIGRAPH_BLOCKS * w_len
    n_soft = len(soft_map)
    p_slk = np.array(
        [float(conic_constraints[i].soft_slack_penalty or 0.0) for i in sorted(soft_map, key=lambda idx: soft_map[idx])]
    )
    p_blks = [
        _sp.csc_matrix(np.triu(0.5 * (p_top + p_top.T) + _RIDGE_EPS * np.eye(k))),
        _sp.diags(np.concatenate([2.0 * sw, np.zeros(2 * w_len)]), format="csc"),
    ] + ([_sp.diags(p_slk, format="csc")] if n_soft else [])
    p_sp = _sp.block_diag(p_blks, format="csc")
    q_full = np.concatenate([q_w, np.zeros(w_len), huber_lin, huber_lin, p_slk])
    i_w = _sp.eye(w_len, format="csc")
    a_z = _sp.vstack(
        [
            _sp.hstack(
                [_sp.csc_matrix(constraints.A_eq), _sp.csc_matrix((len(constraints.b_eq), n_aux + n_soft))],
                format="csc",
            ),
            _sp.hstack([_sp.csc_matrix(xs), -i_w, -i_w, i_w, _sp.csc_matrix((w_len, n_soft))], format="csc"),
        ],
        format="csc",
    )
    a_nn_p = [
        _sp.hstack(
            [_sp.csc_matrix(constraints.G_ineq), _sp.csc_matrix((len(constraints.h_ineq), n_aux + n_soft))],
            format="csc",
        ),
        _sp.hstack(
            [
                _sp.csc_matrix((2 * w_len, k + w_len)),
                -_sp.eye(2 * w_len, format="csc"),
                _sp.csc_matrix((2 * w_len, n_soft)),
            ],
            format="csc",
        ),
    ] + (
        [_sp.hstack([_sp.csc_matrix((n_soft, k + n_aux)), -_sp.eye(n_soft, format="csc")], format="csc")]
        if n_soft
        else []
    )
    a_nn = _sp.vstack(a_nn_p, format="csc")
    b_z = np.concatenate([constraints.b_eq, ys])
    b_nn = np.concatenate([constraints.h_ineq, np.zeros(2 * w_len + n_soft)])
    if not conic_constraints:
        x_sol = _qp._run_clarabel(
            p_sp=p_sp,
            q_vec=q_full,
            a_sp=_sp.vstack([a_z, a_nn], format="csc"),
            b_vec=np.concatenate([b_z, b_nn]),
            cones=[clarabel.ZeroConeT(len(b_z)), clarabel.NonnegativeConeT(len(b_nn))],
            tol=_CONIC_TOL,
            label="Huber",
        )
        empty_diag = _t.ConicDiagnostics(
            status="Solved",
            solve_ms=float((time.perf_counter() - t0) * 1e3),
            max_cone_violation=0.0,
            max_slack_pct=0.0,
            binding_count=0,
        )
        return np.asarray(x_sol[:k], dtype=np.float64), empty_diag
    soc_m, soc_r, soc_d = _build_soc_blocks(
        cones=conic_constraints,
        soft_map=soft_map,
        k=k,
        s_off=k + n_aux,
        n_vars=k + n_aux + n_soft,
        scale=scale,
    )
    cones: list[object] = [
        clarabel.ZeroConeT(len(b_z)),
        clarabel.NonnegativeConeT(len(b_nn)),
        *(clarabel.SecondOrderConeT(d) for d in soc_d),
    ]
    return _solve_clarabel_socp(
        p_sp=p_sp,
        q_full=q_full,
        a_blocks=[a_z, a_nn, *(_sp.csc_matrix(m) for m in soc_m)],
        b_blocks=[b_z, b_nn, *soc_r],
        cones_cl=cones,
        soc_dims=soc_d,
        cons=constraints,
        cones=conic_constraints,
        soft_map=soft_map,
        k=k,
        s_off=k + n_aux,
        lin_rows=len(b_z) + len(b_nn),
        scale=scale,
        tol=_HUBER_SOCP_TOL,
        t0=t0,
        label="Huber-SOCP",
    )


def solve_huber_clarabel(
    X_win: _t.FloatArray,
    y_win: _t.FloatArray,
    constraints: _t.LinearConstraints,
    w_prev: _t.FloatArray | None = None,
    lam_turn: float = 0.0,
    *,
    delta_pct: float | _t.FloatArray | Sequence[float] | None = None,
    sample_w: _t.FloatArray | None = None,
    gamma_prior: float = 0.0,
    w_prior: _t.FloatArray | None = None,
    penalty_metric: _t.PenaltyMetric = "isotropic",
    penalty_blend_eta: float | None = None,
    penalty_sample_w: _t.FloatArray | None = None,
    turn_diag_weights: _t.FloatArray | None = None,
    gaussian_priors: Sequence[_t.GaussianLinearPrior] = (),
    effective_sample_size: float | None = None,
    return_scale: float = 100.0,
) -> _t.FloatArray:
    """Solve outlier-robust Auto-MAD Huber tracking loss with PSD turnover penalty via Clarabel epigraph QP."""
    return solve_huber_socp_clarabel(
        X_win,
        y_win,
        constraints,
        w_prev,
        lam_turn,
        conic_constraints=(),
        delta_pct=delta_pct,
        sample_w=sample_w,
        gamma_prior=gamma_prior,
        w_prior=w_prior,
        penalty_metric=penalty_metric,
        penalty_blend_eta=penalty_blend_eta,
        penalty_sample_w=penalty_sample_w,
        turn_diag_weights=turn_diag_weights,
        gaussian_priors=gaussian_priors,
        effective_sample_size=effective_sample_size,
        return_scale=return_scale,
    )[0]
