"""Canonical multi-backend quadratic programming and sparse L1 turnover solvers."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Final

import clarabel
import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.optimize import minimize

from portfolio_inversion import types as _t
from portfolio_inversion.regularization import build_qp_matrices
from portfolio_inversion.types import VALID_QP_SOLVERS, LinearConstraints, QpSolverName

_CLARABEL_QP_TOL: Final[float] = 1e-12
_CLARABEL_L1_TOL: Final[float] = 1e-11
_CVXOPT_TOL: Final[float] = 1e-11
_OSQP_TOL: Final[float] = 1e-10
_OSQP_MAX_ITER: Final[int] = 10_000
_OSQP_SOLVED_CODES: Final[tuple[int, int]] = (1, 2)
_SLSQP_FTOL: Final[float] = 1e-13
_SLSQP_MAXITER: Final[int] = 500
_SYM_RTOL: Final[float] = 1e-8
_SYM_ATOL: Final[float] = 1e-10
_PSD_TOL: Final[float] = 1e-10
_L1_EPIGRAPH_BLOCKS: Final[int] = 3
_VERIFICATION_INSTALL_HINT: Final[str] = 'pip install "dynamic-portfolio-inversion[verification]"'
_QpBackendFn = Callable[[NDArray[np.float64], NDArray[np.float64], LinearConstraints], NDArray[np.float64]]


def _validate_qp_inputs(
    p_mat: NDArray[np.float64], q_vec: NDArray[np.float64], constraints: LinearConstraints
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if not isinstance(constraints, LinearConstraints):
        raise ValueError("constraints must be a LinearConstraints instance.")
    k = constraints.n_assets
    p_arr, q_arr = _t._require_matrix(p_mat, "P", square=True, cols=k), _t._require_vector(q_vec, "q", k)
    if not np.allclose(p_arr, p_arr.T, rtol=_SYM_RTOL, atol=_SYM_ATOL):
        raise ValueError("P must be symmetric within numerical tolerance.")
    p_sym = p_arr if np.array_equal(p_arr, p_arr.T) else np.asarray(0.5 * (p_arr + p_arr.T), dtype=np.float64)
    eigs = np.linalg.eigvalsh(p_sym)
    if float(np.min(eigs)) < -_PSD_TOL * max(1.0, float(np.max(np.abs(eigs)))):
        raise ValueError("P must be positive semidefinite within numerical tolerance.")
    return p_sym, q_arr


def _clarabel_settings(tol: float, static_reg: float | None = None) -> clarabel.DefaultSettings:
    cfg = clarabel.DefaultSettings()
    cfg.verbose = False
    cfg.tol_gap_abs = tol
    cfg.tol_gap_rel = tol
    cfg.tol_feas = tol
    if static_reg is not None:
        cfg.static_regularization_constant = static_reg
    return cfg


def _run_clarabel(
    *,
    p_sp: sparse.csc_matrix,
    q_vec: NDArray[np.float64],
    a_sp: sparse.csc_matrix,
    b_vec: NDArray[np.float64],
    cones: list[object],
    tol: float,
    label: str,
) -> NDArray[np.float64]:
    solver = clarabel.DefaultSolver(
        P=p_sp,
        q=q_vec,
        A=a_sp,
        b=b_vec,
        cones=cones,
        settings=_clarabel_settings(tol),
    )
    res = solver.solve()
    if str(res.status) == "AlmostSolved":
        retry_solver = clarabel.DefaultSolver(
            P=p_sp,
            q=q_vec,
            A=a_sp,
            b=b_vec,
            cones=cones,
            settings=_clarabel_settings(tol, _CLARABEL_QP_TOL),
        )
        res = retry_solver.solve()
    if str(res.status) != "Solved":
        raise RuntimeError(f"Clarabel {label} solve failed with status: {res.status}")
    return np.asarray(res.x, dtype=np.float64).ravel()


def solve_qp_clarabel(
    P: NDArray[np.float64], q: NDArray[np.float64], constraints: LinearConstraints
) -> NDArray[np.float64]:
    """Solve canonical QP ``min 0.5 w^T P w + q^T w`` using Clarabel interior-point conic solver."""
    p_sym, q_arr = _validate_qp_inputs(P, q, constraints)
    cones: list[object] = []
    if len(constraints.b_eq):
        cones.append(clarabel.ZeroConeT(len(constraints.b_eq)))
    if len(constraints.h_ineq):
        cones.append(clarabel.NonnegativeConeT(len(constraints.h_ineq)))
    a_sp = sparse.csc_matrix(np.vstack([constraints.A_eq, constraints.G_ineq]))
    b_vec = np.concatenate([constraints.b_eq, constraints.h_ineq])
    return _run_clarabel(
        p_sp=sparse.csc_matrix(np.triu(p_sym)),
        q_vec=q_arr,
        a_sp=a_sp,
        b_vec=b_vec,
        cones=cones,
        tol=_CLARABEL_QP_TOL,
        label="QP",
    )


def solve_qp_scipy(
    P: NDArray[np.float64], q: NDArray[np.float64], constraints: LinearConstraints
) -> NDArray[np.float64]:
    """Solve canonical QP ``min 0.5 w^T P w + q^T w`` using SciPy SLSQP sequential quadratic programming."""
    p_sym, q_arr = _validate_qp_inputs(P, q, constraints)
    x0 = np.full(len(q_arr), 1.0 / len(q_arr), dtype=np.float64)
    cons: list[dict[str, object]] = []
    if len(constraints.b_eq):
        cons.append(
            {"type": "eq", "fun": lambda w: constraints.A_eq @ w - constraints.b_eq, "jac": lambda _w: constraints.A_eq}
        )
    if len(constraints.h_ineq):
        cons.append(
            {
                "type": "ineq",
                "fun": lambda w: constraints.h_ineq - constraints.G_ineq @ w,
                "jac": lambda _w: -constraints.G_ineq,
            }
        )
    res = minimize(
        lambda w: 0.5 * float(w @ p_sym @ w) + float(q_arr @ w),
        x0,
        jac=lambda w: p_sym @ w + q_arr,
        method="SLSQP",
        constraints=cons,
        options={"ftol": _SLSQP_FTOL, "maxiter": _SLSQP_MAXITER},
    )
    if not res.success:
        raise RuntimeError(f"SciPy SLSQP failed: {res.message}")
    return np.asarray(res.x, dtype=np.float64).ravel()


def solve_qp_osqp(
    P: NDArray[np.float64], q: NDArray[np.float64], constraints: LinearConstraints
) -> NDArray[np.float64]:
    """Solve canonical QP ``min 0.5 w^T P w + q^T w`` using OSQP ADMM with high-accuracy polishing."""
    p_sym, q_arr = _validate_qp_inputs(P, q, constraints)
    try:
        import osqp
    except ImportError as exc:
        raise ImportError(f"Optional backend 'osqp' missing; run `{_VERIFICATION_INSTALL_HINT}`.") from exc
    a_sp = sparse.csc_matrix(np.vstack([constraints.A_eq, constraints.G_ineq]))
    l_vec = np.concatenate([constraints.b_eq, np.full(len(constraints.h_ineq), -np.inf, dtype=np.float64)])
    u_vec = np.concatenate([constraints.b_eq, constraints.h_ineq])
    prob = osqp.OSQP()
    try:
        prob.setup(
            sparse.csc_matrix(np.triu(p_sym)),
            q_arr,
            a_sp,
            l_vec,
            u_vec,
            verbose=False,
            eps_abs=_OSQP_TOL,
            eps_rel=_OSQP_TOL,
            polishing=True,
            max_iter=_OSQP_MAX_ITER,
        )
        res = prob.solve(**dict.fromkeys(inspect.signature(prob.solve).parameters.keys() & {"raise_error"}, False))
    except (ValueError, osqp.OSQPException) as exc:
        raise RuntimeError(f"OSQP failed: {exc}") from exc
    if res.x is None or res.info.status_val not in _OSQP_SOLVED_CODES:
        raise RuntimeError(f"OSQP failed with status: {res.info.status}")
    return np.asarray(res.x, dtype=np.float64).ravel()


def solve_qp_cvxopt(
    P: NDArray[np.float64], q: NDArray[np.float64], constraints: LinearConstraints
) -> NDArray[np.float64]:
    """Solve canonical QP ``min 0.5 w^T P w + q^T w`` using CVXOPT primal-dual interior-point solver."""
    p_sym, q_arr = _validate_qp_inputs(P, q, constraints)
    try:
        import cvxopt
    except ImportError as exc:
        raise ImportError(f"Optional backend 'cvxopt' missing; run `{_VERIFICATION_INSTALL_HINT}`.") from exc
    g_arg = cvxopt.matrix(constraints.G_ineq) if len(constraints.h_ineq) else None
    h_arg = cvxopt.matrix(constraints.h_ineq) if len(constraints.h_ineq) else None
    a_arg = cvxopt.matrix(constraints.A_eq) if len(constraints.b_eq) else None
    b_arg = cvxopt.matrix(constraints.b_eq) if len(constraints.b_eq) else None
    opts = {
        **cvxopt.solvers.options,
        "show_progress": False,
        "abstol": _CVXOPT_TOL,
        "reltol": _CVXOPT_TOL,
        "feastol": _CVXOPT_TOL,
    }
    try:
        sol = cvxopt.solvers.qp(
            P=cvxopt.matrix(p_sym),
            q=cvxopt.matrix(q_arr),
            G=g_arg,
            h=h_arg,
            A=a_arg,
            b=b_arg,
            options=opts,
        )
    except (ValueError, ArithmeticError) as exc:
        raise RuntimeError(f"CVXOPT failed: {exc}") from exc
    if sol["status"] != "optimal":
        raise RuntimeError(f"CVXOPT failed with status: {sol['status']}")
    return np.asarray(sol["x"], dtype=np.float64).ravel()


_SOLVER_REGISTRY: Final[dict[QpSolverName, _QpBackendFn]] = {
    "clarabel": solve_qp_clarabel,
    "scipy_slsqp": solve_qp_scipy,
    "osqp": solve_qp_osqp,
    "cvxopt": solve_qp_cvxopt,
}


def solve_qp(
    P: NDArray[np.float64], q: NDArray[np.float64], constraints: LinearConstraints, solver: QpSolverName = "clarabel"
) -> NDArray[np.float64]:
    """Dispatch canonical QP ``min 0.5 w^T P w + q^T w`` to the selected solver backend."""
    if solver not in _SOLVER_REGISTRY:
        raise ValueError(f"Unsupported solver '{solver}'; choose from {VALID_QP_SOLVERS}.")
    return _SOLVER_REGISTRY[solver](P, q, constraints)


def solve_l1_turnover_clarabel(
    X_win: NDArray[np.float64],
    y_win: NDArray[np.float64],
    constraints: LinearConstraints,
    w_prev: NDArray[np.float64],
    lam1: float,
    *,
    sample_w: NDArray[np.float64] | None = None,
    gamma_prior: float = 0.0,
    w_prior: NDArray[np.float64] | None = None,
    return_scale: float = 100.0,
) -> NDArray[np.float64]:
    """Solve tracking-error QP with sparse L1 turnover penalty ``lam1 * ||w - w_prev||_1`` via Clarabel."""
    if not isinstance(constraints, LinearConstraints):
        raise ValueError("constraints must be a LinearConstraints instance.")
    k = constraints.n_assets
    x_arr, w_prev_arr = _t._require_matrix(X_win, "X_win", cols=k), _t._require_vector(w_prev, "w_prev", k)
    lam1_val = _t._require_scalar(lam1, "lam1", 0.0)
    p_data, q_data = build_qp_matrices(
        x_arr, y_win, sample_w=sample_w, gamma_prior=gamma_prior, w_prior=w_prior, return_scale=return_scale
    )
    if lam1_val == 0.0:
        return solve_qp_clarabel(p_data, q_data, constraints)
    n_epigraph_vars = _L1_EPIGRAPH_BLOCKS * k
    p_full = np.zeros((n_epigraph_vars, n_epigraph_vars), dtype=np.float64)
    p_full[:k, :k] = p_data
    q_full = np.concatenate([q_data, np.full(2 * k, lam1_val, dtype=np.float64)])
    n_eq = len(constraints.b_eq)
    n_in = len(constraints.h_ineq)
    eye_k = np.eye(k, dtype=np.float64)
    a_zero = np.vstack([np.hstack([constraints.A_eq, np.zeros((n_eq, 2 * k))]), np.hstack([eye_k, -eye_k, eye_k])])
    b_zero = np.concatenate([constraints.b_eq, w_prev_arr])
    a_nn = np.vstack(
        [np.hstack([constraints.G_ineq, np.zeros((n_in, 2 * k))]), np.hstack([np.zeros((2 * k, k)), -np.eye(2 * k)])]
    )
    b_nn = np.concatenate([constraints.h_ineq, np.zeros(2 * k, dtype=np.float64)])
    cones: list[object] = [clarabel.ZeroConeT(len(b_zero)), clarabel.NonnegativeConeT(len(b_nn))]
    x_full = _run_clarabel(
        p_sp=sparse.csc_matrix(np.triu(p_full)),
        q_vec=q_full,
        a_sp=sparse.csc_matrix(np.vstack([a_zero, a_nn])),
        b_vec=np.concatenate([b_zero, b_nn]),
        cones=cones,
        tol=_CLARABEL_L1_TOL,
        label="L1 turnover",
    )
    return np.asarray(x_full[:k], dtype=np.float64).ravel()
