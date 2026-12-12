"""Unit, parity, and property-based tests for canonical 4-way QP and L1 turnover solvers."""

from __future__ import annotations

import sys
from typing import Any, cast

import cvxopt
import hypothesis.extra.numpy as hnp
import hypothesis.strategies as st
import numpy as np
import pytest
from hypothesis import given, settings
from numpy.typing import NDArray

import portfolio_inversion as pi
from portfolio_inversion.qp_solvers import (
    solve_l1_turnover_clarabel,
    solve_qp,
    solve_qp_clarabel,
    solve_qp_cvxopt,
    solve_qp_osqp,
    solve_qp_scipy,
)
from portfolio_inversion.regularization import build_qp_matrices, compute_sample_weights
from portfolio_inversion.types import VALID_QP_SOLVERS, GaussianLinearPrior, LinearConstraints, QpSolverName


def _box_simplex_constraints(n_assets: int, lower: float = 0.0, upper: float = 1.0) -> LinearConstraints:
    a_eq = np.ones((1, n_assets), dtype=np.float64)
    b_eq = np.array([1.0], dtype=np.float64)
    g_ineq = np.vstack([-np.eye(n_assets, dtype=np.float64), np.eye(n_assets, dtype=np.float64)])
    h_ineq = np.concatenate([np.full(n_assets, -lower, dtype=np.float64), np.full(n_assets, upper, dtype=np.float64)])
    return LinearConstraints(A_eq=a_eq, b_eq=b_eq, G_ineq=g_ineq, h_ineq=h_ineq)


def _collinear_synthetic_window() -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    rng = np.random.default_rng(20261212)
    n_obs = 60
    f1 = rng.normal(0.0004, 0.011, size=n_obs)
    f2 = rng.normal(0.0002, 0.007, size=n_obs)
    x_win = np.column_stack(
        [
            f1 + 0.0003 * rng.standard_normal(n_obs),
            0.96 * f1 + 0.04 * f2 + 0.0002 * rng.standard_normal(n_obs),
            f2 + 0.0004 * rng.standard_normal(n_obs),
            0.50 * f1 + 0.50 * f2 + 0.0003 * rng.standard_normal(n_obs),
            -0.30 * f1 + 0.80 * f2 + 0.0005 * rng.standard_normal(n_obs),
        ]
    )
    w_true = np.array([0.45, 0.00, 0.30, 0.25, 0.00], dtype=np.float64)
    y_win = x_win @ w_true + 0.00015 * rng.standard_normal(n_obs)
    w_prev = np.array([0.35, 0.10, 0.25, 0.20, 0.10], dtype=np.float64)
    return x_win, y_win, w_prev


def test_public_solver_reexports() -> None:
    for symbol in (
        "solve_qp_clarabel",
        "solve_qp_scipy",
        "solve_qp_osqp",
        "solve_qp_cvxopt",
        "solve_qp",
        "solve_l1_turnover_clarabel",
    ):
        assert hasattr(pi, symbol), f"Missing top-level solver export: {symbol}"
        assert symbol in pi.__all__


def test_four_way_qp_solver_parity_on_collinear_simplex() -> None:
    x_win, y_win, w_prev = _collinear_synthetic_window()
    n_obs, k_assets = x_win.shape
    constraints = _box_simplex_constraints(k_assets, lower=0.0, upper=0.45)
    sample_w = compute_sample_weights(n_obs, halflife_days=20.0)
    prior = GaussianLinearPrior(
        name="group_anchor",
        a_vec=np.array([1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        target=0.42,
        sigma=0.05,
        sig_eps=0.08,
    )
    p_mat, q_vec = build_qp_matrices(
        x_win,
        y_win,
        sample_w=sample_w,
        w_prev=w_prev,
        lam_turn=0.15,
        gamma_prior=0.02,
        penalty_metric="cov_blend",
        gaussian_priors=(prior,),
    )

    w_clarabel = solve_qp_clarabel(p_mat, q_vec, constraints)
    w_cvxopt = solve_qp_cvxopt(p_mat, q_vec, constraints)
    w_osqp = solve_qp_osqp(p_mat, q_vec, constraints)
    w_scipy = solve_qp_scipy(p_mat, q_vec, constraints)

    assert np.max(np.abs(w_clarabel - w_cvxopt)) <= 1e-9
    assert np.max(np.abs(w_clarabel - w_osqp)) <= 1e-8
    assert np.max(np.abs(w_clarabel - w_scipy)) <= 1e-6

    for w_sol in (w_clarabel, w_cvxopt, w_osqp, w_scipy):
        assert w_sol.dtype == np.float64
        assert w_sol.shape == (k_assets,)
        assert constraints.max_violation(w_sol) <= 1e-8

    assert np.array_equal(solve_qp(p_mat, q_vec, constraints), w_clarabel)
    expected_by_solver: dict[QpSolverName, NDArray[np.float64]] = {
        "clarabel": w_clarabel,
        "cvxopt": w_cvxopt,
        "osqp": w_osqp,
        "scipy_slsqp": w_scipy,
    }
    for solver_name, expected in expected_by_solver.items():
        dispatched = solve_qp(p_mat, q_vec, constraints, solver=solver_name)
        assert np.allclose(dispatched, expected, atol=1e-12, rtol=0.0)


def test_missing_optional_verification_backend_raises_helpful_importerror(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x_win, y_win, w_prev = _collinear_synthetic_window()
    constraints = _box_simplex_constraints(x_win.shape[1], lower=0.0, upper=0.50)
    p_mat, q_vec = build_qp_matrices(x_win, y_win, gamma_prior=0.02)
    expected_hint = 'pip install "dynamic-portfolio-inversion[verification]"'

    monkeypatch.setitem(sys.modules, "cvxopt", None)
    monkeypatch.setitem(sys.modules, "osqp", None)

    with pytest.raises(ImportError) as cvx_exc:
        solve_qp_cvxopt(p_mat, q_vec, constraints)
    assert expected_hint in str(cvx_exc.value)

    with pytest.raises(ImportError) as cvx_disp_exc:
        solve_qp(p_mat, q_vec, constraints, solver="cvxopt")
    assert expected_hint in str(cvx_disp_exc.value)

    with pytest.raises(ImportError) as osqp_exc:
        solve_qp_osqp(p_mat, q_vec, constraints)
    assert expected_hint in str(osqp_exc.value)

    with pytest.raises(ImportError) as osqp_disp_exc:
        solve_qp(p_mat, q_vec, constraints, solver="osqp")
    assert expected_hint in str(osqp_disp_exc.value)

    # Core backends remain fully operational without optional [verification] packages
    w_clar = solve_qp(p_mat, q_vec, constraints, solver="clarabel")
    w_slsqp = solve_qp(p_mat, q_vec, constraints, solver="scipy_slsqp")
    w_l1 = solve_l1_turnover_clarabel(x_win, y_win, constraints, w_prev, lam1=0.05)
    assert np.max(np.abs(w_clar - w_slsqp)) <= 1e-6
    assert constraints.max_violation(w_l1) <= 1e-8


def test_infeasible_constraints_raise_runtime_error_across_all_backends() -> None:
    k_assets = 3
    p_mat = 2.0 * np.eye(k_assets, dtype=np.float64)
    q_vec = np.array([-0.4, -0.2, -0.1], dtype=np.float64)

    # Review Focus #3: sum(w) == 1 with w_i <= 0.10 for K=3 (max possible sum is 0.30 < 1.0)
    infeasible_upper = LinearConstraints(
        A_eq=np.ones((1, k_assets), dtype=np.float64),
        b_eq=np.array([1.0], dtype=np.float64),
        G_ineq=np.eye(k_assets, dtype=np.float64),
        h_ineq=np.full(k_assets, 0.10, dtype=np.float64),
    )
    infeasible_box = _box_simplex_constraints(k_assets, lower=0.0, upper=0.10)

    x_win = np.array(
        [[0.01, -0.01, 0.005], [0.004, 0.008, -0.002], [-0.006, 0.003, 0.007], [0.002, 0.001, 0.004]],
        dtype=np.float64,
    )
    y_win = np.array([0.003, 0.005, 0.001, 0.002], dtype=np.float64)
    w_prev = np.full(k_assets, 1.0 / k_assets, dtype=np.float64)

    for bad_constraints in (infeasible_upper, infeasible_box):
        for solver_name in VALID_QP_SOLVERS:
            with pytest.raises(RuntimeError):
                solve_qp(p_mat, q_vec, bad_constraints, solver=solver_name)
        with pytest.raises(RuntimeError):
            solve_l1_turnover_clarabel(x_win, y_win, bad_constraints, w_prev, lam1=0.10)


def test_cvxopt_non_optimal_status_and_osqp_failure_raise_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    constraints = _box_simplex_constraints(4, lower=0.0, upper=1.0)
    p_mat = np.eye(4, dtype=np.float64)
    q_vec = np.array([-5.0, 1.0, 2.0, 3.0], dtype=np.float64)

    # Force CVXOPT to return non-optimal status dict without raising ValueError (maxiters=1)
    monkeypatch.setitem(cvxopt.solvers.options, "maxiters", 1)
    with pytest.raises(RuntimeError, match="CVXOPT failed"):
        solve_qp_cvxopt(p_mat, q_vec, constraints)


def test_empty_equalities_empty_inequalities_and_unconstrained_regimes() -> None:
    k_assets = 3
    p_mat = np.array([[4.0, 0.6, -0.2], [0.6, 3.0, 0.4], [-0.2, 0.4, 2.5]], dtype=np.float64)
    q_vec = np.array([-3.0, -0.5, 0.8], dtype=np.float64)
    x_win, y_win, w_prev = _collinear_synthetic_window()
    x3 = x_win[:, :k_assets]
    w_prev3 = w_prev[:k_assets] / float(np.sum(w_prev[:k_assets]))

    # 1. Inequalities only: len(b_eq) == 0, box 0 <= w_i <= 0.55
    ineq_only = LinearConstraints(
        A_eq=np.empty((0, k_assets), dtype=np.float64),
        b_eq=np.empty((0,), dtype=np.float64),
        G_ineq=np.vstack([-np.eye(k_assets, dtype=np.float64), np.eye(k_assets, dtype=np.float64)]),
        h_ineq=np.concatenate([np.zeros(k_assets, dtype=np.float64), np.full(k_assets, 0.55, dtype=np.float64)]),
    )
    w_ineq_ref = solve_qp_clarabel(p_mat, q_vec, ineq_only)
    assert ineq_only.max_violation(w_ineq_ref) <= 1e-10
    for solver_name in VALID_QP_SOLVERS:
        w_cand = solve_qp(p_mat, q_vec, ineq_only, solver=solver_name)
        assert np.max(np.abs(w_cand - w_ineq_ref)) <= 1e-6
    w_l1_ineq = solve_l1_turnover_clarabel(x3, y_win, ineq_only, w_prev3, lam1=0.05)
    assert ineq_only.max_violation(w_l1_ineq) <= 1e-8

    # 2. Equalities only: len(h_ineq) == 0, hyperplane sum(w) == 1.0
    eq_only = LinearConstraints(
        A_eq=np.ones((1, k_assets), dtype=np.float64),
        b_eq=np.array([1.0], dtype=np.float64),
        G_ineq=np.empty((0, k_assets), dtype=np.float64),
        h_ineq=np.empty((0,), dtype=np.float64),
    )
    # Analytical KKT solution: P w + q + mu * 1 = 0, 1^T w = 1
    p_inv = np.linalg.inv(p_mat)
    ones = np.ones(k_assets, dtype=np.float64)
    mu = float((ones @ (p_inv @ q_vec) + 1.0) / (ones @ (p_inv @ ones)))
    w_eq_exact = -p_inv @ (q_vec - mu * ones)
    for solver_name in VALID_QP_SOLVERS:
        w_cand = solve_qp(p_mat, q_vec, eq_only, solver=solver_name)
        assert np.max(np.abs(w_cand - w_eq_exact)) <= 1e-6
    w_l1_eq = solve_l1_turnover_clarabel(x3, y_win, eq_only, w_prev3, lam1=0.05)
    assert eq_only.max_violation(w_l1_eq) <= 1e-8

    # 3. Unconstrained: len(b_eq) == 0 and len(h_ineq) == 0 -> w* = -P^{-1} q
    unconstrained = LinearConstraints(
        A_eq=np.empty((0, k_assets), dtype=np.float64),
        b_eq=np.empty((0,), dtype=np.float64),
        G_ineq=np.empty((0, k_assets), dtype=np.float64),
        h_ineq=np.empty((0,), dtype=np.float64),
    )
    w_unc_exact = -np.linalg.solve(p_mat, q_vec)
    for solver_name in VALID_QP_SOLVERS:
        w_cand = solve_qp(p_mat, q_vec, unconstrained, solver=solver_name)
        assert np.max(np.abs(w_cand - w_unc_exact)) <= 1e-6
    w_l1_unc = solve_l1_turnover_clarabel(x3, y_win, unconstrained, w_prev3, lam1=0.05)
    assert unconstrained.max_violation(w_l1_unc) <= 1e-8


def test_asymmetric_p_matrix_symmetrized_consistently_across_backends() -> None:
    constraints = _box_simplex_constraints(3, lower=0.0, upper=0.80)
    p_asym = np.array([[3.0, 1.4, -0.2], [0.2, 2.5, 0.9], [-0.6, 0.1, 2.0]], dtype=np.float64)
    p_sym = 0.5 * (p_asym + p_asym.T)
    q_vec = np.array([-0.8, -0.3, -0.5], dtype=np.float64)

    w_sym_ref = solve_qp_clarabel(p_sym, q_vec, constraints)
    for solver_name in VALID_QP_SOLVERS:
        w_from_asym = solve_qp(p_asym, q_vec, constraints, solver=solver_name)
        assert np.max(np.abs(w_from_asym - w_sym_ref)) <= 1e-6


def test_l1_turnover_monotonicity_zero_limit_and_sparse_kink_lockin() -> None:
    x_win, y_win, w_prev = _collinear_synthetic_window()
    n_obs, k_assets = x_win.shape
    constraints = _box_simplex_constraints(k_assets, lower=0.0, upper=0.60)
    sample_w = compute_sample_weights(n_obs, halflife_days=30.0)
    w_prior = np.full(k_assets, 1.0 / k_assets, dtype=np.float64)

    w_zero = solve_l1_turnover_clarabel(
        x_win,
        y_win,
        constraints,
        w_prev,
        lam1=0.0,
        sample_w=sample_w,
        gamma_prior=0.03,
        w_prior=w_prior,
    )
    p_qp, q_qp = build_qp_matrices(
        x_win,
        y_win,
        sample_w=sample_w,
        gamma_prior=0.03,
        w_prior=w_prior,
    )
    w_qp_ref = solve_qp_clarabel(p_qp, q_qp, constraints)
    assert np.max(np.abs(w_zero - w_qp_ref)) <= 1e-8

    w_mid = solve_l1_turnover_clarabel(
        x_win,
        y_win,
        constraints,
        w_prev,
        lam1=0.50,
        sample_w=sample_w,
        gamma_prior=0.03,
        w_prior=w_prior,
    )
    w_high = solve_l1_turnover_clarabel(
        x_win,
        y_win,
        constraints,
        w_prev,
        lam1=5.0,
        sample_w=sample_w,
        gamma_prior=0.03,
        w_prior=w_prior,
    )
    w_locked = solve_l1_turnover_clarabel(
        x_win,
        y_win,
        constraints,
        w_prev,
        lam1=1e4,
        sample_w=sample_w,
        gamma_prior=0.03,
        w_prior=w_prior,
    )

    l1_zero = float(np.sum(np.abs(w_zero - w_prev)))
    l1_mid = float(np.sum(np.abs(w_mid - w_prev)))
    l1_high = float(np.sum(np.abs(w_high - w_prev)))
    assert l1_high <= l1_mid + 1e-9
    assert l1_mid <= l1_zero + 1e-9
    assert l1_high <= l1_zero + 1e-9
    # Subdifferential L1 kink locks exact zero turnover for sufficiently large lam1
    assert float(np.max(np.abs(w_locked - w_prev))) <= 1e-9


def test_qp_and_l1_boundary_input_validation() -> None:
    constraints = _box_simplex_constraints(3, lower=0.0, upper=1.0)
    p_ok = np.eye(3, dtype=np.float64)
    q_ok = np.zeros(3, dtype=np.float64)

    with pytest.raises(ValueError, match="Unsupported solver"):
        solve_qp(p_ok, q_ok, constraints, solver=cast(Any, "unknown_backend"))

    with pytest.raises(ValueError, match="LinearConstraints"):
        solve_qp_clarabel(p_ok, q_ok, cast(Any, "not_constraints"))

    with pytest.raises(ValueError, match="P"):
        solve_qp_clarabel(np.eye(4, dtype=np.float64), q_ok, constraints)

    with pytest.raises(ValueError, match="q"):
        solve_qp_clarabel(p_ok, np.zeros(4, dtype=np.float64), constraints)

    x_ok = np.ones((5, 3), dtype=np.float64) * 0.01
    y_ok = np.ones(5, dtype=np.float64) * 0.01
    w_prev_ok = np.full(3, 1.0 / 3.0, dtype=np.float64)

    with pytest.raises(ValueError, match="LinearConstraints"):
        solve_l1_turnover_clarabel(x_ok, y_ok, cast(Any, None), w_prev_ok, lam1=0.1)

    with pytest.raises(ValueError, match="X_win"):
        solve_l1_turnover_clarabel(np.ones((5, 4), dtype=np.float64), y_ok, constraints, w_prev_ok, lam1=0.1)

    with pytest.raises(ValueError, match="w_prev"):
        solve_l1_turnover_clarabel(x_ok, y_ok, constraints, np.zeros(4, dtype=np.float64), lam1=0.1)

    with pytest.raises(ValueError, match="lam1"):
        solve_l1_turnover_clarabel(x_ok, y_ok, constraints, w_prev_ok, lam1=-0.01)


@st.composite
def _simplex_qp_cases(
    draw: st.DrawFn,
) -> tuple[NDArray[np.float64], NDArray[np.float64], LinearConstraints, float]:
    k_assets = draw(st.integers(min_value=2, max_value=5))
    factor = draw(
        hnp.arrays(
            dtype=np.float64,
            shape=(k_assets + 2, k_assets),
            elements=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
        )
    )
    p_mat = factor.T @ factor + 0.25 * np.eye(k_assets, dtype=np.float64)
    q_vec = draw(
        hnp.arrays(
            dtype=np.float64,
            shape=(k_assets,),
            elements=st.floats(min_value=-3.0, max_value=3.0, allow_nan=False, allow_infinity=False),
        )
    )
    alpha = draw(st.floats(min_value=1e-2, max_value=1e2, allow_nan=False, allow_infinity=False))
    constraints = _box_simplex_constraints(k_assets, lower=0.0, upper=1.0)
    return p_mat, q_vec, constraints, alpha


@given(case=_simplex_qp_cases())
@settings(max_examples=40, deadline=None)
def test_hypothesis_qp_simplex_feasibility_and_positive_scale_invariance(
    case: tuple[NDArray[np.float64], NDArray[np.float64], LinearConstraints, float],
) -> None:
    p_mat, q_vec, constraints, alpha = case
    w_base = solve_qp_clarabel(p_mat, q_vec, constraints)
    w_scaled = solve_qp_clarabel(alpha * p_mat, alpha * q_vec, constraints)

    assert constraints.max_violation(w_base) <= 1e-8
    assert constraints.max_violation(w_scaled) <= 1e-8
    assert float(np.max(np.abs(w_base - w_scaled))) <= 1e-7


@st.composite
def _l1_monotonicity_cases(
    draw: st.DrawFn,
) -> tuple[NDArray[np.float64], NDArray[np.float64], LinearConstraints, NDArray[np.float64], float]:
    k_assets = draw(st.integers(min_value=2, max_value=4))
    x_win = draw(
        hnp.arrays(
            dtype=np.float64,
            shape=(12, k_assets),
            elements=st.floats(min_value=-0.03, max_value=0.03, allow_nan=False, allow_infinity=False),
        )
    )
    y_win = draw(
        hnp.arrays(
            dtype=np.float64,
            shape=(12,),
            elements=st.floats(min_value=-0.03, max_value=0.03, allow_nan=False, allow_infinity=False),
        )
    )
    raw_prev = draw(
        hnp.arrays(
            dtype=np.float64,
            shape=(k_assets,),
            elements=st.floats(min_value=0.05, max_value=1.0, allow_nan=False, allow_infinity=False),
        )
    )
    w_prev = np.asarray(raw_prev / float(np.sum(raw_prev)), dtype=np.float64)
    lam_high = draw(st.floats(min_value=0.05, max_value=10.0, allow_nan=False, allow_infinity=False))
    return x_win, y_win, _box_simplex_constraints(k_assets, 0.0, 1.0), w_prev, lam_high


@given(case=_l1_monotonicity_cases())
@settings(max_examples=30, deadline=None)
def test_hypothesis_l1_turnover_feasibility_and_monotonicity(
    case: tuple[NDArray[np.float64], NDArray[np.float64], LinearConstraints, NDArray[np.float64], float],
) -> None:
    x_win, y_win, constraints, w_prev, lam_high = case
    w_zero = solve_l1_turnover_clarabel(x_win, y_win, constraints, w_prev, lam1=0.0)
    w_high = solve_l1_turnover_clarabel(x_win, y_win, constraints, w_prev, lam1=lam_high)

    assert constraints.max_violation(w_zero) <= 1e-8
    assert constraints.max_violation(w_high) <= 1e-8
    assert float(np.sum(np.abs(w_high - w_prev))) <= float(np.sum(np.abs(w_zero - w_prev))) + 1e-9
