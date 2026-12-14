"""Unit, parity, KKT complementarity, and property tests for Huber, SOCP, and invert_window."""

from __future__ import annotations

import inspect
import sys
from types import SimpleNamespace
from typing import Any, cast

import clarabel
import hypothesis.extra.numpy as hnp
import hypothesis.strategies as st
import numpy as np
import pytest
from hypothesis import given, settings
from numpy.typing import NDArray

import portfolio_inversion as pi
from portfolio_inversion.huber_socp import (
    HUBER_GAUSSIAN_95_EFFICIENCY_K,
    NORMAL_CONSISTENT_MAD_FACTOR,
    resolve_huber_delta,
    solve_huber_clarabel,
    solve_huber_socp_clarabel,
    solve_socp_clarabel,
    solve_socp_cvxopt,
    solve_socp_scipy_reference,
)
from portfolio_inversion.qp_solvers import solve_l1_turnover_clarabel, solve_qp_clarabel
from portfolio_inversion.regularization import build_qp_matrices, compute_sample_weights, psd_sqrt_factor
from portfolio_inversion.types import (
    ConicDiagnostics,
    ConicRiskConstraint,
    GaussianLinearPrior,
    LinearConstraints,
    WindowResult,
)
from portfolio_inversion.window import invert_window


def _box_simplex_constraints(n_assets: int, lower: float = 0.0, upper: float = 1.0) -> LinearConstraints:
    a_eq = np.ones((1, n_assets), dtype=np.float64)
    b_eq = np.array([1.0], dtype=np.float64)
    g_ineq = np.vstack([-np.eye(n_assets, dtype=np.float64), np.eye(n_assets, dtype=np.float64)])
    h_ineq = np.concatenate([np.full(n_assets, -lower, dtype=np.float64), np.full(n_assets, upper, dtype=np.float64)])
    return LinearConstraints(A_eq=a_eq, b_eq=b_eq, G_ineq=g_ineq, h_ineq=h_ineq)


def _synthetic_factor_window(
    seed: int = 20261212,
    n_obs: int = 70,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    rng = np.random.default_rng(seed)
    f1 = rng.normal(0.0003, 0.012, size=n_obs)
    f2 = rng.normal(0.0001, 0.008, size=n_obs)
    f3 = rng.normal(0.0002, 0.005, size=n_obs)
    x_win = np.column_stack(
        [
            1.10 * f1 + 0.0004 * rng.standard_normal(n_obs),
            0.70 * f1 + 0.50 * f2 + 0.0004 * rng.standard_normal(n_obs),
            1.05 * f2 + 0.0004 * rng.standard_normal(n_obs),
            0.40 * f2 + 0.80 * f3 + 0.0003 * rng.standard_normal(n_obs),
            0.95 * f3 + 0.0003 * rng.standard_normal(n_obs),
        ]
    )
    w_true = np.array([0.35, 0.15, 0.25, 0.15, 0.10], dtype=np.float64)
    noise = 0.00025 * rng.standard_normal(n_obs)
    y_clean = x_win @ w_true + noise
    w_prev = np.array([0.30, 0.20, 0.20, 0.15, 0.15], dtype=np.float64)
    return x_win, y_clean, w_true, w_prev


def test_public_conic_and_window_reexports() -> None:
    assert HUBER_GAUSSIAN_95_EFFICIENCY_K == 1.345
    assert NORMAL_CONSISTENT_MAD_FACTOR == 1.4826
    for symbol in (
        "HUBER_GAUSSIAN_95_EFFICIENCY_K",
        "NORMAL_CONSISTENT_MAD_FACTOR",
        "resolve_huber_delta",
        "solve_huber_clarabel",
        "solve_socp_clarabel",
        "solve_socp_cvxopt",
        "solve_socp_scipy_reference",
        "solve_huber_socp_clarabel",
        "invert_window",
    ):
        assert hasattr(pi, symbol), f"Missing top-level export: {symbol}"
        assert symbol in pi.__all__


def test_resolve_huber_delta_auto_mad_zero_floor_and_validation() -> None:
    x_win, y_clean, _w_true, w_prev = _synthetic_factor_window()
    n_obs, k_assets = x_win.shape

    auto_vec = resolve_huber_delta(x_win, y_clean, w_prev)
    res_pct = (y_clean - x_win @ w_prev) * 100.0
    med = float(np.median(res_pct))
    expected_scalar = max(
        HUBER_GAUSSIAN_95_EFFICIENCY_K * NORMAL_CONSISTENT_MAD_FACTOR * float(np.median(np.abs(res_pct - med))),
        1e-4,
    )
    assert auto_vec.shape == (n_obs,)
    assert np.allclose(auto_vec, expected_scalar, atol=1e-15)

    # Review Focus #2: exact zero residual -> MAD == 0 -> clean 1e-4 floor
    y_exact = x_win @ w_prev
    floor_vec = resolve_huber_delta(x_win, y_exact, w_prev)
    assert np.allclose(floor_vec, 1e-4, atol=1e-15)

    scalar_vec = resolve_huber_delta(x_win, y_clean, w_prev, delta_pct=0.35)
    assert np.allclose(scalar_vec, 0.35, atol=1e-15)

    np_scalar_vec = resolve_huber_delta(x_win, y_clean, w_prev, delta_pct=cast(Any, np.float64(0.42)))
    assert np.allclose(np_scalar_vec, 0.42, atol=1e-15)

    per_obs = np.linspace(0.05, 0.50, n_obs, dtype=np.float64)
    vec_out = resolve_huber_delta(x_win, y_clean, w_prev, delta_pct=per_obs.tolist())
    assert np.allclose(vec_out, per_obs, atol=1e-15)

    for bad_delta in (0.0, -0.2, float("nan"), float("inf"), True, [0.1, 0.2], [0.1] * (n_obs - 1) + [0.0]):
        with pytest.raises(ValueError, match="delta_pct"):
            resolve_huber_delta(x_win, y_clean, w_prev, delta_pct=cast(Any, bad_delta))

    with pytest.raises(ValueError, match="delta_pct"):
        resolve_huber_delta(x_win, y_clean, w_prev, delta_pct=cast(Any, np.ones((2, 2))))

    with pytest.raises(ValueError, match="w_init"):
        resolve_huber_delta(x_win, y_clean, np.ones(k_assets + 1))


def test_huber_auto_mad_beats_l2_under_15_sigma_isolated_outlier() -> None:
    x_win, y_clean, w_true, w_prev = _synthetic_factor_window(seed=20260401, n_obs=80)
    constraints = _box_simplex_constraints(x_win.shape[1], lower=0.0, upper=0.60)
    residual_sigma = float(np.std(y_clean - x_win @ w_true))
    y_contaminated = y_clean.copy()
    # Inject a single extreme 15-sigma observation spike aligned with asset 0
    spike_day = 17
    x_win_spike = x_win.copy()
    x_win_spike[spike_day] = np.array([0.04, -0.02, -0.02, -0.01, -0.01], dtype=np.float64)
    y_contaminated[spike_day] = float(x_win_spike[spike_day] @ w_true) + max(15.0 * residual_sigma, 0.12)

    res_l2 = invert_window(x_win_spike, y_contaminated, constraints, loss="l2", w_prev=w_prev, lam_turn=0.02)
    res_huber = invert_window(x_win_spike, y_contaminated, constraints, loss="huber", w_prev=w_prev, lam_turn=0.02)

    assert isinstance(res_l2, WindowResult)
    assert isinstance(res_huber, WindowResult)
    assert res_l2.resolved_huber_delta_pct is None
    assert res_huber.resolved_huber_delta_pct is not None
    assert res_huber.resolved_huber_delta_pct > 0.0
    assert res_l2.primal_violation <= 1e-8
    assert res_huber.primal_violation <= 1e-8

    err_l1_huber = float(np.sum(np.abs(res_huber.weights - w_true)))
    err_l1_l2 = float(np.sum(np.abs(res_l2.weights - w_true)))
    assert err_l1_huber < 0.6 * err_l1_l2


def test_huber_asymptotic_convergence_to_l2_for_large_delta() -> None:
    x_win, y_clean, _w_true, w_prev = _synthetic_factor_window()
    n_obs, k_assets = x_win.shape
    constraints = _box_simplex_constraints(k_assets, lower=0.0, upper=0.50)
    sw = compute_sample_weights(n_obs, halflife_days=25.0)
    prior = GaussianLinearPrior(
        name="sector_pair",
        a_vec=np.array([1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        target=0.48,
        sigma=0.06,
        sig_eps=0.05,
    )
    p_mat, q_vec = build_qp_matrices(
        x_win,
        y_clean,
        sample_w=sw,
        w_prev=w_prev,
        lam_turn=0.4,
        gamma_prior=0.02,
        penalty_metric="cov_blend",
        gaussian_priors=[prior],
    )
    w_qp = solve_qp_clarabel(p_mat, q_vec, constraints)
    w_huber_large = solve_huber_clarabel(
        x_win,
        y_clean,
        constraints,
        w_prev=w_prev,
        lam_turn=0.4,
        delta_pct=1e4,
        sample_w=sw,
        gamma_prior=0.02,
        penalty_metric="cov_blend",
        gaussian_priors=[prior],
    )
    assert float(np.max(np.abs(w_huber_large - w_qp))) <= 1e-8


def test_socp_hard_and_soft_cone_parity_clarabel_vs_scipy_and_kkt() -> None:
    x_win, y_clean, _w_true, w_prev = _synthetic_factor_window()
    k_assets = x_win.shape[1]
    constraints = _box_simplex_constraints(k_assets, lower=0.0, upper=0.60)
    p_mat, q_vec = build_qp_matrices(x_win, y_clean, w_prev=w_prev, lam_turn=0.1)

    # Empty conic_constraints delegates cleanly to canonical QP
    w_no_cone, diag_no_cone = solve_socp_clarabel(p_mat, q_vec, constraints, conic_constraints=())
    assert isinstance(diag_no_cone, ConicDiagnostics)
    assert diag_no_cone.binding_count == 0
    assert diag_no_cone.max_cone_violation == 0.0
    assert float(np.max(np.abs(w_no_cone - solve_qp_clarabel(p_mat, q_vec, constraints)))) <= 1e-13

    cov_mat = np.cov(x_win, rowvar=False, ddof=1)
    l_fac = psd_sqrt_factor(cov_mat)
    unconstrained_risk = float(np.linalg.norm(l_fac @ (w_no_cone - w_prev)))
    tight_cap = 0.55 * unconstrained_risk
    hard_cone = ConicRiskConstraint(L_factor=l_fac, sigma_cap=tight_cap, w_center=w_prev, soft_slack_penalty=None)

    w_clar, diag_clar = solve_socp_clarabel(p_mat, q_vec, constraints, conic_constraints=[hard_cone])
    w_sci, diag_sci = solve_socp_scipy_reference(p_mat, q_vec, constraints, conic_constraints=[hard_cone])

    assert diag_clar.status in ("Solved", "AlmostSolved")
    assert diag_clar.max_cone_violation <= 1e-7
    assert diag_clar.complementarity_residual <= 1e-6
    assert diag_clar.binding_count == 1
    assert diag_clar.dual_z_norm > 0.0
    assert diag_sci.max_cone_violation <= 1e-6
    assert float(np.max(np.abs(w_clar - w_sci))) <= 1e-5

    # Soft-slack cone when hard cap around an off-simplex anchor would be infeasible
    anchor_outside = np.full(k_assets, -0.05, dtype=np.float64)
    infeasible_hard_cone = ConicRiskConstraint(
        L_factor=np.eye(k_assets, dtype=np.float64),
        sigma_cap=0.10,
        w_center=anchor_outside,
        soft_slack_penalty=None,
    )
    with pytest.raises(RuntimeError):
        solve_socp_clarabel(p_mat, q_vec, constraints, conic_constraints=[infeasible_hard_cone])
    with pytest.raises(RuntimeError):
        solve_socp_scipy_reference(p_mat, q_vec, constraints, conic_constraints=[infeasible_hard_cone])

    soft_cone = ConicRiskConstraint(
        L_factor=np.eye(k_assets, dtype=np.float64),
        sigma_cap=0.10,
        w_center=anchor_outside,
        soft_slack_penalty=50.0,
    )
    w_soft_clar, diag_soft_clar = solve_socp_clarabel(p_mat, q_vec, constraints, conic_constraints=[soft_cone])
    w_soft_sci, diag_soft_sci = solve_socp_scipy_reference(p_mat, q_vec, constraints, conic_constraints=[soft_cone])

    assert diag_soft_clar.max_slack_pct > 0.0
    assert diag_soft_clar.complementarity_residual <= 1e-6
    assert diag_soft_sci.max_slack_pct > 0.0
    assert float(np.max(np.abs(w_soft_clar - w_soft_sci))) <= 1e-5


def test_socp_cvxopt_three_way_parity_when_installed() -> None:
    pytest.importorskip("cvxopt")
    x_win, y_clean, _w_true, w_prev = _synthetic_factor_window()
    k_assets = x_win.shape[1]
    constraints = _box_simplex_constraints(k_assets, lower=0.0, upper=0.60)
    p_mat, q_vec = build_qp_matrices(x_win, y_clean, w_prev=w_prev, lam_turn=0.15)

    w_empty, diag_empty = solve_socp_cvxopt(p_mat, q_vec, constraints, conic_constraints=())
    assert diag_empty.max_cone_violation == 0.0
    assert float(np.max(np.abs(w_empty - solve_qp_clarabel(p_mat, q_vec, constraints)))) <= 1e-8

    l_fac = psd_sqrt_factor(np.cov(x_win, rowvar=False, ddof=1))
    unconstrained_risk = float(np.linalg.norm(l_fac @ w_empty))
    hard_cone = ConicRiskConstraint(L_factor=l_fac, sigma_cap=0.70 * unconstrained_risk)

    w_clar, diag_clar = solve_socp_clarabel(p_mat, q_vec, constraints, conic_constraints=[hard_cone])
    w_cvx, diag_cvx = solve_socp_cvxopt(p_mat, q_vec, constraints, conic_constraints=[hard_cone])
    assert diag_cvx.max_cone_violation <= 1e-7
    assert diag_cvx.complementarity_residual <= 1e-6
    assert diag_clar.max_cone_violation <= 1e-7
    assert float(np.max(np.abs(w_clar - w_cvx))) <= 5e-6

    soft_cone = ConicRiskConstraint(
        L_factor=np.eye(k_assets, dtype=np.float64),
        sigma_cap=0.10,
        w_center=np.full(k_assets, -0.05, dtype=np.float64),
        soft_slack_penalty=50.0,
    )
    w_soft_clar, _ = solve_socp_clarabel(p_mat, q_vec, constraints, conic_constraints=[soft_cone])
    w_soft_cvx, diag_soft_cvx = solve_socp_cvxopt(p_mat, q_vec, constraints, conic_constraints=[soft_cone])
    assert diag_soft_cvx.max_slack_pct > 0.0
    assert float(np.max(np.abs(w_soft_clar - w_soft_cvx))) <= 1e-6


def test_socp_handles_equality_only_and_inequality_only_constraints() -> None:
    k_assets = 3
    p_mat = np.diag([2.0, 3.0, 4.0]).astype(np.float64)
    q_vec = np.array([-1.0, -2.0, -1.5], dtype=np.float64)
    cone = ConicRiskConstraint(L_factor=np.eye(k_assets, dtype=np.float64), sigma_cap=0.62)

    eq_only = LinearConstraints(
        A_eq=np.ones((1, k_assets), dtype=np.float64),
        b_eq=np.array([1.0], dtype=np.float64),
        G_ineq=np.zeros((0, k_assets), dtype=np.float64),
        h_ineq=np.zeros(0, dtype=np.float64),
    )
    w_eq_c, d_eq_c = solve_socp_clarabel(p_mat, q_vec, eq_only, conic_constraints=[cone])
    w_eq_s, _ = solve_socp_scipy_reference(p_mat, q_vec, eq_only, conic_constraints=[cone])
    assert d_eq_c.max_cone_violation <= 1e-7
    assert float(np.max(np.abs(w_eq_c - w_eq_s))) <= 1e-5

    ineq_only = LinearConstraints(
        A_eq=np.zeros((0, k_assets), dtype=np.float64),
        b_eq=np.zeros(0, dtype=np.float64),
        G_ineq=-np.eye(k_assets, dtype=np.float64),
        h_ineq=np.zeros(k_assets, dtype=np.float64),
    )
    w_in_c, d_in_c = solve_socp_clarabel(p_mat, q_vec, ineq_only, conic_constraints=[cone])
    w_in_s, _ = solve_socp_scipy_reference(p_mat, q_vec, ineq_only, conic_constraints=[cone])
    assert d_in_c.max_cone_violation <= 1e-7
    assert float(np.max(np.abs(w_in_c - w_in_s))) <= 1e-5


def test_huber_socp_equivalence_without_cones_and_active_conic_solve() -> None:
    x_win, y_clean, _w_true, w_prev = _synthetic_factor_window()
    k_assets = x_win.shape[1]
    constraints = _box_simplex_constraints(k_assets, lower=0.0, upper=0.60)
    y_spike = y_clean.copy()
    y_spike[10] += 0.08

    w_huber = solve_huber_clarabel(x_win, y_spike, constraints, w_prev=w_prev, lam_turn=0.3, penalty_metric="cov_blend")
    w_hs_empty, diag_empty = solve_huber_socp_clarabel(
        x_win,
        y_spike,
        constraints,
        w_prev=w_prev,
        lam_turn=0.3,
        conic_constraints=(),
        penalty_metric="cov_blend",
    )
    assert np.array_equal(w_huber, w_hs_empty)
    assert diag_empty.binding_count == 0
    assert diag_empty.max_cone_violation == 0.0

    l_fac = psd_sqrt_factor(np.cov(x_win, rowvar=False, ddof=1))
    base_risk = float(np.linalg.norm(l_fac @ (w_huber - w_prev)))
    hard_cone = ConicRiskConstraint(L_factor=l_fac, sigma_cap=0.55 * base_risk, w_center=w_prev)
    soft_cone = ConicRiskConstraint(
        L_factor=np.eye(k_assets, dtype=np.float64),
        sigma_cap=0.05,
        w_center=w_prev,
        soft_slack_penalty=30.0,
        name="turnover_ball_soft",
    )
    w_hs, diag_hs = solve_huber_socp_clarabel(
        x_win,
        y_spike,
        constraints,
        w_prev=w_prev,
        lam_turn=0.3,
        conic_constraints=[hard_cone, soft_cone],
        penalty_metric="cov_blend",
    )
    assert constraints.max_violation(w_hs) <= 1e-7
    assert hard_cone.violation(w_hs) <= 1e-7
    assert diag_hs.complementarity_residual <= 1e-6
    assert diag_hs.binding_count >= 1


def test_invert_window_full_dispatch_and_diagnostics() -> None:
    x_win, y_clean, _w_true, w_prev = _synthetic_factor_window()
    n_obs, k_assets = x_win.shape
    constraints = _box_simplex_constraints(k_assets, lower=0.0, upper=0.55)
    prior = GaussianLinearPrior(
        name="head_pair",
        a_vec=np.array([1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        target=0.45,
        sigma=0.08,
        sig_eps=0.04,
    )
    l_fac = psd_sqrt_factor(np.cov(x_win, rowvar=False, ddof=1))
    cone = ConicRiskConstraint(L_factor=l_fac, sigma_cap=0.008, w_center=w_prev, soft_slack_penalty=40.0)

    # 1. L2 + halflife_days + Gaussian prior
    res_l2 = invert_window(
        x_win,
        y_clean,
        constraints,
        loss="l2",
        solver="scipy_slsqp",
        w_prev=w_prev,
        lam_turn=0.25,
        halflife_days=30.0,
        gaussian_priors=[prior],
    )
    assert res_l2.status == "Solved"
    assert res_l2.conic_diagnostics is None
    assert res_l2.resolved_huber_delta_pct is None
    assert "head_pair" in res_l2.prior_tensions
    assert 1.0 < res_l2.effective_sample_size < float(n_obs)

    # 2. L2 + L1 sparse turnover
    res_l1 = invert_window(
        x_win,
        y_clean,
        constraints,
        loss="l2",
        w_prev=w_prev,
        l1_turnover=0.8,
        gamma_prior=0.01,
    )
    w_l1_direct = solve_l1_turnover_clarabel(x_win, y_clean, constraints, w_prev, lam1=0.8, gamma_prior=0.01)
    assert np.allclose(res_l1.weights, w_l1_direct, atol=1e-13)
    assert res_l1.effective_sample_size == float(n_obs)

    # 3. L2 + SOCP (clarabel & scipy_slsqp under explicit isotropic and default cov_blend)
    res_l2_socp_c = invert_window(
        x_win,
        y_clean,
        constraints,
        loss="l2",
        solver="clarabel",
        w_prev=w_prev,
        lam_turn=0.2,
        penalty_metric="isotropic",
        conic_constraints=[cone],
        effective_sample_size=45.0,
    )
    res_l2_socp_s = invert_window(
        x_win,
        y_clean,
        constraints,
        loss="l2",
        solver="scipy_slsqp",
        w_prev=w_prev,
        lam_turn=0.2,
        penalty_metric="isotropic",
        conic_constraints=[cone],
        effective_sample_size=45.0,
    )
    assert res_l2_socp_c.conic_diagnostics is not None
    assert res_l2_socp_c.effective_sample_size == 45.0
    assert float(np.max(np.abs(res_l2_socp_c.weights - res_l2_socp_s.weights))) <= 1e-5

    res_cb_socp_c = invert_window(
        x_win,
        y_clean,
        constraints,
        loss="l2",
        solver="clarabel",
        w_prev=w_prev,
        lam_turn=0.2,
        conic_constraints=[cone],
        effective_sample_size=45.0,
    )
    res_cb_socp_s = invert_window(
        x_win,
        y_clean,
        constraints,
        loss="l2",
        solver="scipy_slsqp",
        w_prev=w_prev,
        lam_turn=0.2,
        conic_constraints=[cone],
        effective_sample_size=45.0,
    )
    assert float(np.max(np.abs(res_cb_socp_c.weights - res_cb_socp_s.weights))) <= 3e-5

    # 4. Huber + SOCP + per-observation delta vector + explicit sample_w
    sw_explicit = compute_sample_weights(n_obs, halflife_days=20.0)
    delta_vec = np.full(n_obs, 0.25, dtype=np.float64)
    res_hs = invert_window(
        x_win,
        y_clean,
        constraints,
        loss="huber",
        w_prev=w_prev,
        lam_turn=0.2,
        delta_pct=delta_vec,
        sample_w=sw_explicit,
        conic_constraints=[cone],
        gaussian_priors=[prior],
    )
    assert res_hs.conic_diagnostics is not None
    assert res_hs.resolved_huber_delta_pct == pytest.approx(0.25)


def test_review_focus_1_to_5_fail_closed_and_degenerate_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    constraints = _box_simplex_constraints(4, lower=0.0, upper=1.0)
    x_ok = np.full((10, 4), 0.005, dtype=np.float64)
    y_ok = np.full(10, 0.005, dtype=np.float64)
    w_init = np.full(4, 0.25, dtype=np.float64)
    cone = ConicRiskConstraint(L_factor=np.eye(4, dtype=np.float64), sigma_cap=0.80)

    # Review Focus #1: NaN/Inf, empty window, mismatched shapes -> ValueError
    x_nan = x_ok.copy()
    x_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="X_win"):
        invert_window(x_nan, y_ok, constraints)
    with pytest.raises(ValueError, match="y_win"):
        invert_window(x_ok, np.ones(9), constraints)
    with pytest.raises(ValueError, match="X_win"):
        invert_window(np.zeros((0, 4)), np.zeros(0), constraints)
    with pytest.raises(ValueError, match="X_win"):
        invert_window(np.ones((10, 3)), y_ok, constraints)
    with pytest.raises(ValueError, match="LinearConstraints"):
        invert_window(x_ok, y_ok, cast(Any, "invalid"))
    with pytest.raises(ValueError, match="LinearConstraints"):
        solve_huber_clarabel(x_ok, y_ok, cast(Any, "invalid"))
    with pytest.raises(ValueError, match="LinearConstraints"):
        solve_huber_socp_clarabel(x_ok, y_ok, cast(Any, "invalid"), conic_constraints=[cone])

    bad_cone = ConicRiskConstraint(L_factor=np.eye(3, dtype=np.float64), sigma_cap=0.50)
    with pytest.raises(ValueError, match="L_factor"):
        solve_socp_clarabel(np.eye(4), np.zeros(4), constraints, conic_constraints=[bad_cone])
    with pytest.raises(ValueError, match="ConicRiskConstraint"):
        solve_socp_clarabel(np.eye(4), np.zeros(4), constraints, conic_constraints=[cast(Any, "bad")])

    # Review Focus #2: zero-variance / single-row / MAD == 0 under cov_blend + Auto-MAD
    for w_deg in (1, 12):
        x_zero = np.zeros((w_deg, 4), dtype=np.float64)
        y_zero = np.zeros(w_deg, dtype=np.float64)
        res_deg = invert_window(
            x_zero,
            y_zero,
            constraints,
            loss="huber",
            w_prev=w_init,
            lam_turn=0.5,
            penalty_metric="cov_blend",
        )
        assert res_deg.primal_violation <= 1e-8
        assert res_deg.resolved_huber_delta_pct == pytest.approx(1e-4)

    # Review Focus #3: mutually contradictory linear constraints -> RuntimeError
    infeasible = _box_simplex_constraints(3, lower=0.0, upper=0.10)
    x_inf = np.ones((8, 3), dtype=np.float64) * 0.01
    y_inf = np.ones(8, dtype=np.float64) * 0.01
    p_inf, q_inf = build_qp_matrices(x_inf, y_inf)
    cone3 = ConicRiskConstraint(L_factor=np.eye(3, dtype=np.float64), sigma_cap=2.0)

    with pytest.raises(RuntimeError):
        solve_huber_clarabel(x_inf, y_inf, infeasible)
    with pytest.raises(RuntimeError):
        solve_socp_clarabel(p_inf, q_inf, infeasible, conic_constraints=[cone3])
    with pytest.raises(RuntimeError):
        solve_socp_scipy_reference(p_inf, q_inf, infeasible, conic_constraints=[cone3])
    with pytest.raises(RuntimeError):
        solve_huber_socp_clarabel(x_inf, y_inf, infeasible, conic_constraints=[cone3])
    with pytest.raises(RuntimeError):
        invert_window(x_inf, y_inf, infeasible, loss="huber")

    # Review Focus #4: missing optional cvxopt backend raises helpful ImportError
    monkeypatch.setitem(sys.modules, "cvxopt", None)
    p4 = np.eye(4, dtype=np.float64)
    q4 = np.zeros(4, dtype=np.float64)
    with pytest.raises(ImportError, match="dynamic-portfolio-inversion\\[verification\\]"):
        solve_socp_cvxopt(p4, q4, constraints, conic_constraints=[cone])
    with pytest.raises(ImportError, match="dynamic-portfolio-inversion\\[verification\\]"):
        invert_window(x_ok, y_ok, constraints, loss="l2", solver="cvxopt", conic_constraints=[cone])

    # Clarabel and SciPy keep working while cvxopt is absent
    res_still_ok = invert_window(x_ok, y_ok, constraints, loss="l2", solver="clarabel", conic_constraints=[cone])
    assert res_still_ok.primal_violation <= 1e-8

    # Review Focus #5: incompatible combinations and negative multipliers in invert_window
    with pytest.raises(ValueError, match="l1_turnover"):
        invert_window(x_ok, y_ok, constraints, loss="huber", w_prev=w_init, l1_turnover=0.2)
    with pytest.raises(ValueError, match="l1_turnover"):
        invert_window(x_ok, y_ok, constraints, loss="l2", w_prev=w_init, l1_turnover=0.2, conic_constraints=[cone])
    with pytest.raises(ValueError, match="w_prev"):
        invert_window(x_ok, y_ok, constraints, loss="l2", w_prev=None, l1_turnover=0.2)
    with pytest.raises(ValueError, match="l1_turnover"):
        invert_window(x_ok, y_ok, constraints, loss="l2", solver="scipy_slsqp", w_prev=w_init, l1_turnover=0.2)
    with pytest.raises(ValueError, match="l1_turnover"):
        invert_window(x_ok, y_ok, constraints, loss="l2", w_prev=w_init, l1_turnover=0.2, lam_turn=0.1)
    with pytest.raises(ValueError, match="halflife_days"):
        invert_window(x_ok, y_ok, constraints, sample_w=np.full(10, 0.1), halflife_days=15.0)
    with pytest.raises(ValueError, match="lam_turn"):
        invert_window(x_ok, y_ok, constraints, lam_turn=-0.1)
    with pytest.raises(ValueError, match="gamma_prior"):
        invert_window(x_ok, y_ok, constraints, gamma_prior=-0.1)
    with pytest.raises(ValueError, match="l1_turnover"):
        invert_window(x_ok, y_ok, constraints, l1_turnover=-0.1)
    with pytest.raises(ValueError, match="loss"):
        invert_window(x_ok, y_ok, constraints, loss=cast(Any, "quantile"))
    with pytest.raises(ValueError, match="Unsupported solver"):
        invert_window(x_ok, y_ok, constraints, solver=cast(Any, "bad_solver"))
    with pytest.raises(ValueError, match="solver"):
        invert_window(x_ok, y_ok, constraints, loss="huber", solver="scipy_slsqp")
    with pytest.raises(ValueError, match="osqp"):
        invert_window(x_ok, y_ok, constraints, loss="l2", solver="osqp", conic_constraints=[cone])


def test_conic_almost_solved_and_cvxopt_error_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    constraints = _box_simplex_constraints(2, lower=0.0, upper=1.0)
    p2 = np.eye(2, dtype=np.float64)
    q2 = np.zeros(2, dtype=np.float64)
    cone = ConicRiskConstraint(L_factor=np.eye(2, dtype=np.float64), sigma_cap=0.80)

    # Simulate Clarabel returning AlmostSolved with huge primal violation -> rejected with RuntimeError
    class _FakeSolver:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def solve(self) -> SimpleNamespace:
            return SimpleNamespace(
                status="AlmostSolved",
                x=np.array([0.9, 0.9], dtype=np.float64),
                s=np.zeros(8, dtype=np.float64),
                z=np.zeros(8, dtype=np.float64),
            )

    monkeypatch.setattr(clarabel, "DefaultSolver", _FakeSolver)
    with pytest.raises(RuntimeError, match="AlmostSolved"):
        solve_socp_clarabel(p2, q2, constraints, conic_constraints=[cone])

    # Simulate CVXOPT coneqp fallback tolerance & non-optimal failure without requiring real cvxopt binary
    calls: list[float] = []

    def _fake_coneqp(*_args: object, **_kwargs: object) -> dict[str, object]:
        calls.append(float(fake_cvx.solvers.options["abstol"]))
        if len(calls) == 1:
            return {"status": "unknown", "x": None}
        return {"status": "optimal", "x": np.array([[0.5], [0.5]], dtype=np.float64), "gap": 1e-9}

    fake_cvx = SimpleNamespace(
        matrix=lambda arr: np.asarray(arr, dtype=np.float64),
        solvers=SimpleNamespace(options={}, coneqp=_fake_coneqp),
    )
    monkeypatch.setitem(sys.modules, "cvxopt", cast(Any, fake_cvx))
    w_fb, diag_fb = solve_socp_cvxopt(p2, q2, constraints, conic_constraints=[cone])
    assert len(calls) == 2
    assert np.allclose(w_fb, [0.5, 0.5])
    assert diag_fb.complementarity_residual == pytest.approx(1e-9)

    fake_cvx_fail = SimpleNamespace(
        matrix=lambda arr: np.asarray(arr, dtype=np.float64),
        solvers=SimpleNamespace(options={}, coneqp=lambda *_a, **_k: {"status": "primal infeasible", "x": None}),
    )
    monkeypatch.setitem(sys.modules, "cvxopt", cast(Any, fake_cvx_fail))
    with pytest.raises(RuntimeError, match="CVXOPT coneqp failed"):
        solve_socp_cvxopt(p2, q2, constraints, conic_constraints=[cone])

    def _raise_arith(*_a: object, **_k: object) -> dict[str, object]:
        raise ArithmeticError("singular KKT")

    fake_cvx_exc = SimpleNamespace(
        matrix=lambda arr: np.asarray(arr, dtype=np.float64),
        solvers=SimpleNamespace(options={}, coneqp=_raise_arith),
    )
    monkeypatch.setitem(sys.modules, "cvxopt", cast(Any, fake_cvx_exc))
    with pytest.raises(RuntimeError, match="singular KKT"):
        solve_socp_cvxopt(p2, q2, constraints, conic_constraints=[cone])

    import portfolio_inversion.huber_socp as hs_mod  # noqa: PLC0415

    monkeypatch.setattr(
        hs_mod,
        "minimize",
        lambda *_a, **_k: SimpleNamespace(success=True, x=np.array([0.9, 0.9], dtype=np.float64), message="bad"),
    )
    with pytest.raises(RuntimeError, match="infeasible point"):
        solve_socp_scipy_reference(p2, q2, constraints, conic_constraints=[cone])


@st.composite
def _huber_socp_window_cases(
    draw: st.DrawFn,
) -> tuple[NDArray[np.float64], NDArray[np.float64], LinearConstraints, ConicRiskConstraint]:
    k_assets = draw(st.integers(min_value=2, max_value=4))
    x_win = draw(
        hnp.arrays(
            dtype=np.float64,
            shape=(16, k_assets),
            elements=st.floats(min_value=-0.03, max_value=0.03, allow_nan=False, allow_infinity=False),
        )
    )
    y_win = draw(
        hnp.arrays(
            dtype=np.float64,
            shape=(16,),
            elements=st.floats(min_value=-0.04, max_value=0.04, allow_nan=False, allow_infinity=False),
        )
    )
    cap = draw(st.floats(min_value=0.80, max_value=1.50, allow_nan=False, allow_infinity=False))
    constraints = _box_simplex_constraints(k_assets, lower=0.0, upper=1.0)
    # Center at equal-weight centroid where max Euclidean distance on K-simplex is < 1.0,
    # guaranteeing feasibility for cap >= 0.80 with L_factor = 0.75 * I_K.
    cone = ConicRiskConstraint(
        L_factor=0.75 * np.eye(k_assets, dtype=np.float64),
        sigma_cap=cap,
        w_center=np.full(k_assets, 1.0 / k_assets, dtype=np.float64),
    )
    return x_win, y_win, constraints, cone


@given(case=_huber_socp_window_cases())
@settings(max_examples=35, deadline=None)
def test_hypothesis_invert_window_huber_socp_feasibility(
    case: tuple[NDArray[np.float64], NDArray[np.float64], LinearConstraints, ConicRiskConstraint],
) -> None:
    x_win, y_win, constraints, cone = case
    res = invert_window(x_win, y_win, constraints, loss="huber", conic_constraints=[cone])
    assert res.primal_violation <= 1e-7
    assert res.conic_diagnostics is not None
    assert res.conic_diagnostics.max_cone_violation <= 1e-7
    assert res.conic_diagnostics.complementarity_residual <= 1e-5


def test_invert_window_rejects_delta_pct_when_loss_is_l2() -> None:
    x_win, y_win, _w_true, _w_prev = _synthetic_factor_window()
    cons = _box_simplex_constraints(x_win.shape[1], lower=0.0, upper=1.0)
    with pytest.raises(ValueError, match="delta_pct"):
        invert_window(x_win, y_win, cons, loss="l2", delta_pct=0.5)
    with pytest.raises(ValueError, match="delta_pct"):
        invert_window(x_win, y_win, cons, loss="l2", delta_pct=np.full(x_win.shape[0], 0.5, dtype=np.float64))


def test_resolve_huber_delta_exact_zero_ulp_parenthesization() -> None:
    for seed in range(50):
        rng = np.random.default_rng(seed)
        x = rng.normal(0.0, 0.012, size=(32, 4))
        w = rng.dirichlet(np.ones(4))
        y = x @ w + rng.normal(0.0, 0.003, size=32)
        res_pct = (y - x @ w) * 100.0
        mad = float(np.median(np.abs(res_pct - float(np.median(res_pct)))))
        expected = max(1.345 * (1.4826 * mad), 1e-4)
        resolved = resolve_huber_delta(x, y, w, None)
        assert float(resolved[0]) == expected
        assert np.all(resolved == expected)


def test_invert_window_ergonomic_defaults_param_order_and_auto_sig_eps_priors() -> None:
    sig = inspect.signature(invert_window)
    kw_params = [name for name, p in sig.parameters.items() if p.kind == inspect.Parameter.KEYWORD_ONLY]
    assert kw_params == [
        "halflife_days",
        "loss",
        "w_prev",
        "lam_turn",
        "penalty_metric",
        "penalty_blend_eta",
        "delta_pct",
        "gaussian_priors",
        "conic_constraints",
        "sample_w",
        "penalty_sample_w",
        "turn_diag_weights",
        "gamma_prior",
        "w_prior",
        "l1_turnover",
        "effective_sample_size",
        "solver",
        "return_scale",
    ]
    assert sig.parameters["penalty_metric"].default == "cov_blend"
    assert sig.parameters["loss"].default == "huber"

    x_win, y_clean, _w_true, w_prev = _synthetic_factor_window()
    n_obs, k_assets = x_win.shape
    constraints = LinearConstraints.from_bounds(k_assets, lower=0.0, upper=0.55)

    # Default penalty_metric="cov_blend" matches explicit penalty_metric="cov_blend"
    res_def_metric = invert_window(x_win, y_clean, constraints, w_prev=w_prev, lam_turn=0.35)
    res_exp_metric = invert_window(
        x_win,
        y_clean,
        constraints,
        w_prev=w_prev,
        lam_turn=0.35,
        penalty_metric="cov_blend",
    )
    assert np.array_equal(res_def_metric.weights, res_exp_metric.weights)

    # Invalid penalty_metric always fails closed (both regular solve and l1_turnover > 0 path)
    with pytest.raises(ValueError, match="penalty_metric"):
        invert_window(x_win, y_clean, constraints, penalty_metric=cast(Any, "invalid_metric"))
    with pytest.raises(ValueError, match="penalty_metric"):
        invert_window(
            x_win,
            y_clean,
            constraints,
            loss="l2",
            w_prev=w_prev,
            l1_turnover=0.4,
            penalty_metric=cast(Any, "invalid_metric"),
        )

    # Auto-scaled GaussianLinearPrior(..., sig_eps=None) across L2, Huber, solve_huber_clarabel, solve_huber_socp_clarabel
    sw = compute_sample_weights(n_obs, halflife_days=25.0)
    p_ref, q_ref = build_qp_matrices(x_win, y_clean, sample_w=sw, gamma_prior=1e-4, return_scale=100.0)
    w_ref = solve_qp_clarabel(p_ref, q_ref, constraints)
    res_ref = y_clean - x_win @ w_ref
    expected_sig_eps = float(
        max(NORMAL_CONSISTENT_MAD_FACTOR * float(np.median(np.abs(res_ref - float(np.median(res_ref))))), 1e-6)
    )

    prior_auto = GaussianLinearPrior(
        name="head_pair",
        a_vec=np.array([1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        target=0.45,
        sigma=0.06,
    )
    prior_exp = GaussianLinearPrior(
        name="head_pair",
        a_vec=np.array([1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        target=0.45,
        sigma=0.06,
        sig_eps=expected_sig_eps,
    )

    res_l2_auto = invert_window(
        x_win,
        y_clean,
        constraints,
        halflife_days=25.0,
        loss="l2",
        w_prev=w_prev,
        lam_turn=0.2,
        gaussian_priors=[prior_auto],
    )
    res_l2_exp = invert_window(
        x_win,
        y_clean,
        constraints,
        halflife_days=25.0,
        loss="l2",
        w_prev=w_prev,
        lam_turn=0.2,
        gaussian_priors=[prior_exp],
    )
    assert np.array_equal(res_l2_auto.weights, res_l2_exp.weights)

    res_hub_auto = invert_window(
        x_win,
        y_clean,
        constraints,
        halflife_days=25.0,
        loss="huber",
        w_prev=w_prev,
        lam_turn=0.2,
        gaussian_priors=[prior_auto],
    )
    res_hub_exp = invert_window(
        x_win,
        y_clean,
        constraints,
        halflife_days=25.0,
        loss="huber",
        w_prev=w_prev,
        lam_turn=0.2,
        gaussian_priors=[prior_exp],
    )
    assert np.array_equal(res_hub_auto.weights, res_hub_exp.weights)

    w_hc_auto = solve_huber_clarabel(
        x_win,
        y_clean,
        constraints,
        w_prev=w_prev,
        lam_turn=0.2,
        sample_w=sw,
        penalty_metric="cov_blend",
        gaussian_priors=[prior_auto],
    )
    w_hc_exp = solve_huber_clarabel(
        x_win,
        y_clean,
        constraints,
        w_prev=w_prev,
        lam_turn=0.2,
        sample_w=sw,
        penalty_metric="cov_blend",
        gaussian_priors=[prior_exp],
    )
    assert np.array_equal(w_hc_auto, w_hc_exp)

    cone = ConicRiskConstraint(L_factor=0.5 * np.eye(k_assets, dtype=np.float64), sigma_cap=0.80)
    w_hs_auto, _ = solve_huber_socp_clarabel(
        x_win,
        y_clean,
        constraints,
        w_prev=w_prev,
        lam_turn=0.2,
        conic_constraints=[cone],
        sample_w=sw,
        penalty_metric="cov_blend",
        gaussian_priors=[prior_auto],
    )
    w_hs_exp, _ = solve_huber_socp_clarabel(
        x_win,
        y_clean,
        constraints,
        w_prev=w_prev,
        lam_turn=0.2,
        conic_constraints=[cone],
        sample_w=sw,
        penalty_metric="cov_blend",
        gaussian_priors=[prior_exp],
    )
    assert np.array_equal(w_hs_auto, w_hs_exp)

    # Zero-residual window triggers clean 1e-6 floor on auto-resolved sig_eps
    y_zero_res = x_win @ np.full(k_assets, 1.0 / k_assets, dtype=np.float64)
    prior_floor = GaussianLinearPrior(
        name="head_pair",
        a_vec=np.array([1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        target=0.45,
        sigma=0.06,
        sig_eps=1e-6,
    )
    res_floor_auto = invert_window(x_win, y_zero_res, constraints, loss="l2", gaussian_priors=[prior_auto])
    res_floor_exp = invert_window(x_win, y_zero_res, constraints, loss="l2", gaussian_priors=[prior_floor])
    assert np.array_equal(res_floor_auto.weights, res_floor_exp.weights)

    # Non-GaussianLinearPrior entries fail closed
    with pytest.raises(ValueError, match="gaussian_priors"):
        invert_window(x_win, y_clean, constraints, loss="l2", gaussian_priors=cast(Any, ["not_a_prior"]))
    with pytest.raises(ValueError, match="gaussian_priors"):
        solve_huber_clarabel(x_win, y_clean, constraints, gaussian_priors=cast(Any, "not_a_seq"))
