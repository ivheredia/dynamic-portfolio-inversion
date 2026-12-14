"""Unit and property-based tests for immutable blackboard types and QP regularization."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from typing import Any, cast

import hypothesis.extra.numpy as hnp
import hypothesis.strategies as st
import numpy as np
import pytest
from hypothesis import given
from numpy.typing import NDArray
from sklearn.covariance import LedoitWolf

import portfolio_inversion as pi
from portfolio_inversion.regularization import (
    _assemble_regularization_terms,
    _normalize_sample_weights,
    build_gaussian_prior_matrices,
    build_qp_matrices,
    build_turnover_penalty_matrix,
    compute_gaussian_prior_tensions,
    compute_kish_effective_sample_size,
    compute_sample_weights,
    psd_sqrt_factor,
)
from portfolio_inversion.types import (
    VALID_INFEASIBLE_POLICIES,
    VALID_PENALTY_METRICS,
    VALID_QP_SOLVERS,
    ConicDiagnostics,
    ConicRiskConstraint,
    GaussianLinearPrior,
    LinearConstraints,
    LmHacResult,
    ResidualDiagnostics,
    RollingResult,
    RollingStepContext,
    RollingStepSpec,
    WindowResult,
)


def test_public_reexports_and_literal_registries() -> None:
    assert VALID_PENALTY_METRICS == ("isotropic", "diag_var", "diag_vol", "cov_blend")
    assert VALID_QP_SOLVERS == ("clarabel", "scipy_slsqp", "osqp", "cvxopt")
    for symbol in (
        "PenaltyMetric",
        "QpSolverName",
        "TurnoverPenaltySpec",
        "WindowLossName",
        "VALID_PENALTY_METRICS",
        "VALID_QP_SOLVERS",
        "LinearConstraints",
        "GaussianLinearPrior",
        "ConicRiskConstraint",
        "ConicDiagnostics",
        "WindowResult",
        "compute_sample_weights",
        "compute_kish_effective_sample_size",
        "build_gaussian_prior_matrices",
        "compute_gaussian_prior_tensions",
        "psd_sqrt_factor",
        "build_turnover_penalty_matrix",
        "build_qp_matrices",
    ):
        assert hasattr(pi, symbol), f"Missing top-level export: {symbol}"


def test_linear_constraints_valid_empty_equalities_and_empty_inequalities() -> None:
    a_eq = np.ones((1, 4), dtype=np.float64)
    b_eq = np.array([1.0], dtype=np.float64)
    g_ineq = -np.eye(4, dtype=np.float64)
    h_ineq = np.zeros(4, dtype=np.float64)

    cons = LinearConstraints(A_eq=a_eq, b_eq=b_eq, G_ineq=g_ineq, h_ineq=h_ineq)
    a_eq[0, 0] = 999.0
    assert cons.A_eq[0, 0] == 1.0
    assert cons.n_assets == 4
    assert cons.max_violation(np.full(4, 0.25)) == pytest.approx(0.0, abs=1e-15)
    assert cons.max_violation(np.array([0.6, 0.6, -0.1, 0.0])) == pytest.approx(0.1, abs=1e-15)

    with pytest.raises(FrozenInstanceError):
        cons.b_eq = np.array([2.0])  # type: ignore[misc]

    # Empty equalities with active inequalities
    ineq_only = LinearConstraints(
        A_eq=np.empty((0, 3), dtype=np.float64),
        b_eq=np.empty((0,), dtype=np.float64),
        G_ineq=np.eye(3, dtype=np.float64),
        h_ineq=np.ones(3, dtype=np.float64),
    )
    assert ineq_only.n_assets == 3
    assert ineq_only.max_violation(np.array([0.5, 1.25, 0.2])) == pytest.approx(0.25, abs=1e-15)

    # Empty inequalities with active equalities
    eq_only = LinearConstraints(
        A_eq=np.ones((1, 3), dtype=np.float64),
        b_eq=np.array([1.0], dtype=np.float64),
        G_ineq=np.empty((0, 3), dtype=np.float64),
        h_ineq=np.empty((0,), dtype=np.float64),
    )
    assert eq_only.n_assets == 3
    assert eq_only.max_violation(np.array([0.5, 0.5, 0.5])) == pytest.approx(0.5, abs=1e-15)

    # Both empty with matching positive asset dimension K == 3
    unconstrained = LinearConstraints(
        A_eq=np.empty((0, 3), dtype=np.float64),
        b_eq=np.empty((0,), dtype=np.float64),
        G_ineq=np.empty((0, 3), dtype=np.float64),
        h_ineq=np.empty((0,), dtype=np.float64),
    )
    assert unconstrained.n_assets == 3
    assert unconstrained.max_violation(np.array([10.0, -5.0, 2.0])) == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize(
    ("a_eq", "b_eq", "g_ineq", "h_ineq", "err_match"),
    [
        # 1D matrix instead of 2D / 2D vector instead of 1D
        (np.ones(4), np.array([1.0]), np.eye(4), np.ones(4), "2D matrices"),
        (np.ones((1, 4)), np.array([[1.0]]), np.eye(4), np.ones(4), "1D vectors"),
        (np.ones((1, 4)), np.array([1.0]), np.ones(4), np.ones(4), "2D matrices"),
        (np.ones((1, 4)), np.array([1.0]), np.eye(4), np.ones((4, 1)), "1D vectors"),
        # Row count mismatches
        (np.ones((2, 4)), np.array([1.0]), np.eye(4), np.ones(4), "A_eq row count"),
        (np.ones((1, 4)), np.array([1.0]), np.eye(3), np.ones(4), "G_ineq row count"),
        # Column mismatch between A_eq and G_ineq
        (np.ones((1, 4)), np.array([1.0]), np.eye(3), np.ones(3), "positive column count"),
        (np.empty((0, 4)), np.empty((0,)), np.eye(3), np.ones(3), "positive column count"),
        # Zero assets (K == 0)
        (np.empty((0, 0)), np.empty((0,)), np.empty((0, 0)), np.empty((0,)), "positive column count"),
        # Non-finite entries (NaN / Inf)
        (np.array([[1.0, np.nan]]), np.array([1.0]), np.eye(2), np.ones(2), "finite"),
        (np.ones((1, 2)), np.array([np.inf]), np.eye(2), np.ones(2), "finite"),
        (np.ones((1, 2)), np.array([1.0]), np.array([[1.0, -np.inf]]), np.ones(1), "finite"),
        (np.ones((1, 2)), np.array([1.0]), np.eye(2), np.array([1.0, np.nan]), "finite"),
    ],
)
def test_linear_constraints_rejects_invalid_shapes_and_non_finite_values(
    a_eq: NDArray[np.float64],
    b_eq: NDArray[np.float64],
    g_ineq: NDArray[np.float64],
    h_ineq: NDArray[np.float64],
    err_match: str,
) -> None:
    with pytest.raises(ValueError, match=err_match):
        LinearConstraints(A_eq=a_eq, b_eq=b_eq, G_ineq=g_ineq, h_ineq=h_ineq)


def test_linear_constraints_max_violation_rejects_invalid_weight_vector() -> None:
    cons = LinearConstraints(
        A_eq=np.ones((1, 3), dtype=np.float64),
        b_eq=np.array([1.0], dtype=np.float64),
        G_ineq=np.eye(3, dtype=np.float64),
        h_ineq=np.ones(3, dtype=np.float64),
    )
    with pytest.raises(ValueError, match="length"):
        cons.max_violation(np.ones(4))
    with pytest.raises(ValueError, match="1D"):
        cons.max_violation(np.ones((3, 1)))
    with pytest.raises(ValueError, match="finite"):
        cons.max_violation(np.array([0.2, np.nan, 0.8]))


def test_gaussian_linear_prior_validation() -> None:
    prior = GaussianLinearPrior(
        name="equity_tilt",
        a_vec=np.array([1.0, 0.0, -1.0], dtype=np.float64),
        target=0.15,
        sigma=0.05,
        sig_eps=0.002,
    )
    assert prior.weight_mult == 1.0

    with pytest.raises(ValueError, match="name"):
        GaussianLinearPrior(name="  ", a_vec=np.ones(2), target=0.0, sigma=0.1, sig_eps=0.01)
    with pytest.raises(ValueError, match="a_vec"):
        GaussianLinearPrior(name="p", a_vec=np.empty(0), target=0.0, sigma=0.1, sig_eps=0.01)
    with pytest.raises(ValueError, match="a_vec"):
        GaussianLinearPrior(name="p", a_vec=np.ones((2, 1)), target=0.0, sigma=0.1, sig_eps=0.01)
    with pytest.raises(ValueError, match="a_vec"):
        GaussianLinearPrior(name="p", a_vec=np.array([1.0, np.nan]), target=0.0, sigma=0.1, sig_eps=0.01)
    with pytest.raises(ValueError, match="target"):
        GaussianLinearPrior(name="p", a_vec=np.ones(2), target=np.inf, sigma=0.1, sig_eps=0.01)
    with pytest.raises(ValueError, match="sigma"):
        GaussianLinearPrior(name="p", a_vec=np.ones(2), target=0.0, sigma=0.0, sig_eps=0.01)
    with pytest.raises(ValueError, match="sig_eps"):
        GaussianLinearPrior(name="p", a_vec=np.ones(2), target=0.0, sigma=0.1, sig_eps=-0.01)
    with pytest.raises(ValueError, match="weight_mult"):
        GaussianLinearPrior(name="p", a_vec=np.ones(2), target=0.0, sigma=0.1, sig_eps=0.01, weight_mult=-0.1)


def test_conic_risk_constraint_and_diagnostics_validation() -> None:
    l_mat = np.diag([0.01, 0.02, 0.03])
    cone = ConicRiskConstraint(
        L_factor=l_mat,
        sigma_cap=0.015,
        w_center=np.array([0.5, 0.3, 0.2]),
        soft_slack_penalty=10.0,
    )
    w_probe = np.array([0.5, 0.3, 0.2])
    assert cone.risk_value(w_probe) == pytest.approx(0.0, abs=1e-15)
    assert cone.violation(w_probe) == pytest.approx(0.0, abs=1e-15)

    w_far = np.array([0.5, 0.3, 1.2])
    assert cone.risk_value(w_far) == pytest.approx(0.03, abs=1e-15)
    assert cone.violation(w_far) == pytest.approx(0.015, abs=1e-15)

    uncentered = ConicRiskConstraint(L_factor=l_mat, sigma_cap=0.05)
    assert uncentered.risk_value(np.array([1.0, 0.0, 0.0])) == pytest.approx(0.01, abs=1e-15)

    with pytest.raises(ValueError, match="length"):
        cone.risk_value(np.ones(2))
    with pytest.raises(ValueError, match="finite"):
        cone.risk_value(np.array([0.5, np.nan, 0.2]))

    invalid_cones: tuple[tuple[dict[str, object], str], ...] = (
        ({"L_factor": np.ones(3), "sigma_cap": 0.01}, "L_factor"),
        ({"L_factor": np.empty((0, 3)), "sigma_cap": 0.01}, "L_factor"),
        ({"L_factor": np.array([[1.0, np.nan]]), "sigma_cap": 0.01}, "L_factor"),
        ({"L_factor": l_mat, "sigma_cap": 0.0}, "sigma_cap"),
        ({"L_factor": l_mat, "sigma_cap": np.nan}, "sigma_cap"),
        ({"L_factor": l_mat, "sigma_cap": 0.01, "w_center": np.ones(2)}, "w_center"),
        ({"L_factor": l_mat, "sigma_cap": 0.01, "w_center": np.array([0.1, np.inf, 0.2])}, "w_center"),
        ({"L_factor": l_mat, "sigma_cap": 0.01, "soft_slack_penalty": 0.0}, "soft_slack_penalty"),
        ({"L_factor": l_mat, "sigma_cap": 0.01, "name": ""}, "name"),
    )
    for bad_kwargs, pattern in invalid_cones:
        with pytest.raises(ValueError, match=pattern):
            ConicRiskConstraint(**bad_kwargs)  # type: ignore[arg-type]

    diag = ConicDiagnostics(
        status="Solved",
        solve_ms=1.25,
        max_cone_violation=0.0,
        max_slack_pct=0.0,
        binding_count=1,
        dual_z_norm=0.42,
        complementarity_residual=1e-13,
    )
    assert diag.to_dict() == {
        "status": "Solved",
        "solve_ms": 1.25,
        "max_cone_violation": 0.0,
        "max_slack_pct": 0.0,
        "binding_count": 1,
        "dual_z_norm": 0.42,
        "complementarity_residual": 1e-13,
    }
    with pytest.raises(ValueError, match="status"):
        ConicDiagnostics(status="", solve_ms=1.0, max_cone_violation=0.0, max_slack_pct=0.0, binding_count=0)
    with pytest.raises(ValueError, match="solve_ms"):
        ConicDiagnostics(status="Solved", solve_ms=-0.1, max_cone_violation=0.0, max_slack_pct=0.0, binding_count=0)
    with pytest.raises(ValueError, match="binding_count"):
        ConicDiagnostics(status="Solved", solve_ms=1.0, max_cone_violation=0.0, max_slack_pct=0.0, binding_count=-1)


def test_window_result_validation() -> None:
    tensions = {"p1": -0.5}
    res = WindowResult(
        weights=np.array([0.4, 0.6]),
        status="Solved",
        solve_ms=0.8,
        primal_violation=1e-14,
        effective_sample_size=25.0,
        prior_tensions=tensions,
        resolved_huber_delta_pct=0.35,
    )
    tensions["p1"] = 999.0
    assert res.prior_tensions["p1"] == -0.5
    assert res.resolved_huber_delta_pct == pytest.approx(0.35)

    res_no_delta = WindowResult(
        weights=np.array([0.5, 0.5]),
        status="Solved",
        solve_ms=0.5,
        primal_violation=0.0,
        effective_sample_size=10.0,
        prior_tensions={},
    )
    assert res_no_delta.resolved_huber_delta_pct is None

    invalid_results: tuple[tuple[dict[str, object], str], ...] = (
        ({"weights": np.empty(0)}, "weights"),
        ({"weights": np.array([0.5, np.nan])}, "weights"),
        ({"status": " "}, "status"),
        ({"solve_ms": -1.0}, "solve_ms"),
        ({"primal_violation": -1e-9}, "primal_violation"),
        ({"effective_sample_size": 0.0}, "effective_sample_size"),
        ({"prior_tensions": {"bad": np.nan}}, "prior_tensions"),
        ({"resolved_huber_delta_pct": 0.0}, "resolved_huber_delta_pct"),
    )
    for bad_kwargs, pattern in invalid_results:
        base: dict[str, object] = {
            "weights": np.array([0.5, 0.5]),
            "status": "Solved",
            "solve_ms": 0.5,
            "primal_violation": 0.0,
            "effective_sample_size": 10.0,
            "prior_tensions": {},
        }
        base.update(bad_kwargs)
        with pytest.raises(ValueError, match=pattern):
            WindowResult(**base)  # type: ignore[arg-type]


def test_sample_weights_and_kish_effective_sample_size() -> None:
    unif = compute_sample_weights(10, halflife_days=None)
    assert unif.shape == (10,)
    assert np.allclose(unif, 0.1)
    assert compute_kish_effective_sample_size(None, 10) == pytest.approx(10.0)
    assert compute_kish_effective_sample_size(unif, 10) == pytest.approx(10.0)

    ewma = compute_sample_weights(15, halflife_days=5.0)
    assert float(np.sum(ewma)) == pytest.approx(1.0, abs=1e-15)
    assert np.all(np.diff(ewma) > 0.0)
    assert ewma[-1] / ewma[-6] == pytest.approx(2.0, rel=1e-14)

    one_hot = np.array([0.0, 0.0, 7.5, 0.0])
    assert compute_kish_effective_sample_size(one_hot, 4) == pytest.approx(1.0, abs=1e-15)

    with pytest.raises(ValueError, match="window_len"):
        compute_sample_weights(0)
    with pytest.raises(ValueError, match="halflife_days"):
        compute_sample_weights(10, halflife_days=0.0)
    with pytest.raises(ValueError, match="halflife_days"):
        compute_sample_weights(10, halflife_days=np.nan)
    with pytest.raises(ValueError, match="window_len"):
        compute_kish_effective_sample_size(None, 0)
    with pytest.raises(ValueError, match="sample_w"):
        compute_kish_effective_sample_size(np.ones(3), 4)
    with pytest.raises(ValueError, match="sample_w"):
        compute_kish_effective_sample_size(np.array([-0.1, 1.1]), 2)
    with pytest.raises(ValueError, match="sample_w"):
        compute_kish_effective_sample_size(np.zeros(3), 3)


def test_gaussian_prior_matrices_and_tensions_exact_scaling() -> None:
    p_active = GaussianLinearPrior(
        name="duration_band",
        a_vec=np.array([1.0, -1.0, 0.0]),
        target=0.20,
        sigma=0.04,
        sig_eps=0.002,
        weight_mult=1.5,
    )
    p_zero = GaussianLinearPrior(
        name="inactive_prior",
        a_vec=np.array([0.0, 0.0, 1.0]),
        target=0.50,
        sigma=0.05,
        sig_eps=0.002,
        weight_mult=0.0,
    )
    p_mat, q_vec = build_gaussian_prior_matrices([p_active, p_zero], 3, w_eff=25.0, return_scale=100.0)
    expected_prec = 1.5 * ((0.002 * 100.0) ** 2) / (25.0 * (0.04**2))
    a = p_active.a_vec
    assert np.allclose(p_mat, 2.0 * expected_prec * np.outer(a, a), atol=1e-15)
    assert np.allclose(q_vec, -2.0 * expected_prec * 0.20 * a, atol=1e-15)

    p_small_w, _ = build_gaussian_prior_matrices([p_active], 3, w_eff=0.4, return_scale=100.0)
    p_unit_w, _ = build_gaussian_prior_matrices([p_active], 3, w_eff=1.0, return_scale=100.0)
    assert np.allclose(p_small_w, p_unit_w, atol=1e-15)

    tensions = compute_gaussian_prior_tensions(np.array([0.5, 0.2, 0.3]), [p_active, p_zero])
    assert tensions["duration_band"] == pytest.approx((0.3 - 0.20) / 0.04, abs=1e-15)
    assert tensions["inactive_prior"] == pytest.approx((0.3 - 0.50) / 0.05, abs=1e-15)

    with pytest.raises(ValueError, match="n_assets"):
        build_gaussian_prior_matrices([p_active], 0, w_eff=10.0)
    with pytest.raises(ValueError, match="w_eff"):
        build_gaussian_prior_matrices([p_active], 3, w_eff=0.0)
    with pytest.raises(ValueError, match="return_scale"):
        build_gaussian_prior_matrices([p_active], 3, w_eff=10.0, return_scale=-1.0)
    with pytest.raises(ValueError, match="length"):
        build_gaussian_prior_matrices([p_active], 4, w_eff=10.0)
    with pytest.raises(ValueError, match="length"):
        compute_gaussian_prior_tensions(np.ones(4), [p_active])
    with pytest.raises(ValueError, match="finite"):
        compute_gaussian_prior_tensions(np.array([0.5, np.nan, 0.5]), [p_active])


def test_psd_sqrt_factor_clips_negative_eigenvalues_and_handles_zero_matrix() -> None:
    vecs = np.linalg.qr(np.array([[1.0, 2.0, 0.5], [-1.0, 0.5, 1.5], [0.2, -1.0, 2.0]]))[0]
    eigs = np.array([0.09, -0.02, 0.04])
    cov_indef = vecs @ np.diag(eigs) @ vecs.T
    cov_psd = vecs @ np.diag(np.maximum(eigs, 0.0)) @ vecs.T

    l_factor = psd_sqrt_factor(cov_indef)
    assert l_factor.shape == (2, 3)
    rng = np.random.default_rng(7)
    for _ in range(10):
        v = rng.normal(size=3)
        assert float(np.sum((l_factor @ v) ** 2)) == pytest.approx(float(v @ cov_psd @ v), abs=1e-13)

    zero_factor = psd_sqrt_factor(np.zeros((4, 4)))
    assert zero_factor.shape == (1, 4)
    assert np.all(zero_factor == 0.0)

    with pytest.raises(ValueError, match="square"):
        psd_sqrt_factor(np.ones((2, 3)))
    with pytest.raises(ValueError, match="finite"):
        psd_sqrt_factor(np.array([[1.0, np.nan], [0.0, 1.0]]))
    with pytest.raises(ValueError, match="tol"):
        psd_sqrt_factor(np.eye(2), tol=-1e-9)


@pytest.mark.parametrize("window_rows", [1, 20])
def test_cov_blend_degenerate_zero_windows_produce_finite_positive_definite_metric(window_rows: int) -> None:
    x_zero = np.zeros((window_rows, 4), dtype=np.float64)
    h_zero = np.zeros((4, 4), dtype=np.float64)
    m_mat = build_turnover_penalty_matrix(h_zero, metric="cov_blend", eta=None, X_win=x_zero)
    assert m_mat.shape == (4, 4)
    assert np.all(np.isfinite(m_mat))
    assert np.allclose(m_mat, 0.05 * np.eye(4), atol=1e-15)
    assert float(np.min(np.linalg.eigvalsh(m_mat))) > 0.0


def test_turnover_penalty_metrics_floors_and_ledoit_wolf_exception_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(42)
    x_win = rng.normal(0.0, 0.01, size=(40, 4))
    xs = x_win * 100.0
    h_mat = (xs.T @ xs) / 40.0

    assert np.allclose(build_turnover_penalty_matrix(h_mat, metric="isotropic"), np.eye(4))
    assert np.allclose(build_turnover_penalty_matrix(h_mat, metric="isotropic", eta=0.3), np.eye(4))

    for metric in ("diag_var", "diag_vol", "cov_blend"):
        m_auto = build_turnover_penalty_matrix(h_mat, metric=metric, eta=None, X_win=x_win)
        assert np.allclose(m_auto, m_auto.T, atol=1e-14)
        assert float(np.min(np.linalg.eigvalsh(m_auto))) > 0.0

    m_var = build_turnover_penalty_matrix(np.diag([0.0, 4.0]), metric="diag_var", eta=0.02)
    assert np.allclose(m_var, np.diag([0.02, 2.0]), atol=1e-15)
    m_vol = build_turnover_penalty_matrix(np.diag([0.0, 4.0]), metric="diag_vol", eta=0.04)
    assert np.allclose(m_vol, np.diag([0.2, np.sqrt(2.0)]), atol=1e-15)

    m_expected = build_turnover_penalty_matrix(h_mat, metric="cov_blend", eta=0.05)

    # Simulate LedoitWolf raising LinAlgError -> clean fallback to 0.05 without blind except
    def _raise_linalg_error(_self: LedoitWolf, _x: NDArray[np.float64]) -> LedoitWolf:
        raise np.linalg.LinAlgError("synthetic SVD non-convergence")

    monkeypatch.setattr(LedoitWolf, "fit", _raise_linalg_error)
    m_fallback = build_turnover_penalty_matrix(h_mat, metric="cov_blend", eta=None, X_win=x_win)
    assert np.allclose(m_fallback, m_expected, atol=1e-15)

    # Simulate LedoitWolf returning non-finite shrinkage_ -> clean fallback to 0.05
    class _NanFitResult:
        shrinkage_ = float("nan")

    monkeypatch.setattr(LedoitWolf, "fit", lambda _self, _x: _NanFitResult())
    m_nan_fallback = build_turnover_penalty_matrix(h_mat, metric="cov_blend", eta=None, X_win=x_win)
    assert np.allclose(m_nan_fallback, m_expected, atol=1e-15)

    with pytest.raises(ValueError, match="penalty_metric"):
        build_turnover_penalty_matrix(h_mat, metric="unknown_metric")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="X_win"):
        build_turnover_penalty_matrix(h_mat, metric="cov_blend", eta=None, X_win=None)
    with pytest.raises(ValueError, match="penalty_blend_eta"):
        build_turnover_penalty_matrix(h_mat, metric="cov_blend", eta=1.2)
    with pytest.raises(ValueError, match="penalty_blend_eta"):
        build_turnover_penalty_matrix(h_mat, metric="isotropic", eta=1.2)
    with pytest.raises(ValueError, match="square"):
        build_turnover_penalty_matrix(np.ones((2, 3)), metric="isotropic")
    with pytest.raises(ValueError, match="finite"):
        build_turnover_penalty_matrix(np.array([[1.0, np.nan], [0.0, 1.0]]), metric="isotropic")
    with pytest.raises(ValueError, match="X_win"):
        build_turnover_penalty_matrix(h_mat, metric="cov_blend", eta=None, X_win=np.zeros((10, 3)))
    with pytest.raises(ValueError, match="X_win"):
        build_turnover_penalty_matrix(
            h_mat,
            metric="cov_blend",
            eta=None,
            X_win=np.full((10, 4), np.nan),
        )
    with pytest.raises(ValueError, match="return_scale"):
        build_turnover_penalty_matrix(h_mat, metric="isotropic", return_scale=0.0)


def test_build_qp_matrices_explicit_vs_auto_w_eff_and_turn_diag_weights() -> None:
    rng = np.random.default_rng(123)
    x_win = rng.normal(0.0, 0.008, size=(25, 3))
    y_win = x_win @ np.array([0.5, 0.3, 0.2]) + rng.normal(0.0, 0.001, size=25)
    sw = compute_sample_weights(25, halflife_days=10.0)
    pw = compute_sample_weights(25, halflife_days=20.0)
    w_prev = np.array([0.4, 0.4, 0.2])
    w_prior = np.array([0.3, 0.4, 0.3])
    td_weights = np.array([1.0, 4.0, 9.0])
    prior = GaussianLinearPrior(
        name="asset0_anchor",
        a_vec=np.array([1.0, 0.0, 0.0]),
        target=0.5,
        sigma=0.05,
        sig_eps=0.002,
    )

    p_auto, q_auto = build_qp_matrices(
        x_win,
        y_win,
        sample_w=sw,
        w_prev=w_prev,
        lam_turn=0.4,
        gamma_prior=0.1,
        w_prior=w_prior,
        penalty_metric="cov_blend",
        penalty_blend_eta=0.2,
        penalty_sample_w=pw,
        turn_diag_weights=td_weights,
        gaussian_priors=[prior],
        effective_sample_size=None,
    )
    kish_w = compute_kish_effective_sample_size(sw, 25)
    p_matching_explicit, q_matching_explicit = build_qp_matrices(
        x_win,
        y_win,
        sample_w=sw,
        w_prev=w_prev,
        lam_turn=0.4,
        gamma_prior=0.1,
        w_prior=w_prior,
        penalty_metric="cov_blend",
        penalty_blend_eta=0.2,
        penalty_sample_w=pw,
        turn_diag_weights=td_weights,
        gaussian_priors=[prior],
        effective_sample_size=kish_w,
    )
    assert np.allclose(p_auto, p_matching_explicit, atol=1e-15)
    assert np.allclose(q_auto, q_matching_explicit, atol=1e-15)

    p_no_gp, _ = build_qp_matrices(
        x_win,
        y_win,
        sample_w=sw,
        w_prev=w_prev,
        lam_turn=0.4,
        gamma_prior=0.1,
        w_prior=w_prior,
        penalty_metric="cov_blend",
        penalty_blend_eta=0.2,
        penalty_sample_w=pw,
        turn_diag_weights=td_weights,
    )
    p_double_w, _ = build_qp_matrices(
        x_win,
        y_win,
        sample_w=sw,
        w_prev=w_prev,
        lam_turn=0.4,
        gamma_prior=0.1,
        w_prior=w_prior,
        penalty_metric="cov_blend",
        penalty_blend_eta=0.2,
        penalty_sample_w=pw,
        turn_diag_weights=td_weights,
        gaussian_priors=[prior],
        effective_sample_size=2.0 * kish_w,
    )
    assert np.allclose(p_double_w - p_no_gp, 0.5 * (p_auto - p_no_gp), atol=1e-13)

    # Verify D^{1/2} M D^{1/2} congruence formula explicitly
    p_base_turn, _ = build_qp_matrices(
        x_win,
        y_win,
        w_prev=w_prev,
        lam_turn=0.5,
        penalty_metric="cov_blend",
        penalty_blend_eta=0.25,
        ridge_eps=0.0,
    )
    p_zero_turn, _ = build_qp_matrices(x_win, y_win, ridge_eps=0.0)
    m_raw = 0.5 * (p_base_turn - p_zero_turn) / 0.5
    d_half = np.diag(np.sqrt(td_weights))
    p_diag_turn, _ = build_qp_matrices(
        x_win,
        y_win,
        w_prev=w_prev,
        lam_turn=0.5,
        penalty_metric="cov_blend",
        penalty_blend_eta=0.25,
        turn_diag_weights=td_weights,
        ridge_eps=0.0,
    )
    m_scaled = 0.5 * (p_diag_turn - p_zero_turn) / 0.5
    assert np.allclose(m_scaled, d_half @ m_raw @ d_half, atol=1e-13)

    p_def_prior, q_def_prior = build_qp_matrices(x_win, y_win, gamma_prior=0.25)
    p_exp_prior, q_exp_prior = build_qp_matrices(x_win, y_win, gamma_prior=0.25, w_prior=np.full(3, 1.0 / 3.0))
    assert np.allclose(p_def_prior, p_exp_prior, atol=1e-15)
    assert np.allclose(q_def_prior, q_exp_prior, atol=1e-15)


def test_build_qp_matrices_rejects_invalid_inputs() -> None:
    x_ok = np.ones((5, 3), dtype=np.float64) * 0.01
    y_ok = np.ones(5, dtype=np.float64) * 0.01

    with pytest.raises(ValueError, match="X_win"):
        build_qp_matrices(np.empty((0, 3)), np.empty(0))
    with pytest.raises(ValueError, match="X_win"):
        build_qp_matrices(np.ones(5), y_ok)
    with pytest.raises(ValueError, match="X_win"):
        build_qp_matrices(np.array([[0.01, np.nan, 0.01]]), np.array([0.01]))
    with pytest.raises(ValueError, match="y_win"):
        build_qp_matrices(x_ok, np.ones(4))
    with pytest.raises(ValueError, match="y_win"):
        build_qp_matrices(x_ok, np.array([0.01, 0.01, np.inf, 0.01, 0.01]))
    with pytest.raises(ValueError, match="lam_turn"):
        build_qp_matrices(x_ok, y_ok, lam_turn=-0.1)
    with pytest.raises(ValueError, match="gamma_prior"):
        build_qp_matrices(x_ok, y_ok, gamma_prior=-0.1)
    with pytest.raises(ValueError, match="return_scale"):
        build_qp_matrices(x_ok, y_ok, return_scale=0.0)
    with pytest.raises(ValueError, match="ridge_eps"):
        build_qp_matrices(x_ok, y_ok, ridge_eps=-1e-12)
    with pytest.raises(ValueError, match="penalty_metric"):
        build_qp_matrices(x_ok, y_ok, penalty_metric="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="penalty_blend_eta"):
        build_qp_matrices(x_ok, y_ok, penalty_blend_eta=-0.01)
    with pytest.raises(ValueError, match="effective_sample_size"):
        build_qp_matrices(x_ok, y_ok, effective_sample_size=0.0)
    with pytest.raises(ValueError, match="w_prev"):
        build_qp_matrices(x_ok, y_ok, w_prev=np.ones(2), lam_turn=0.5)
    with pytest.raises(ValueError, match="w_prior"):
        build_qp_matrices(x_ok, y_ok, w_prior=np.array([0.3, np.nan, 0.4]), gamma_prior=0.1)
    with pytest.raises(ValueError, match="turn_diag_weights"):
        build_qp_matrices(x_ok, y_ok, lam_turn=0.0, turn_diag_weights=np.array([1.0, 0.0, 1.0]))
    with pytest.raises(ValueError, match="penalty_sample_w"):
        build_qp_matrices(x_ok, y_ok, lam_turn=0.0, penalty_sample_w=np.ones(4))


@given(
    x_win=hnp.arrays(np.float64, (30, 4), elements=st.floats(-0.05, 0.05, allow_nan=False, allow_infinity=False)),
    y_win=hnp.arrays(np.float64, (30,), elements=st.floats(-0.05, 0.05, allow_nan=False, allow_infinity=False)),
    halflife=st.floats(5.0, 90.0, allow_nan=False, allow_infinity=False),
)
def test_property_qp_matrices_are_symmetric_psd_and_kish_bounded(
    x_win: NDArray[np.float64], y_win: NDArray[np.float64], halflife: float
) -> None:
    sw = compute_sample_weights(len(y_win), halflife_days=halflife)
    w_eff = compute_kish_effective_sample_size(sw, len(y_win))
    assert 1.0 <= w_eff <= float(len(y_win)) + 1e-12
    p_mat, q_vec = build_qp_matrices(
        x_win, y_win, sample_w=sw, w_prev=np.full(4, 0.25), lam_turn=0.5, penalty_metric="cov_blend"
    )
    assert np.allclose(p_mat, p_mat.T, atol=1e-12)
    assert float(np.min(np.linalg.eigvalsh(p_mat))) > 0.0
    assert np.all(np.isfinite(q_vec))


@given(
    a_mat=hnp.arrays(np.float64, (4, 4), elements=st.floats(-0.2, 0.2, allow_nan=False, allow_infinity=False)),
    vec=hnp.arrays(np.float64, (4,), elements=st.floats(-1.0, 1.0, allow_nan=False, allow_infinity=False)),
)
def test_property_psd_sqrt_factor_reproduces_quadratic_form(
    a_mat: NDArray[np.float64], vec: NDArray[np.float64]
) -> None:
    cov = a_mat.T @ a_mat
    l_fac = psd_sqrt_factor(cov, tol=1e-15)
    lhs = float(np.sum((l_fac @ vec) ** 2))
    rhs = float(vec @ cov @ vec)
    assert lhs == pytest.approx(rhs, abs=1e-12)


def test_normalize_sample_weights_rejects_ieee754_sum_overflow() -> None:
    overflow_w = np.array([1e308, 1e308], dtype=np.float64)
    with pytest.raises(ValueError, match="sample_w"):
        compute_kish_effective_sample_size(overflow_w, 2)
    with pytest.raises(ValueError, match="sample_w"):
        build_qp_matrices(np.zeros((2, 2)), np.zeros(2), sample_w=overflow_w)
    with pytest.raises(ValueError, match="penalty_sample_w"):
        build_qp_matrices(
            np.zeros((2, 2)),
            np.zeros(2),
            w_prev=np.array([0.5, 0.5]),
            lam_turn=0.1,
            penalty_sample_w=overflow_w,
        )


def test_rejects_bool_scalars_float_for_int_and_non_numeric_array_dtypes() -> None:
    # Boolean scalars masquerading as integers or floats
    with pytest.raises(ValueError, match="window_len"):
        compute_sample_weights(True)
    with pytest.raises(ValueError, match="halflife_days"):
        compute_sample_weights(5, halflife_days=True)
    with pytest.raises(ValueError, match="window_len"):
        compute_kish_effective_sample_size(None, True)
    with pytest.raises(ValueError, match="n_assets"):
        build_gaussian_prior_matrices([], True, w_eff=10.0)
    with pytest.raises(ValueError, match="w_eff"):
        build_gaussian_prior_matrices([], 2, w_eff=True)
    with pytest.raises(ValueError, match="target"):
        GaussianLinearPrior(name="p", a_vec=np.ones(2), target=False, sigma=0.1, sig_eps=0.01)
    with pytest.raises(ValueError, match="sigma"):
        GaussianLinearPrior(name="p", a_vec=np.ones(2), target=0.0, sigma=True, sig_eps=0.01)
    with pytest.raises(ValueError, match="weight_mult"):
        GaussianLinearPrior(
            name="p",
            a_vec=np.ones(2),
            target=0.0,
            sigma=0.1,
            sig_eps=0.01,
            weight_mult=np.bool_(True),  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="solve_ms"):
        ConicDiagnostics(status="Solved", solve_ms=False, max_cone_violation=0.0, max_slack_pct=0.0, binding_count=0)
    with pytest.raises(ValueError, match="binding_count"):
        ConicDiagnostics(status="Solved", solve_ms=0.1, max_cone_violation=0.0, max_slack_pct=0.0, binding_count=True)
    with pytest.raises(ValueError, match="tol"):
        psd_sqrt_factor(np.eye(2), tol=False)
    with pytest.raises(ValueError, match="penalty_blend_eta"):
        build_turnover_penalty_matrix(np.eye(2), metric="cov_blend", eta=True)
    with pytest.raises(ValueError, match="lam_turn"):
        build_qp_matrices(np.zeros((3, 2)), np.zeros(3), lam_turn=False)
    with pytest.raises(ValueError, match="prior_tensions"):
        WindowResult(
            weights=np.array([0.5, 0.5]),
            status="Solved",
            solve_ms=0.1,
            primal_violation=0.0,
            effective_sample_size=5.0,
            prior_tensions={"k": True},
        )

    # Floats passed to integer-count parameters and non-str text fields
    with pytest.raises(ValueError, match="window_len"):
        compute_sample_weights(2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="window_len"):
        compute_kish_effective_sample_size(None, 2.9)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_assets"):
        build_gaussian_prior_matrices([], 2.9, w_eff=10.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="binding_count"):
        ConicDiagnostics(
            status="Solved",
            solve_ms=0.1,
            max_cone_violation=0.0,
            max_slack_pct=0.0,
            binding_count=1.5,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="name"):
        GaussianLinearPrior(
            name=123,  # type: ignore[arg-type]
            a_vec=np.ones(2),
            target=0.0,
            sigma=0.1,
            sig_eps=0.01,
        )

    # Non-numeric array dtypes (bool, complex, str)
    bool_vec = np.array([True, False])
    complex_mat = np.array([[1.0 + 1.0j, 0.0], [0.0, 1.0]])
    str_vec = np.array(["0.5", "0.5"])
    with pytest.raises(ValueError, match="dtype"):
        GaussianLinearPrior(name="p", a_vec=bool_vec, target=0.0, sigma=0.1, sig_eps=0.01)
    with pytest.raises(ValueError, match="dtype"):
        psd_sqrt_factor(complex_mat)
    with pytest.raises(ValueError, match="dtype"):
        WindowResult(
            weights=str_vec,
            status="Solved",
            solve_ms=0.1,
            primal_violation=0.0,
            effective_sample_size=5.0,
            prior_tensions={},
        )
    with pytest.raises(ValueError, match="dtype"):
        LinearConstraints(
            A_eq=np.array([[True, True]]),
            b_eq=np.array([1.0]),
            G_ineq=np.eye(2),
            h_ineq=np.ones(2),
        )
    with pytest.raises(ValueError, match="dtype"):
        build_qp_matrices(np.array([[True, False], [False, True]]), np.zeros(2))


def test_assemble_regularization_terms_shared_helper_exact_parity() -> None:
    rng = np.random.default_rng(99)
    x_win = rng.normal(0.0, 0.01, size=(20, 3))
    raw_sw = compute_sample_weights(20, halflife_days=10.0)
    sw = _normalize_sample_weights(raw_sw, 20, name="sample_w")
    xw = x_win * np.sqrt(sw)[:, None]
    h_fit = (100.0**2) * (xw.T @ xw)
    w_prev = np.array([0.5, 0.3, 0.2])
    w_prior = np.array([0.3, 0.4, 0.3])
    td = np.array([1.0, 2.0, 4.0])
    prior = GaussianLinearPrior("p0", np.array([1.0, -1.0, 0.0]), 0.1, 0.05, 0.002)

    p_reg, q_reg = _assemble_regularization_terms(
        x_win,
        h_fit,
        sample_w=sw,
        w_prev=w_prev,
        lam_turn=0.6,
        gamma_prior=0.2,
        w_prior=w_prior,
        penalty_metric="cov_blend",
        penalty_blend_eta=0.25,
        turn_diag_weights=td,
        gaussian_priors=[prior],
        return_scale=100.0,
    )
    p_qp, q_qp = build_qp_matrices(
        x_win,
        np.zeros(20),
        sample_w=raw_sw,
        w_prev=w_prev,
        lam_turn=0.6,
        gamma_prior=0.2,
        w_prior=w_prior,
        penalty_metric="cov_blend",
        penalty_blend_eta=0.25,
        turn_diag_weights=td,
        gaussian_priors=[prior],
        return_scale=100.0,
        ridge_eps=0.0,
    )
    assert np.allclose(0.5 * (p_reg + p_reg.T), p_qp - 2.0 * h_fit, atol=1e-13)
    assert float(np.max(np.abs(q_reg - q_qp))) == 0.0


def test_stage_1_2b_reexports_and_infeasible_policies() -> None:
    assert VALID_INFEASIBLE_POLICIES == ("raise", "carry_forward")
    for symbol in (
        "FloatArray",
        "IntArray",
        "InfeasiblePolicy",
        "VALID_INFEASIBLE_POLICIES",
        "ResidualDiagnostics",
        "LmHacResult",
        "RollingStepContext",
        "RollingStepSpec",
        "RollingResult",
        "StepAdapter",
    ):
        assert hasattr(pi, symbol), f"Missing Stage 1.2b top-level export: {symbol}"


def test_residual_diagnostics_and_lm_hac_result_validation_and_immutability() -> None:
    diag = ResidualDiagnostics(
        r2=0.96,
        r2_adj=0.95,
        tracking_error_bps=4.2,
        excess_kurtosis=1.1,
        acf=(0.15, -0.04, 0.01),
    )
    assert diag.acf == (0.15, -0.04, 0.01)
    with pytest.raises(FrozenInstanceError):
        diag.r2 = 0.5  # type: ignore[misc]

    for bad_diag, match in (
        ({"r2": np.nan}, "r2"),
        ({"r2_adj": True}, "r2_adj"),
        ({"tracking_error_bps": -0.1}, "tracking_error_bps"),
        ({"excess_kurtosis": np.inf}, "excess_kurtosis"),
        ({"acf": "not_a_seq"}, "acf"),
        ({"acf": (0.1, np.nan)}, "acf"),
        ({"acf": (False,)}, "acf"),
    ):
        base_diag: dict[str, object] = {
            "r2": 0.9,
            "r2_adj": 0.88,
            "tracking_error_bps": 3.0,
            "excess_kurtosis": 0.0,
            "acf": (0.1,),
        }
        base_diag.update(bad_diag)
        with pytest.raises(ValueError, match=match):
            ResidualDiagnostics(**cast(Any, base_diag))

    raw_shift = np.array([0.05, -0.05, 0.0], dtype=np.float64)
    lm_res = LmHacResult(
        detected=True,
        p_value=0.0004,
        lm_stat=18.5,
        effective_df=2.4,
        estimated_shift=raw_shift,
    )
    raw_shift[0] = 99.0
    assert lm_res.estimated_shift[0] == pytest.approx(0.05)
    assert lm_res.estimated_shift.flags.writeable is False
    with pytest.raises(ValueError, match="read-only"):
        lm_res.estimated_shift[0] = 1.0

    for bad_lm, match in (
        ({"detected": 1}, "detected"),
        ({"p_value": 1.05}, "p_value"),
        ({"p_value": -0.01}, "p_value"),
        ({"p_value": True}, "p_value"),
        ({"lm_stat": -0.1}, "lm_stat"),
        ({"lm_stat": np.nan}, "lm_stat"),
        ({"effective_df": 0.99}, "effective_df"),
        ({"estimated_shift": np.empty(0)}, "estimated_shift"),
        ({"estimated_shift": np.array([0.1, np.nan])}, "estimated_shift"),
    ):
        base_lm: dict[str, object] = {
            "detected": False,
            "p_value": 0.5,
            "lm_stat": 1.2,
            "effective_df": 2.0,
            "estimated_shift": np.zeros(3, dtype=np.float64),
        }
        base_lm.update(bad_lm)
        with pytest.raises(ValueError, match=match):
            LmHacResult(**cast(Any, base_lm))


def test_rolling_step_context_and_spec_validation_and_readonly_views() -> None:
    x_full = np.ones((10, 3), dtype=np.float64) * 0.01
    y_full = np.ones(10, dtype=np.float64) * 0.01
    w_prev_src = np.array([0.5, 0.3, 0.2], dtype=np.float64)
    w_hist_src = np.array([0.4, 0.4, 0.2], dtype=np.float64)

    ctx = RollingStepContext(
        step_index=1,
        period_start=5,
        period_end=10,
        X_history=x_full,
        y_history=y_full,
        w_prev=w_prev_src,
        weights_history=(w_hist_src,),
        resolved_huber_delta_pct=0.25,
    )
    # Caller's arrays stay writeable while context views are strictly read-only
    assert x_full.flags.writeable is True
    assert y_full.flags.writeable is True
    assert ctx.X_history.flags.writeable is False
    assert ctx.y_history.flags.writeable is False
    assert ctx.w_prev is not None
    assert ctx.w_prev.flags.writeable is False
    assert ctx.weights_history[0].flags.writeable is False
    w_prev_src[0] = 9.0
    w_hist_src[0] = 9.0
    assert ctx.w_prev[0] == pytest.approx(0.5)
    assert ctx.weights_history[0][0] == pytest.approx(0.4)

    with pytest.raises(ValueError, match="read-only"):
        ctx.X_history[0, 0] = 2.0
    with pytest.raises(ValueError, match="read-only"):
        ctx.y_history[0] = 2.0

    ctx_minimal = RollingStepContext(
        step_index=0,
        period_start=0,
        period_end=10,
        X_history=x_full,
        y_history=y_full,
        w_prev=None,
        weights_history=(),
        resolved_huber_delta_pct=None,
    )
    assert ctx_minimal.w_prev is None
    assert ctx_minimal.resolved_huber_delta_pct is None

    for bad_ctx, match in (
        ({"step_index": -1}, "step_index"),
        ({"step_index": True}, "step_index"),
        ({"period_start": 10, "period_end": 10}, "period_start"),
        ({"period_start": 8, "period_end": 6}, "period_start"),
        ({"period_end": 8}, "X_history"),
        ({"y_history": np.ones(9)}, "y_history"),
        ({"w_prev": np.ones(2)}, "w_prev"),
        ({"weights_history": "bad"}, "weights_history"),
        ({"weights_history": (np.ones(2),)}, "weights_history"),
        ({"resolved_huber_delta_pct": 0.0}, "resolved_huber_delta_pct"),
    ):
        base_ctx: dict[str, object] = {
            "step_index": 0,
            "period_start": 0,
            "period_end": 10,
            "X_history": x_full,
            "y_history": y_full,
            "w_prev": None,
            "weights_history": (),
            "resolved_huber_delta_pct": None,
        }
        base_ctx.update(bad_ctx)
        with pytest.raises(ValueError, match=match):
            RollingStepContext(**cast(Any, base_ctx))

    default_spec = RollingStepSpec()
    assert default_spec.X_fit is None
    assert default_spec.penalty_blend_eta is None
    assert default_spec.recompute_auto_huber_delta is False

    cons3 = LinearConstraints(
        A_eq=np.ones((1, 3), dtype=np.float64),
        b_eq=np.array([1.0], dtype=np.float64),
        G_ineq=-np.eye(3, dtype=np.float64),
        h_ineq=np.zeros(3, dtype=np.float64),
    )
    gp3 = GaussianLinearPrior("g", np.array([1.0, 0.0, 0.0]), 0.3, 0.05, 0.01)
    cc3 = ConicRiskConstraint(np.eye(3, dtype=np.float64), 0.5)
    full_spec = RollingStepSpec(
        X_fit=x_full,
        y_fit=y_full,
        sample_w=np.full(10, 0.1, dtype=np.float64),
        constraints=cons3,
        lam_turn=0.5,
        penalty_blend_eta=0.12,
        w_prior=np.array([0.4, 0.3, 0.3]),
        gamma_prior=0.02,
        turn_diag_weights=np.array([1.0, 2.0, 1.0]),
        gaussian_priors=[gp3],
        conic_constraints=[cc3],
        delta_pct=0.35,
        recompute_auto_huber_delta=True,
        effective_sample_size=8.5,
    )
    assert isinstance(full_spec.gaussian_priors, tuple)
    assert isinstance(full_spec.conic_constraints, tuple)
    vec_delta_spec = RollingStepSpec(delta_pct=np.full(5, 0.25, dtype=np.float64))
    assert isinstance(vec_delta_spec.delta_pct, np.ndarray)
    assert vec_delta_spec.delta_pct.flags.writeable is False

    cons2 = LinearConstraints(
        A_eq=np.ones((1, 2), dtype=np.float64),
        b_eq=np.array([1.0], dtype=np.float64),
        G_ineq=-np.eye(2, dtype=np.float64),
        h_ineq=np.zeros(2, dtype=np.float64),
    )
    gp2 = GaussianLinearPrior("g2", np.array([1.0, 0.0]), 0.3, 0.05, 0.01)
    cc2 = ConicRiskConstraint(np.eye(2, dtype=np.float64), 0.5)
    for bad_spec, match in (
        ({"X_fit": x_full, "y_fit": np.ones(8)}, "y_fit"),
        ({"y_fit": y_full, "sample_w": np.ones(5)}, "sample_w"),
        ({"sample_w": np.array([-0.1, 1.1])}, "sample_w"),
        ({"sample_w": np.zeros(4)}, "sample_w"),
        ({"constraints": "bad"}, "constraints"),
        ({"X_fit": x_full, "constraints": cons2}, "constraints"),
        ({"lam_turn": -0.1}, "lam_turn"),
        ({"penalty_blend_eta": -0.01}, "penalty_blend_eta"),
        ({"penalty_blend_eta": 1.01}, "penalty_blend_eta"),
        ({"penalty_blend_eta": True}, "penalty_blend_eta"),
        ({"penalty_blend_eta": np.nan}, "penalty_blend_eta"),
        ({"gamma_prior": True}, "gamma_prior"),
        ({"X_fit": x_full, "w_prior": np.ones(2)}, "w_prior"),
        ({"turn_diag_weights": np.array([1.0, 0.0, 1.0])}, "turn_diag_weights"),
        ({"gaussian_priors": ["bad"]}, "GaussianLinearPrior"),
        ({"X_fit": x_full, "gaussian_priors": [gp2]}, "GaussianLinearPrior"),
        ({"conic_constraints": ["bad"]}, "ConicRiskConstraint"),
        ({"X_fit": x_full, "conic_constraints": [cc2]}, "ConicRiskConstraint"),
        ({"delta_pct": True}, "delta_pct"),
        ({"delta_pct": 0.0}, "delta_pct"),
        ({"delta_pct": np.array([0.2, -0.1])}, "delta_pct"),
        ({"recompute_auto_huber_delta": 1}, "recompute_auto_huber_delta"),
        ({"effective_sample_size": 0.0}, "effective_sample_size"),
    ):
        with pytest.raises(ValueError, match=match):
            RollingStepSpec(**cast(Any, bad_spec))


def test_rolling_result_validation_single_and_multi_period() -> None:
    diag_in = ResidualDiagnostics(0.95, 0.94, 4.0, 0.2, (0.1, 0.0))
    diag_oos = ResidualDiagnostics(0.91, 0.89, 5.5, 0.4, (0.05, -0.02))

    base_kwargs: dict[str, object] = {
        "period_starts": np.array([21, 42], dtype=np.int64),
        "period_ends": np.array([42, 63], dtype=np.int64),
        "weights": np.array([[0.6, 0.4], [0.5, 0.5]], dtype=np.float64),
        "all_period_starts": np.array([0, 21, 42], dtype=np.int64),
        "all_period_ends": np.array([21, 42, 63], dtype=np.int64),
        "all_weights": np.array([[0.7, 0.3], [0.6, 0.4], [0.5, 0.5]], dtype=np.float64),
        "mean_l1_turnover_pp": 20.0,
        "in_sample_y": np.linspace(-0.01, 0.01, 42, dtype=np.float64),
        "in_sample_y_hat": np.linspace(-0.01, 0.01, 42, dtype=np.float64),
        "in_sample_diagnostics": diag_in,
        "oos_indices": np.arange(42, 63, dtype=np.int64),
        "oos_y": np.linspace(-0.005, 0.005, 21, dtype=np.float64),
        "oos_y_hat": np.linspace(-0.005, 0.005, 21, dtype=np.float64),
        "oos_diagnostics": diag_oos,
        "solve_ms_per_period": np.array([1.1, 1.3], dtype=np.float64),
        "median_solve_ms": 1.2,
        "p95_solve_ms": 1.29,
        "max_primal_violation": 1e-12,
        "infeasible_periods": 0,
        "prior_tensions_per_period": ({"p": 0.2}, {"p": -0.1}),
    }
    res = RollingResult(**cast(Any, base_kwargs))
    assert res.weights.flags.writeable is False
    assert res.period_starts.flags.writeable is False
    assert res.oos_indices.shape == (21,)

    # Single evaluated period (M_eval == 1): empty OOS arrays with oos_diagnostics=None
    single_kwargs = dict(base_kwargs)
    single_kwargs.update(
        {
            "period_starts": np.array([0], dtype=np.int64),
            "period_ends": np.array([21], dtype=np.int64),
            "weights": np.array([[0.6, 0.4]], dtype=np.float64),
            "all_period_starts": np.array([0], dtype=np.int64),
            "all_period_ends": np.array([21], dtype=np.int64),
            "all_weights": np.array([[0.6, 0.4]], dtype=np.float64),
            "mean_l1_turnover_pp": 0.0,
            "oos_indices": np.empty(0, dtype=np.int64),
            "oos_y": np.empty(0, dtype=np.float64),
            "oos_y_hat": np.empty(0, dtype=np.float64),
            "oos_diagnostics": None,
            "solve_ms_per_period": np.array([1.0], dtype=np.float64),
            "prior_tensions_per_period": ({},),
        }
    )
    res_single = RollingResult(**cast(Any, single_kwargs))
    assert res_single.oos_diagnostics is None
    assert res_single.oos_y.shape == (0,)

    for bad_res, match in (
        ({"period_starts": np.array([21.0, 42.0])}, "period_starts"),
        ({"period_starts": np.array([21], dtype=np.int64)}, "period_starts"),
        ({"period_starts": np.array([42, 42], dtype=np.int64)}, "period_starts"),
        ({"all_weights": np.array([[0.6, 0.4]], dtype=np.float64)}, "all_weights"),
        ({"all_period_starts": np.array([21, 21, 42], dtype=np.int64)}, "all_period_starts"),
        ({"in_sample_y_hat": np.zeros(10, dtype=np.float64)}, "in_sample_y_hat"),
        ({"in_sample_diagnostics": "bad"}, "in_sample_diagnostics"),
        ({"oos_y": np.zeros(10, dtype=np.float64)}, "oos_y"),
        ({"oos_diagnostics": "bad"}, "oos_diagnostics"),
        ({"oos_diagnostics": None}, "oos_diagnostics"),
        ({"solve_ms_per_period": np.array([1.0], dtype=np.float64)}, "solve_ms_per_period"),
        ({"solve_ms_per_period": np.array([1.0, -0.1], dtype=np.float64)}, "solve_ms_per_period"),
        ({"infeasible_periods": 4}, "infeasible_periods"),
        ({"prior_tensions_per_period": ({},)}, "prior_tensions_per_period"),
        ({"prior_tensions_per_period": ("bad", {})}, "prior_tensions_per_period"),
    ):
        bad_case = dict(base_kwargs)
        bad_case.update(bad_res)
        with pytest.raises(ValueError, match=match):
            RollingResult(**cast(Any, bad_case))


def test_linear_constraints_from_bounds_ergonomics_and_fail_closed_validation() -> None:
    # 1. Default standard 4-asset simplex
    c_default = LinearConstraints.from_bounds(4)
    assert c_default.n_assets == 4
    np.testing.assert_array_equal(c_default.A_eq, np.ones((1, 4), dtype=np.float64))
    np.testing.assert_array_equal(c_default.b_eq, np.array([1.0], dtype=np.float64))
    np.testing.assert_array_equal(
        c_default.G_ineq,
        np.vstack([-np.eye(4, dtype=np.float64), np.eye(4, dtype=np.float64)]),
    )
    np.testing.assert_array_equal(
        c_default.h_ineq,
        np.concatenate([np.zeros(4, dtype=np.float64), np.ones(4, dtype=np.float64)]),
    )
    assert not any(np.signbit(v) for v in c_default.h_ineq[:4])

    # 2. Funded sleeve + unfunded derivative overlay with sequence & ndarray inputs
    c_overlay = LinearConstraints.from_bounds(
        4,
        lower=[0.0, 0.0, 0.0, -0.15],
        upper=np.array([0.60, 0.60, 0.50, 0.15], dtype=np.float64),
        funded_mask=[True, True, True, False],
        funded_sum=1.0,
    )
    np.testing.assert_array_equal(c_overlay.A_eq, np.array([[1.0, 1.0, 1.0, 0.0]], dtype=np.float64))
    np.testing.assert_array_equal(c_overlay.b_eq, np.array([1.0], dtype=np.float64))
    assert c_overlay.max_violation(np.array([0.40, 0.35, 0.25, -0.10])) == pytest.approx(0.0, abs=1e-15)
    assert c_overlay.max_violation(np.array([0.40, 0.35, 0.25, -0.20])) == pytest.approx(0.05, abs=1e-15)

    # 3. Pure box constraints without equality (funded_sum=None, funded_mask=None)
    c_box = LinearConstraints.from_bounds(3, lower=-0.25, upper=0.75, funded_sum=None)
    assert c_box.A_eq.shape == (0, 3)
    assert c_box.b_eq.shape == (0,)
    assert c_box.max_violation(np.array([-0.25, 0.0, 0.75])) == pytest.approx(0.0, abs=1e-15)

    # 4. Exact boundary sum feasibility (sum(lower[mask]) == funded_sum and sum(upper[mask]) == funded_sum)
    c_tight_low = LinearConstraints.from_bounds(
        3,
        lower=[0.2, 0.3, -0.5],
        upper=[0.5, 0.6, 0.5],
        funded_mask=np.array([True, True, False], dtype=np.bool_),
        funded_sum=0.5,
    )
    assert c_tight_low.max_violation(np.array([0.2, 0.3, 0.1])) == pytest.approx(0.0, abs=1e-15)

    c_tight_high = LinearConstraints.from_bounds(2, lower=0.0, upper=[0.4, 0.6], funded_sum=1.0)
    assert c_tight_high.max_violation(np.array([0.4, 0.6])) == pytest.approx(0.0, abs=1e-15)

    # 5. Exact parity with generate_synthetic_fund().constraints
    ds = pi.generate_synthetic_fund()
    c_syn = LinearConstraints.from_bounds(
        7,
        lower=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.15],
        upper=[1.0, 1.0, 1.0, 1.0, 1.0, 0.45, 0.15],
        funded_mask=ds.funded_mask,
        funded_sum=1.0,
    )
    np.testing.assert_array_equal(c_syn.A_eq, ds.constraints.A_eq)
    np.testing.assert_array_equal(c_syn.b_eq, ds.constraints.b_eq)
    np.testing.assert_array_equal(c_syn.G_ineq, ds.constraints.G_ineq)
    np.testing.assert_array_equal(c_syn.h_ineq, ds.constraints.h_ineq)

    # 6. Fail-closed validations
    with pytest.raises(ValueError, match="n_assets"):
        LinearConstraints.from_bounds(0)
    with pytest.raises(ValueError, match="n_assets"):
        LinearConstraints.from_bounds(True)
    for bad_bound in (
        True,
        np.nan,
        np.inf,
        "bad",
        [0.0],
        [True, 0.0],
        [0.0, np.nan],
        np.array(0.0),
        np.zeros((2, 1)),
        np.zeros(3),
        np.array([True, False]),
    ):
        with pytest.raises(ValueError, match="lower"):
            LinearConstraints.from_bounds(2, lower=cast(Any, bad_bound))
        with pytest.raises(ValueError, match="upper"):
            LinearConstraints.from_bounds(2, upper=cast(Any, bad_bound))

    with pytest.raises(ValueError, match="lower must be <= upper"):
        LinearConstraints.from_bounds(2, lower=[0.0, 0.6], upper=[1.0, 0.5])
    with pytest.raises(ValueError, match="funded_mask must be None when funded_sum is None"):
        LinearConstraints.from_bounds(2, funded_mask=[True, False], funded_sum=None)
    with pytest.raises(ValueError, match="funded_sum"):
        LinearConstraints.from_bounds(2, funded_sum=True)
    with pytest.raises(ValueError, match="funded_sum"):
        LinearConstraints.from_bounds(2, funded_sum=np.nan)

    for bad_mask in (
        "TF",
        [True],
        [1, 0],
        ["True", "False"],
        [False, False],
        np.array([1, 0]),
        np.ones((2, 1), dtype=np.bool_),
        np.array([True], dtype=np.bool_),
        np.zeros(2, dtype=np.bool_),
    ):
        with pytest.raises(ValueError, match="funded_mask"):
            LinearConstraints.from_bounds(2, funded_mask=cast(Any, bad_mask))

    with pytest.raises(ValueError, match="infeasible"):
        LinearConstraints.from_bounds(3, lower=0.0, upper=0.30, funded_sum=1.0)
    with pytest.raises(ValueError, match="infeasible"):
        LinearConstraints.from_bounds(3, lower=0.40, upper=1.0, funded_sum=1.0)


@given(
    low_vec=hnp.arrays(np.float64, (4,), elements=st.floats(-0.3, 0.2, allow_nan=False, allow_infinity=False)),
    span_vec=hnp.arrays(np.float64, (4,), elements=st.floats(0.05, 0.6, allow_nan=False, allow_infinity=False)),
    alpha=st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False),
)
def test_property_from_bounds_constructed_point_is_feasible(
    low_vec: NDArray[np.float64],
    span_vec: NDArray[np.float64],
    alpha: float,
) -> None:
    up_vec = low_vec + span_vec
    mask = np.array([True, True, True, False], dtype=np.bool_)
    w_feas = (1.0 - alpha) * low_vec + alpha * up_vec
    f_sum = float(np.sum(w_feas[mask]))
    cons = LinearConstraints.from_bounds(4, lower=low_vec, upper=up_vec, funded_mask=mask, funded_sum=f_sum)
    assert cons.max_violation(w_feas) <= 1e-12


def test_gaussian_linear_prior_default_none_sig_eps_and_matrix_fail_closed() -> None:
    p_auto = GaussianLinearPrior(
        name="auto_duration",
        a_vec=np.array([1.0, 3.0, 7.0], dtype=np.float64),
        target=3.5,
        sigma=0.25,
    )
    assert p_auto.sig_eps is None
    assert p_auto.weight_mult == 1.0

    p_exp = GaussianLinearPrior(
        name="auto_duration",
        a_vec=np.array([1.0, 3.0, 7.0], dtype=np.float64),
        target=3.5,
        sigma=0.25,
        sig_eps=0.0025,
    )
    p_mat_auto, q_vec_auto = build_gaussian_prior_matrices(
        [p_auto],
        3,
        w_eff=40.0,
        default_sig_eps=0.0025,
    )
    p_mat_exp, q_vec_exp = build_gaussian_prior_matrices([p_exp], 3, w_eff=40.0)
    assert np.array_equal(p_mat_auto, p_mat_exp)
    assert np.array_equal(q_vec_auto, q_vec_exp)

    # Mixed explicit + auto priors inside build_qp_matrices with explicit default_sig_eps
    p_second_exp = GaussianLinearPrior(
        name="cash_anchor",
        a_vec=np.array([1.0, 0.0, 0.0], dtype=np.float64),
        target=0.15,
        sigma=0.05,
        sig_eps=0.004,
    )
    x_win = np.full((12, 3), 0.005, dtype=np.float64)
    y_win = np.full(12, 0.005, dtype=np.float64)
    qp_p_mix, qp_q_mix = build_qp_matrices(
        x_win,
        y_win,
        gaussian_priors=[p_auto, p_second_exp],
        default_sig_eps=0.0025,
    )
    qp_p_ref, qp_q_ref = build_qp_matrices(
        x_win,
        y_win,
        gaussian_priors=[p_exp, p_second_exp],
    )
    assert np.array_equal(qp_p_mix, qp_p_ref)
    assert np.array_equal(qp_q_mix, qp_q_ref)

    # Direct invocation without default_sig_eps fails closed (even when weight_mult == 0.0)
    p_zero_auto = GaussianLinearPrior(
        name="inactive_auto",
        a_vec=np.array([0.0, 1.0, 0.0], dtype=np.float64),
        target=0.2,
        sigma=0.1,
        sig_eps=None,
        weight_mult=0.0,
    )
    with pytest.raises(ValueError, match="sig_eps=None"):
        build_gaussian_prior_matrices([p_auto], 3, w_eff=40.0)
    with pytest.raises(ValueError, match="sig_eps=None"):
        build_gaussian_prior_matrices([p_zero_auto], 3, w_eff=40.0)
    with pytest.raises(ValueError, match="sig_eps=None"):
        build_qp_matrices(x_win, y_win, gaussian_priors=[p_auto])
    for bad_def_sig in (0.0, -0.01, True, np.nan):
        with pytest.raises(ValueError, match="default_sig_eps"):
            build_gaussian_prior_matrices([p_exp], 3, w_eff=40.0, default_sig_eps=cast(Any, bad_def_sig))
        with pytest.raises(ValueError, match="default_sig_eps"):
            build_qp_matrices(x_win, y_win, default_sig_eps=cast(Any, bad_def_sig))
