"""Unit and property-based tests for immutable blackboard types and QP regularization."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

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
    VALID_PENALTY_METRICS,
    VALID_QP_SOLVERS,
    ConicDiagnostics,
    ConicRiskConstraint,
    GaussianLinearPrior,
    LinearConstraints,
    WindowResult,
)


def test_public_reexports_and_literal_registries() -> None:
    assert VALID_PENALTY_METRICS == ("isotropic", "diag_var", "diag_vol", "cov_blend")
    assert VALID_QP_SOLVERS == ("clarabel", "scipy_slsqp", "osqp", "cvxopt")
    for symbol in (
        "PenaltyMetric",
        "QpSolverName",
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

