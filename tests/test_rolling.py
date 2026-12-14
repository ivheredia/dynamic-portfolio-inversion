"""Unit, parity, and Hypothesis causal prefix-invariance tests for multi-period invert_rolling."""

from __future__ import annotations

import inspect
from typing import Any, cast

import hypothesis.strategies as st
import numpy as np
import pytest
from hypothesis import given, settings
from numpy.typing import NDArray

import portfolio_inversion as pi
from portfolio_inversion import (
    ConicRiskConstraint,
    DynamicAdaptationConfig,
    GaussianLinearPrior,
    LinearConstraints,
    RollingResult,
    RollingStepContext,
    RollingStepSpec,
    build_dynamic_step_adapter,
    build_multiday_block_samples,
    build_qp_matrices,
    compute_kish_effective_sample_size,
    compute_sample_weights,
    invert_window,
    resolve_huber_delta,
    solve_qp,
)
from portfolio_inversion.rolling import invert_rolling


def _simplex_constraints(n_assets: int, upper: float = 1.0) -> LinearConstraints:
    a_eq = np.ones((1, n_assets), dtype=np.float64)
    b_eq = np.array([1.0], dtype=np.float64)
    g_ineq = np.vstack([-np.eye(n_assets, dtype=np.float64), np.eye(n_assets, dtype=np.float64)])
    h_ineq = np.concatenate([np.zeros(n_assets, dtype=np.float64), np.full(n_assets, upper, dtype=np.float64)])
    return LinearConstraints(A_eq=a_eq, b_eq=b_eq, G_ineq=g_ineq, h_ineq=h_ineq)


def _synthetic_panel(
    n_obs: int = 168,
    n_assets: int = 4,
    seed: int = 20261213,
) -> tuple[NDArray[np.float64], NDArray[np.float64], LinearConstraints]:
    rng = np.random.default_rng(seed)
    factors = rng.normal(0.0002, 0.009, size=(n_obs, 2))
    loadings = rng.uniform(0.3, 1.2, size=(2, n_assets))
    x_mat = factors @ loadings + rng.normal(0.0, 0.0015, size=(n_obs, n_assets))
    w_true_a = np.full(n_assets, 1.0 / n_assets, dtype=np.float64)
    w_true_b = np.linspace(0.05, 0.45, n_assets, dtype=np.float64)
    w_true_b = w_true_b / np.sum(w_true_b)
    mid = n_obs // 2
    y_vec = np.concatenate([x_mat[:mid] @ w_true_a, x_mat[mid:] @ w_true_b]) + rng.normal(0.0, 0.0004, size=n_obs)
    return np.asarray(x_mat, dtype=np.float64), np.asarray(y_vec, dtype=np.float64), _simplex_constraints(n_assets)


def test_rolling_top_level_reexport() -> None:
    assert hasattr(pi, "invert_rolling")
    assert "invert_rolling" in pi.__all__
    assert pi.invert_rolling is invert_rolling


@settings(max_examples=36, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=20_000),
    loss_mode=st.sampled_from(["l2", "huber"]),
    block_days=st.sampled_from([1, 2]),
    eval_start=st.sampled_from([0, 1]),
    lam_turn=st.floats(min_value=0.05, max_value=2.0, allow_nan=False, allow_infinity=False),
)
def test_invert_rolling_hypothesis_strict_causal_prefix_invariance(
    seed: int,
    loss_mode: Any,
    block_days: int,
    eval_start: int,
    lam_turn: float,
) -> None:
    step = 10
    n_periods = 6
    n_assets = 3
    n_obs = step * n_periods
    rng = np.random.default_rng(seed)
    x_a = rng.normal(0.0, 0.012, size=(n_obs, n_assets))
    w_ref = np.array([0.5, 0.3, 0.2], dtype=np.float64)
    y_a = x_a @ w_ref + rng.normal(0.0, 0.001, size=n_obs)
    cons = _simplex_constraints(n_assets)

    cutoff = 3 * step  # end_2 == period 2 end (0-indexed periods 0, 1, 2 are <= end_2)
    x_b = x_a.copy()
    y_b = y_a.copy()
    x_b[cutoff:] = -x_b[cutoff:] + 50.0
    y_b[cutoff:] = -y_b[cutoff:] - 50.0

    kwargs: dict[str, Any] = {
        "step_days": step,
        "eval_start_period": eval_start,
        "track_start_period": 0,
        "window_days": 25,
        "halflife_days": 12.0,
        "warm_start_days": 20,
        "warm_start_end": step,
        "block_days": block_days,
        "loss": loss_mode,
        "lam_turn": lam_turn,
    }
    res_a = invert_rolling(x_a, y_a, cons, **kwargs)
    res_b = invert_rolling(x_b, y_b, cons, **kwargs)

    assert res_a.all_weights.shape == (n_periods, n_assets)
    max_diff = float(np.max(np.abs(res_a.all_weights[:3] - res_b.all_weights[:3])))
    assert max_diff == 0.0


def test_uniform_grid_variable_boundaries_and_single_eval_period_edge_case() -> None:
    x_mat, y_vec, cons = _synthetic_panel(n_obs=168, n_assets=4, seed=42)
    prior = GaussianLinearPrior(
        name="tilt",
        a_vec=np.array([1.0, -1.0, 0.0, 0.0], dtype=np.float64),
        target=0.0,
        sigma=0.20,
        sig_eps=0.001,
    )

    # 1. Uniform grid: T=168, step_days=21 -> M=8 periods; eval_start_period=4 -> M_eval=4, M_tracked=4
    res_uni = invert_rolling(
        x_mat,
        y_vec,
        cons,
        step_days=21,
        eval_start_period=4,
        window_days=63,
        halflife_days=21.0,
        warm_start_days=84,
        lam_turn=0.4,
        gaussian_priors=(prior,),
    )
    assert isinstance(res_uni, RollingResult)
    assert res_uni.weights.shape == (4, 4)
    assert res_uni.all_weights.shape == (4, 4)
    np.testing.assert_array_equal(res_uni.period_starts, np.array([84, 105, 126, 147], dtype=np.int64))
    np.testing.assert_array_equal(res_uni.period_ends, np.array([105, 126, 147, 168], dtype=np.int64))
    assert res_uni.solve_ms_per_period.shape == (4,)
    assert len(res_uni.prior_tensions_per_period) == 4
    assert all("tilt" in d for d in res_uni.prior_tensions_per_period)
    assert res_uni.in_sample_y.shape == (84,)
    assert res_uni.oos_indices.shape == (63,)
    np.testing.assert_array_equal(res_uni.oos_indices, np.arange(105, 168, dtype=np.int64))
    assert res_uni.oos_diagnostics is not None
    expected_turn = float(np.mean(np.sum(np.abs(np.diff(res_uni.weights, axis=0)), axis=1)) * 100.0)
    assert res_uni.mean_l1_turnover_pp == pytest.approx(expected_turn, abs=1e-12)

    # Verify OOS predictions strictly use previous period's estimated weights w_hat_m on [start_{m+1}, end_{m+1})
    expected_oos_hat = np.concatenate([x_mat[105 + 21 * i : 126 + 21 * i] @ res_uni.weights[i] for i in range(3)])
    np.testing.assert_allclose(res_uni.oos_y_hat, expected_oos_hat, rtol=0.0, atol=1e-15)

    # 2. Variable boundaries with track_start_period=0, eval_start_period=2, warm_start_end=period_ends[0]
    p_ends = [20, 41, 63, 82, 105, 126]
    res_var = invert_rolling(
        x_mat[:126],
        y_vec[:126],
        cons,
        period_ends=p_ends,
        track_start_period=0,
        eval_start_period=2,
        warm_start_days=None,
        warm_start_end=p_ends[0],
        window_days=60,
        lam_turn=0.3,
        gaussian_priors=(prior,),
    )
    assert res_var.all_weights.shape == (6, 4)
    assert res_var.weights.shape == (4, 4)
    np.testing.assert_array_equal(res_var.weights, res_var.all_weights[2:])
    np.testing.assert_array_equal(res_var.all_period_starts, np.array([0, 20, 41, 63, 82, 105], dtype=np.int64))
    np.testing.assert_array_equal(res_var.period_starts, np.array([41, 63, 82, 105], dtype=np.int64))
    assert res_var.solve_ms_per_period.shape == (4,)
    assert len(res_var.prior_tensions_per_period) == 4

    # 3. Non-contiguous explicit period_starts + boundary eval_start_period == M - 1
    res_last = invert_rolling(
        x_mat[:90],
        y_vec[:90],
        cons,
        period_starts=[0, 22, 46, 68],
        period_ends=[20, 43, 66, 90],
        track_start_period=1,
        eval_start_period=3,
        warm_start_days=0,
        loss="huber",
        lam_turn=0.2,
    )
    assert res_last.all_weights.shape == (3, 4)
    assert res_last.weights.shape == (1, 4)
    assert res_last.oos_diagnostics is None
    assert res_last.oos_y.size == 0
    assert res_last.oos_y_hat.size == 0
    assert res_last.oos_indices.size == 0
    assert res_last.mean_l1_turnover_pp == 0.0
    assert res_last.in_sample_y.shape == (22,)


def test_warm_start_w_init_custom_constraints_and_l1_turnover() -> None:
    x_mat, y_vec, cons = _synthetic_panel(n_obs=105, n_assets=3, seed=7)
    w0 = np.array([0.6, 0.25, 0.15], dtype=np.float64)
    tight_cons = _simplex_constraints(3, upper=0.70)

    # Explicit w_init with Huber Auto-MAD calibrated on warm-start slice against w_init
    res_w0 = invert_rolling(
        x_mat,
        y_vec,
        cons,
        eval_start_period=2,
        warm_start_days=42,
        warm_start_constraints=tight_cons,
        w_init=w0,
        window_days=42,
        halflife_days=21.0,
        loss="huber",
        lam_turn=0.5,
    )
    expected_delta = float(resolve_huber_delta(x_mat[:42], y_vec[:42], w0, None)[0])
    sw_first = compute_sample_weights(42, halflife_days=21.0)
    win_first = invert_window(
        x_mat[21:63],
        y_vec[21:63],
        cons,
        loss="huber",
        w_prev=w0,
        lam_turn=0.5,
        delta_pct=expected_delta,
        sample_w=sw_first,
        penalty_metric="cov_blend",
    )
    np.testing.assert_allclose(res_w0.weights[0], win_first.weights, rtol=0.0, atol=1e-14)

    # Warm-start QP parity when w_init is None + L1 turnover path
    res_l1 = invert_rolling(
        x_mat,
        y_vec,
        cons,
        eval_start_period=2,
        warm_start_days=42,
        warm_start_constraints=tight_cons,
        warm_start_ridge=0.02,
        window_days=42,
        halflife_days=None,
        loss="l2",
        penalty_metric="isotropic",
        l1_turnover=0.05,
    )
    p0, q0 = build_qp_matrices(x_mat[:42], y_vec[:42], gamma_prior=0.02)
    w_ws = solve_qp(p0, q0, tight_cons, solver="clarabel")
    win_l1 = invert_window(
        x_mat[21:63],
        y_vec[21:63],
        cons,
        loss="l2",
        w_prev=w_ws,
        l1_turnover=0.05,
        sample_w=compute_sample_weights(42, halflife_days=None),
        penalty_metric="isotropic",
    )
    np.testing.assert_allclose(res_l1.weights[0], win_l1.weights, rtol=0.0, atol=1e-14)

    # Secondary solver parity (scipy_slsqp) across warm-start and rolling L2 windows
    res_slsqp = invert_rolling(
        x_mat,
        y_vec,
        cons,
        eval_start_period=2,
        warm_start_days=42,
        window_days=42,
        loss="l2",
        solver="scipy_slsqp",
        lam_turn=0.4,
    )
    res_clar = invert_rolling(
        x_mat,
        y_vec,
        cons,
        eval_start_period=2,
        warm_start_days=42,
        window_days=42,
        loss="l2",
        solver="clarabel",
        lam_turn=0.4,
    )
    np.testing.assert_allclose(res_slsqp.weights, res_clar.weights, rtol=0.0, atol=1e-6)


def test_block_days_preserve_unblocked_kish_false_vs_true_parity() -> None:
    x_mat, y_vec, cons = _synthetic_panel(n_obs=126, n_assets=4, seed=99)
    prior = GaussianLinearPrior(
        name="duration_anchor",
        a_vec=np.array([0.5, 1.5, 3.0, 5.0], dtype=np.float64),
        target=2.4,
        sigma=0.18,
        sig_eps=0.002,
    )

    res_false = invert_rolling(
        x_mat,
        y_vec,
        cons,
        step_days=21,
        eval_start_period=2,
        window_days=63,
        halflife_days=35.0,
        warm_start_days=42,
        block_days=2,
        preserve_unblocked_kish=False,
        loss="huber",
        lam_turn=0.35,
        gaussian_priors=(prior,),
    )
    res_true = invert_rolling(
        x_mat,
        y_vec,
        cons,
        step_days=21,
        eval_start_period=2,
        window_days=63,
        halflife_days=35.0,
        warm_start_days=42,
        block_days=2,
        preserve_unblocked_kish=True,
        loss="huber",
        lam_turn=0.35,
        gaussian_priors=(prior,),
    )

    # Manually replicate sequential invert_window for both Kish conventions
    p0, q0 = build_qp_matrices(x_mat[:42], y_vec[:42], gamma_prior=0.01)
    w_prev_f = solve_qp(p0, q0, cons, solver="clarabel")
    w_prev_t = w_prev_f.copy()

    for idx, m in enumerate(range(2, 6)):
        end_m = (m + 1) * 21
        start_w = max(0, end_m - 63)
        x_w, y_w = x_mat[start_w:end_m], y_vec[start_w:end_m]
        sw_1d = compute_sample_weights(len(x_w), halflife_days=35.0)
        kish_1d = compute_kish_effective_sample_size(sw_1d, len(x_w))
        x_b, y_b, sw_b = build_multiday_block_samples(x_w, y_w, block_days=2, sample_w=sw_1d)

        wf = invert_window(
            x_b,
            y_b,
            cons,
            loss="huber",
            w_prev=w_prev_f,
            lam_turn=0.35,
            delta_pct=None,
            sample_w=sw_b,
            penalty_metric="cov_blend",
            gaussian_priors=(prior,),
            effective_sample_size=None,
        )
        wt = invert_window(
            x_b,
            y_b,
            cons,
            loss="huber",
            w_prev=w_prev_t,
            lam_turn=0.35,
            delta_pct=None,
            sample_w=sw_b,
            penalty_metric="cov_blend",
            gaussian_priors=(prior,),
            effective_sample_size=kish_1d,
        )
        np.testing.assert_allclose(res_false.weights[idx], wf.weights, rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(res_true.weights[idx], wt.weights, rtol=0.0, atol=1e-14)
        w_prev_f, w_prev_t = wf.weights, wt.weights

    assert float(np.max(np.abs(res_false.weights - res_true.weights))) > 1e-5


def test_step_adapter_readonly_views_and_dynamic_overrides() -> None:
    x_mat, y_vec, cons = _synthetic_panel(n_obs=105, n_assets=3, seed=123)
    seen_steps: list[int] = []

    def _adapter(ctx: RollingStepContext) -> RollingStepSpec:
        seen_steps.append(ctx.step_index)
        assert ctx.X_history.shape == (ctx.period_end, 3)
        assert ctx.y_history.shape == (ctx.period_end,)
        assert ctx.resolved_huber_delta_pct is not None

        with pytest.raises(ValueError, match="read-only"):
            ctx.X_history[0, 0] = 9.0
        with pytest.raises(ValueError, match="read-only"):
            ctx.y_history[0] = 9.0
        if ctx.w_prev is not None:
            with pytest.raises(ValueError, match="read-only"):
                ctx.w_prev[0] = 9.0
        if ctx.weights_history:
            with pytest.raises(ValueError, match="read-only"):
                ctx.weights_history[0][0] = 9.0

        dyn_cons = _simplex_constraints(3, upper=0.65)
        dyn_prior = GaussianLinearPrior(
            name=f"p_{ctx.step_index}",
            a_vec=np.array([1.0, 0.0, -1.0], dtype=np.float64),
            target=0.05,
            sigma=0.25,
            sig_eps=0.001,
        )
        soft_cone = ConicRiskConstraint(
            L_factor=0.01 * np.eye(3, dtype=np.float64),
            sigma_cap=0.008,
            soft_slack_penalty=10.0,
            name="vol_cone",
        )
        if ctx.step_index == 2:
            # Custom truncated window without explicit sample_w + recompute_auto_huber_delta=True
            return RollingStepSpec(
                X_fit=ctx.X_history[-30:],
                y_fit=ctx.y_history[-30:],
                constraints=dyn_cons,
                lam_turn=0.8,
                w_prior=np.array([0.4, 0.3, 0.3], dtype=np.float64),
                gamma_prior=0.05,
                turn_diag_weights=np.array([1.0, 1.5, 2.0], dtype=np.float64),
                gaussian_priors=(dyn_prior,),
                conic_constraints=(soft_cone,),
                recompute_auto_huber_delta=True,
                effective_sample_size=22.0,
            )
        if ctx.step_index == 3:
            # Explicit delta_pct override + explicit sample_w
            sw_c = compute_sample_weights(42, halflife_days=15.0)
            return RollingStepSpec(
                sample_w=sw_c,
                constraints=dyn_cons,
                gaussian_priors=(dyn_prior,),
                delta_pct=0.30,
            )
        return RollingStepSpec()

    res = invert_rolling(
        x_mat,
        y_vec,
        cons,
        step_days=21,
        eval_start_period=1,
        window_days=42,
        warm_start_days=21,
        loss="huber",
        lam_turn=0.2,
        step_adapter=_adapter,
    )
    assert seen_steps == [1, 2, 3, 4]
    assert res.weights.shape == (4, 3)
    assert "p_2" in res.prior_tensions_per_period[1]
    assert "p_3" in res.prior_tensions_per_period[2]
    assert float(np.max(res.weights[1])) <= 0.65 + 1e-7

    # Explicit top-level delta_pct + step_adapter returning non-RollingStepSpec fails closed
    res_fixed_delta = invert_rolling(
        x_mat,
        y_vec,
        cons,
        step_days=21,
        eval_start_period=3,
        delta_pct=0.25,
        block_days=2,
        loss="huber",
    )
    assert res_fixed_delta.weights.shape == (2, 3)

    with pytest.raises(ValueError, match="RollingStepSpec"):
        invert_rolling(x_mat, y_vec, cons, step_adapter=cast(Any, lambda _ctx: {"bad": 1}))


def test_on_infeasible_policies_and_boundary_validations() -> None:
    x_mat, y_vec, cons = _synthetic_panel(n_obs=105, n_assets=3, seed=314)
    # Since w in simplex satisfies ||w||_2 >= 1/sqrt(3) ~ 0.577, ||1.0 * w||_2 <= 0.01 is strictly infeasible!
    impossible_cone = ConicRiskConstraint(
        L_factor=np.eye(3, dtype=np.float64),
        sigma_cap=0.01,
        soft_slack_penalty=None,
        name="impossible_hard_cone",
    )

    def _fail_at_step_2(ctx: RollingStepContext) -> RollingStepSpec:
        if ctx.step_index == 2:
            return RollingStepSpec(conic_constraints=(impossible_cone,))
        return RollingStepSpec()

    # 1. on_infeasible="raise" raises RuntimeError on period m=2
    with pytest.raises(RuntimeError):
        invert_rolling(
            x_mat,
            y_vec,
            cons,
            step_days=21,
            eval_start_period=0,
            warm_start_days=0,
            step_adapter=_fail_at_step_2,
            on_infeasible="raise",
        )

    # 2. on_infeasible="carry_forward" retains w_prev at m=2 and increments infeasible_periods == 1
    res_cf = invert_rolling(
        x_mat,
        y_vec,
        cons,
        step_days=21,
        eval_start_period=0,
        warm_start_days=0,
        step_adapter=_fail_at_step_2,
        on_infeasible="carry_forward",
    )
    assert res_cf.infeasible_periods == 1
    np.testing.assert_array_equal(res_cf.weights[2], res_cf.weights[1])
    assert res_cf.solve_ms_per_period[2] == 0.0
    assert res_cf.prior_tensions_per_period[2] == {}

    # 3. Failing on the very first step with warm_start_days=0 (w_prev is None) raises RuntimeError even in carry_forward
    with pytest.raises(RuntimeError):
        invert_rolling(
            x_mat,
            y_vec,
            cons,
            step_days=21,
            eval_start_period=0,
            warm_start_days=0,
            conic_constraints=(impossible_cone,),
            on_infeasible="carry_forward",
        )

    # 4. Boundary and argument validations
    with pytest.raises(ValueError, match="delta_pct is only supported when loss='huber'"):
        invert_rolling(x_mat, y_vec, cons, loss="l2", delta_pct=0.20)
    with pytest.raises(ValueError, match="delta_pct is only supported when loss='huber'"):
        invert_rolling(
            x_mat,
            y_vec,
            cons,
            loss="l2",
            step_adapter=lambda _ctx: RollingStepSpec(delta_pct=0.20),
        )
    with pytest.raises(ValueError, match="not both"):
        invert_rolling(x_mat, y_vec, cons, step_days=21, period_ends=[21, 42])
    with pytest.raises(ValueError, match="period_starts"):
        invert_rolling(x_mat, y_vec, cons, period_starts=[0, 21])
    with pytest.raises(ValueError, match="step_days"):
        invert_rolling(x_mat[:10], y_vec[:10], cons, step_days=21)
    with pytest.raises(ValueError, match="period_ends"):
        invert_rolling(x_mat, y_vec, cons, period_ends=[21, 21, 42])
    with pytest.raises(ValueError, match="period_ends"):
        invert_rolling(x_mat, y_vec, cons, period_ends=[21, 200])
    with pytest.raises(ValueError, match="period_starts"):
        invert_rolling(x_mat, y_vec, cons, period_starts=[0, 45], period_ends=[25, 45])
    with pytest.raises(ValueError, match="period_starts"):
        invert_rolling(x_mat, y_vec, cons, period_starts=[0, 20], period_ends=[25, 45])
    with pytest.raises(ValueError, match="eval_start_period"):
        invert_rolling(x_mat, y_vec, cons, step_days=21, eval_start_period=5)
    with pytest.raises(ValueError, match="track_start_period"):
        invert_rolling(x_mat, y_vec, cons, step_days=21, eval_start_period=2, track_start_period=3)
    with pytest.raises(ValueError, match="warm_start_end"):
        invert_rolling(x_mat, y_vec, cons, step_days=21, eval_start_period=1, warm_start_end=50)
    with pytest.raises(ValueError, match="constraints"):
        invert_rolling(x_mat, y_vec, cast(Any, "bad"))
    with pytest.raises(ValueError, match="warm_start_constraints"):
        invert_rolling(x_mat, y_vec, cons, warm_start_constraints=_simplex_constraints(2))
    with pytest.raises(ValueError, match="loss"):
        invert_rolling(x_mat, y_vec, cons, loss=cast(Any, "mae"))
    with pytest.raises(ValueError, match="solver"):
        invert_rolling(x_mat, y_vec, cons, loss="huber", solver="scipy_slsqp")
    with pytest.raises(ValueError, match="on_infeasible"):
        invert_rolling(x_mat, y_vec, cons, on_infeasible=cast(Any, "ignore"))
    with pytest.raises(ValueError, match="step_adapter"):
        invert_rolling(x_mat, y_vec, cons, step_adapter=cast(Any, 123))


def test_invert_rolling_ergonomic_defaults_lam_turn_auto_parity_and_validations() -> None:
    sig = inspect.signature(invert_rolling)
    kw_params = [name for name, p in sig.parameters.items() if p.kind == inspect.Parameter.KEYWORD_ONLY]
    assert kw_params == [
        "step_days",
        "period_ends",
        "period_starts",
        "eval_start_period",
        "window_days",
        "halflife_days",
        "block_days",
        "loss",
        "lam_turn",
        "penalty_metric",
        "penalty_blend_eta",
        "delta_pct",
        "gaussian_priors",
        "conic_constraints",
        "adaptation_config",
        "step_adapter",
        "warm_start_days",
        "warm_start_ridge",
        "warm_start_end",
        "warm_start_constraints",
        "w_init",
        "track_start_period",
        "gamma_prior",
        "w_prior",
        "l1_turnover",
        "turn_diag_weights",
        "preserve_unblocked_kish",
        "on_infeasible",
        "solver",
        "return_scale",
    ]
    assert sig.parameters["lam_turn"].default == "auto"
    assert sig.parameters["preserve_unblocked_kish"].default is True
    assert sig.parameters["adaptation_config"].default is None

    x_mat, y_vec, _ = _synthetic_panel(n_obs=252, n_assets=4, seed=2026)
    cons = LinearConstraints.from_bounds(4)
    starts = np.arange(12, dtype=np.int64) * 21
    ends = starts + 21

    # 1. Default lam_turn="auto" (adaptation_config=None) bit-for-bit parity with explicit build_dynamic_step_adapter
    res_auto = invert_rolling(
        x_mat,
        y_vec,
        cons,
        period_starts=starts,
        period_ends=ends,
        eval_start_period=4,
        window_days=84,
        halflife_days=28.0,
        block_days=2,
        warm_start_days=84,
    )
    explicit_cfg = DynamicAdaptationConfig(window_days=84, halflife_days=28.0, block_days=2)
    explicit_adapter = build_dynamic_step_adapter(
        cons,
        period_starts=starts,
        period_ends=ends,
        config=explicit_cfg,
    )
    res_explicit = invert_rolling(
        x_mat,
        y_vec,
        cons,
        period_starts=starts,
        period_ends=ends,
        eval_start_period=4,
        window_days=84,
        halflife_days=28.0,
        block_days=2,
        warm_start_days=84,
        lam_turn=0.0,
        step_adapter=explicit_adapter,
        preserve_unblocked_kish=True,
    )
    assert np.array_equal(res_auto.weights, res_explicit.weights)
    assert np.array_equal(res_auto.oos_y_hat, res_explicit.oos_y_hat)

    # 2. Explicit adaptation_config with lam_turn="auto" bit-for-bit parity
    custom_cfg = DynamicAdaptationConfig(
        window_days=63,
        halflife_days=21.0,
        warm_start_days=42,
        block_days=2,
        cv_recalibration_stride=3,
        cv_lookback_periods=6,
        min_cv_train_periods=3,
        lam_grid=(0.20, 0.80),
        eta_grid=(0.05, 0.25),
        enable_break_gate=False,
    )
    res_cfg_auto = invert_rolling(
        x_mat,
        y_vec,
        cons,
        step_days=21,
        eval_start_period=4,
        window_days=63,
        halflife_days=21.0,
        block_days=2,
        adaptation_config=custom_cfg,
        warm_start_days=84,
    )
    custom_adapter = build_dynamic_step_adapter(
        cons,
        period_starts=starts,
        period_ends=ends,
        config=custom_cfg,
    )
    res_cfg_exp = invert_rolling(
        x_mat,
        y_vec,
        cons,
        step_days=21,
        eval_start_period=4,
        window_days=63,
        halflife_days=21.0,
        block_days=2,
        lam_turn=0.0,
        step_adapter=custom_adapter,
        warm_start_days=84,
    )
    assert np.array_equal(res_cfg_auto.weights, res_cfg_exp.weights)

    # 3. GaussianLinearPrior(..., sig_eps=None) works seamlessly inside invert_rolling
    prior_auto = GaussianLinearPrior(
        name="duration_tilt",
        a_vec=np.array([0.5, 2.0, 4.0, 7.0], dtype=np.float64),
        target=3.0,
        sigma=0.35,
    )
    res_prior_auto = invert_rolling(
        x_mat,
        y_vec,
        cons,
        step_days=21,
        eval_start_period=4,
        window_days=63,
        halflife_days=21.0,
        block_days=2,
        gaussian_priors=(prior_auto,),
        warm_start_days=84,
    )
    assert len(res_prior_auto.prior_tensions_per_period) == 8
    assert all("duration_tilt" in d for d in res_prior_auto.prior_tensions_per_period)

    # 4. preserve_unblocked_kish=True respects custom X_fit design matrix when effective_sample_size=None
    def _stacked_x_fit_adapter(ctx: RollingStepContext) -> RollingStepSpec:
        x_1d = ctx.X_history[-42:]
        y_1d = ctx.y_history[-42:]
        sw_1d = compute_sample_weights(len(x_1d), halflife_days=21.0)
        x_2d, y_2d, sw_2d = build_multiday_block_samples(x_1d, y_1d, block_days=2, sample_w=sw_1d)
        return RollingStepSpec(
            X_fit=np.vstack([x_1d, x_2d]),
            y_fit=np.concatenate([y_1d, y_2d]),
            sample_w=np.concatenate([0.5 * sw_1d, 0.5 * sw_2d]),
            lam_turn=0.35,
            gaussian_priors=(
                GaussianLinearPrior(
                    name="anchor",
                    a_vec=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                    target=0.25,
                    sigma=0.10,
                    sig_eps=0.002,
                ),
            ),
            effective_sample_size=None,
        )

    res_xfit_true = invert_rolling(
        x_mat[:126],
        y_vec[:126],
        cons,
        step_days=21,
        eval_start_period=2,
        window_days=42,
        halflife_days=21.0,
        warm_start_days=42,
        step_adapter=_stacked_x_fit_adapter,
        preserve_unblocked_kish=True,
    )
    res_xfit_false = invert_rolling(
        x_mat[:126],
        y_vec[:126],
        cons,
        step_days=21,
        eval_start_period=2,
        window_days=42,
        halflife_days=21.0,
        warm_start_days=42,
        step_adapter=_stacked_x_fit_adapter,
        preserve_unblocked_kish=False,
    )
    assert np.array_equal(res_xfit_true.weights, res_xfit_false.weights)

    # 5. Fail-closed validation for lam_turn and adaptation_config
    for bad_lam in ("dynamic", "", True, -0.05, np.nan, None):
        with pytest.raises(ValueError, match="lam_turn"):
            invert_rolling(x_mat, y_vec, cons, lam_turn=cast(Any, bad_lam))

    with pytest.raises(ValueError, match="adaptation_config"):
        invert_rolling(x_mat, y_vec, cons, adaptation_config=cast(Any, "invalid_cfg"))
    with pytest.raises(ValueError, match="adaptation_config"):
        invert_rolling(x_mat, y_vec, cons, lam_turn=0.5, adaptation_config=custom_cfg)
    with pytest.raises(ValueError, match="adaptation_config"):
        invert_rolling(
            x_mat,
            y_vec,
            cons,
            lam_turn="auto",
            adaptation_config=custom_cfg,
            step_adapter=lambda _ctx: RollingStepSpec(),
        )
    with pytest.raises(ValueError, match="adaptation_config"):
        invert_rolling(
            x_mat,
            y_vec,
            cons,
            loss="l2",
            lam_turn="auto",
            l1_turnover=0.05,
            adaptation_config=custom_cfg,
        )
    with pytest.raises(ValueError, match="eta_grid"):
        invert_rolling(
            x_mat,
            y_vec,
            cons,
            lam_turn="auto",
            penalty_blend_eta=0.15,
            adaptation_config=custom_cfg,
        )

    # 6. Explicit penalty_blend_eta under lam_turn="auto" (adaptation_config=None) pins eta_grid=(eta_val,)
    res_auto_eta = invert_rolling(
        x_mat,
        y_vec,
        cons,
        step_days=21,
        eval_start_period=4,
        window_days=63,
        halflife_days=21.0,
        block_days=2,
        penalty_blend_eta=0.35,
        warm_start_days=84,
    )
    pinned_eta_cfg = DynamicAdaptationConfig(
        window_days=63,
        halflife_days=21.0,
        block_days=2,
        eta_grid=(0.35,),
    )
    res_pinned_cfg = invert_rolling(
        x_mat,
        y_vec,
        cons,
        step_days=21,
        eval_start_period=4,
        window_days=63,
        halflife_days=21.0,
        block_days=2,
        adaptation_config=pinned_eta_cfg,
        warm_start_days=84,
    )
    assert np.array_equal(res_auto_eta.weights, res_pinned_cfg.weights)
    assert not np.allclose(res_auto_eta.weights, res_prior_auto.weights)
    with pytest.raises(ValueError, match="penalty_blend_eta"):
        invert_rolling(x_mat, y_vec, cons, lam_turn="auto", penalty_blend_eta=1.5)

    # 7. Return-scale invariance under lam_turn="auto" and block_days=1 (+ auto-scaled Gaussian prior)
    auto_p = GaussianLinearPrior(
        name="tilt_p",
        a_vec=np.array([1.0, -1.0, 0.0, 0.0], dtype=np.float64),
        target=0.05,
        sigma=0.20,
        sig_eps=None,
    )
    res_dec = invert_rolling(
        x_mat,
        y_vec,
        cons,
        step_days=21,
        eval_start_period=6,
        window_days=63,
        halflife_days=21.0,
        block_days=1,
        gaussian_priors=(auto_p,),
        warm_start_days=84,
        return_scale=100.0,
    )
    res_pct = invert_rolling(
        100.0 * x_mat,
        100.0 * y_vec,
        cons,
        step_days=21,
        eval_start_period=6,
        window_days=63,
        halflife_days=21.0,
        block_days=1,
        gaussian_priors=(auto_p,),
        warm_start_days=84,
        return_scale=1.0,
    )
    assert float(np.max(np.abs(res_dec.weights - res_pct.weights))) <= 1e-10

    # Zero-residual return_scale floor invariance for auto-scaled prior
    w_exact = np.array([0.40, 0.30, 0.20, 0.10], dtype=np.float64)
    y_exact = x_mat @ w_exact
    res_zero_dec = invert_rolling(
        x_mat[:126],
        y_exact[:126],
        cons,
        step_days=21,
        eval_start_period=2,
        window_days=42,
        block_days=1,
        gaussian_priors=(auto_p,),
        warm_start_days=42,
        return_scale=100.0,
    )
    res_zero_pct = invert_rolling(
        100.0 * x_mat[:126],
        100.0 * y_exact[:126],
        cons,
        step_days=21,
        eval_start_period=2,
        window_days=42,
        block_days=1,
        gaussian_priors=(auto_p,),
        warm_start_days=42,
        return_scale=1.0,
    )
    assert float(np.max(np.abs(res_zero_dec.weights - res_zero_pct.weights))) <= 1e-10


@settings(max_examples=20, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=20_000),
    block_days=st.sampled_from([1, 2]),
    use_custom_cfg=st.booleans(),
    use_auto_prior=st.booleans(),
)
def test_invert_rolling_lam_turn_auto_hypothesis_strict_causal_prefix_invariance(
    seed: int,
    block_days: int,
    use_custom_cfg: bool,
    use_auto_prior: bool,
) -> None:
    step = 10
    n_periods_a = 9
    n_periods_b = 11
    n_assets = 3
    rng = np.random.default_rng(seed)
    x_full = rng.normal(0.0, 0.011, size=(n_periods_b * step, n_assets))
    w_a = np.array([0.5, 0.3, 0.2], dtype=np.float64)
    w_b = np.array([0.15, 0.25, 0.60], dtype=np.float64)
    y_full = np.concatenate([x_full[: 5 * step] @ w_a, x_full[5 * step :] @ w_b]) + rng.normal(
        0.0, 0.0008, size=n_periods_b * step
    )
    cons = LinearConstraints.from_bounds(n_assets)

    cutoff_periods = 7
    cutoff_day = cutoff_periods * step
    x_a = x_full[: n_periods_a * step].copy()
    y_a = y_full[: n_periods_a * step].copy()
    x_b = x_full.copy()
    y_b = y_full.copy()
    x_b[cutoff_day:] = -4.0 * x_b[cutoff_day:] + 30.0
    y_b[cutoff_day:] = -4.0 * y_b[cutoff_day:] - 30.0

    cfg = (
        DynamicAdaptationConfig(
            window_days=30,
            halflife_days=15.0,
            warm_start_days=20,
            block_days=block_days,
            cv_recalibration_stride=2,
            cv_lookback_periods=5,
            min_cv_train_periods=2,
            lam_grid=(0.25, 0.75),
            eta_grid=(0.05, 0.20),
            break_window_days=20,
        )
        if use_custom_cfg
        else None
    )
    priors = (
        (
            GaussianLinearPrior(
                name="auto_p",
                a_vec=np.array([1.0, -1.0, 0.0], dtype=np.float64),
                target=0.10,
                sigma=0.25,
                sig_eps=None,
            ),
        )
        if use_auto_prior
        else ()
    )

    eval_start = 3
    common_kwargs: dict[str, Any] = {
        "step_days": step,
        "eval_start_period": eval_start,
        "window_days": 30,
        "halflife_days": 15.0,
        "block_days": block_days,
        "lam_turn": "auto",
        "gaussian_priors": priors,
        "adaptation_config": cfg,
        "warm_start_days": 30,
    }
    res_a = invert_rolling(x_a, y_a, cons, **common_kwargs)
    res_b = invert_rolling(x_b, y_b, cons, **common_kwargs)
    prefix_eval_count = cutoff_periods - eval_start
    max_diff = float(np.max(np.abs(res_a.weights[:prefix_eval_count] - res_b.weights[:prefix_eval_count])))
    assert max_diff == 0.0
