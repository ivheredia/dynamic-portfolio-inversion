"""Unit, edge-case, and Hypothesis causal prefix-invariance tests for portfolio_inversion.tuning."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from typing import Any, cast

import hypothesis.strategies as st
import numpy as np
import pytest
from hypothesis import given, settings
from numpy.typing import NDArray

import portfolio_inversion as pi
import portfolio_inversion.tuning as tuning_mod
from portfolio_inversion import (
    HUBER_GAUSSIAN_95_EFFICIENCY_K,
    NORMAL_CONSISTENT_MAD_FACTOR,
    DynamicAdaptationConfig,
    GaussianLinearPrior,
    LinearConstraints,
    RegularizationTuningResult,
    RollingStepContext,
    RollingStepSpec,
    build_dynamic_step_adapter,
    build_multiday_block_samples,
    compute_sample_weights,
    estimate_rolling_residual_scale,
    invert_rolling,
    invert_window,
    select_regularization_oos_cv,
)
from portfolio_inversion.tuning import _DynamicAdapterState, _evaluate_break_gate


def _simplex_constraints(n_assets: int) -> LinearConstraints:
    a_eq = np.ones((1, n_assets), dtype=np.float64)
    b_eq = np.array([1.0], dtype=np.float64)
    g_ineq = np.vstack([-np.eye(n_assets, dtype=np.float64), np.eye(n_assets, dtype=np.float64)])
    h_ineq = np.concatenate([np.zeros(n_assets, dtype=np.float64), np.ones(n_assets, dtype=np.float64)])
    return LinearConstraints(A_eq=a_eq, b_eq=b_eq, G_ineq=g_ineq, h_ineq=h_ineq)


def _collinear_panel_with_break(
    *,
    n_periods: int = 12,
    step_days: int = 21,
    break_period: int = 7,
    seed: int = 2026,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], LinearConstraints]:
    rng = np.random.default_rng(seed)
    n_obs = n_periods * step_days
    f1 = rng.normal(0.0, 0.008, size=n_obs)
    f2 = rng.normal(0.0, 0.006, size=n_obs)
    f3 = rng.normal(0.0, 0.010, size=n_obs)
    x_mat = np.column_stack(
        [
            0.20 * f1 + rng.normal(0.0, 0.0005, size=n_obs),
            1.00 * f1 - 0.25 * f2 + rng.normal(0.0, 0.0006, size=n_obs),
            1.05 * f1 + 0.30 * f2 + rng.normal(0.0, 0.0006, size=n_obs),
            0.10 * f1 + 1.00 * f3 + rng.normal(0.0, 0.0010, size=n_obs),
        ]
    )
    w_pre = np.array([0.15, 0.35, 0.35, 0.15], dtype=np.float64)
    w_post = np.array([0.45, 0.10, 0.05, 0.40], dtype=np.float64)
    brk_day = break_period * step_days
    y_clean = np.concatenate([x_mat[:brk_day] @ w_pre, x_mat[brk_day:] @ w_post])
    y_vec = y_clean + rng.normal(0.0, 0.0003, size=n_obs)
    starts = np.arange(n_periods, dtype=np.int64) * step_days
    ends = starts + step_days
    return (
        np.asarray(x_mat, dtype=np.float64),
        np.asarray(y_vec, dtype=np.float64),
        starts,
        ends,
        _simplex_constraints(4),
    )


def test_tuning_top_level_exports_and_sorted_dunder_all() -> None:
    for symbol in (
        "DynamicAdaptationConfig",
        "DynamicPriorBuilder",
        "RegularizationTuningResult",
        "build_dynamic_step_adapter",
        "estimate_rolling_residual_scale",
        "select_regularization_oos_cv",
    ):
        assert hasattr(pi, symbol), f"Missing top-level export: {symbol}"
        assert symbol in pi.__all__, f"Missing __all__ entry: {symbol}"
    assert len(pi.__all__) == len(set(pi.__all__))


def test_regularization_tuning_result_and_dynamic_config_validation() -> None:
    res = RegularizationTuningResult(lam_turn=0.65, penalty_blend_eta=0.12, best_oos_loss=1e-5, n_candidates=9)
    assert res.lam_turn == pytest.approx(0.65)
    assert res.penalty_blend_eta == pytest.approx(0.12)
    assert res.best_oos_loss == pytest.approx(1e-5)
    assert res.n_candidates == 9
    with pytest.raises(FrozenInstanceError):
        res.lam_turn = 1.0  # type: ignore[misc]

    for bad_res, match in (
        ({"lam_turn": -0.01}, "lam_turn"),
        ({"lam_turn": True}, "lam_turn"),
        ({"penalty_blend_eta": -0.01}, "penalty_blend_eta"),
        ({"penalty_blend_eta": 1.01}, "penalty_blend_eta"),
        ({"penalty_blend_eta": False}, "penalty_blend_eta"),
        ({"best_oos_loss": -1e-9}, "best_oos_loss"),
        ({"best_oos_loss": np.nan}, "best_oos_loss"),
        ({"n_candidates": 0}, "n_candidates"),
        ({"n_candidates": True}, "n_candidates"),
    ):
        base_res: dict[str, object] = {
            "lam_turn": 0.5,
            "penalty_blend_eta": 0.1,
            "best_oos_loss": 0.0,
            "n_candidates": 4,
        }
        base_res.update(bad_res)
        with pytest.raises(ValueError, match=match):
            RegularizationTuningResult(**cast(Any, base_res))

    cfg_default = DynamicAdaptationConfig()
    assert cfg_default.window_days == 126
    assert cfg_default.halflife_days == 35.0
    assert cfg_default.warm_start_days == 84
    assert cfg_default.block_days == 2
    assert cfg_default.cv_recalibration_stride == 6
    assert cfg_default.cv_lookback_periods == 12
    assert cfg_default.min_cv_train_periods == 4
    assert cfg_default.lam_grid == (0.35, 0.65, 1.05)
    assert cfg_default.eta_grid == (0.04, 0.12, 0.25)
    assert cfg_default.enable_break_gate is True
    assert cfg_default.break_window_days == 42
    assert cfg_default.break_alpha == 0.005
    assert cfg_default.break_min_l1_shift == 0.14
    assert cfg_default.break_lam_factor == 0.30
    assert cfg_default.fast_break_alpha == 0.02

    cfg_unif = DynamicAdaptationConfig(halflife_days=None, lam_grid=[0.0, 0.5], eta_grid=[0.0, 1.0])  # type: ignore[arg-type]
    assert cfg_unif.halflife_days is None
    assert cfg_unif.lam_grid == (0.0, 0.5)
    assert cfg_unif.eta_grid == (0.0, 1.0)

    for bad_cfg, match in (
        ({"window_days": 0}, "window_days"),
        ({"halflife_days": 0.0}, "halflife_days"),
        ({"warm_start_days": -1}, "warm_start_days"),
        ({"block_days": 0}, "block_days"),
        ({"cv_recalibration_stride": 0}, "cv_recalibration_stride"),
        ({"cv_lookback_periods": 0}, "cv_lookback_periods"),
        ({"min_cv_train_periods": 0}, "min_cv_train_periods"),
        ({"lam_grid": ()}, "lam_grid"),
        ({"lam_grid": "bad"}, "lam_grid"),
        ({"lam_grid": (-0.1,)}, "lam_grid"),
        ({"lam_grid": (True,)}, "lam_grid"),
        ({"eta_grid": ()}, "eta_grid"),
        ({"eta_grid": (1.2,)}, "eta_grid"),
        ({"eta_grid": (-0.1,)}, "eta_grid"),
        ({"enable_break_gate": 1}, "enable_break_gate"),
        ({"break_window_days": 0}, "break_window_days"),
        ({"break_alpha": 0.0}, "break_alpha"),
        ({"break_alpha": 1.0}, "break_alpha"),
        ({"break_alpha": True}, "break_alpha"),
        ({"fast_break_alpha": 0.0}, "fast_break_alpha"),
        ({"fast_break_alpha": 1.0}, "fast_break_alpha"),
        ({"break_min_l1_shift": -0.01}, "break_min_l1_shift"),
        ({"break_lam_factor": -0.01}, "break_lam_factor"),
        ({"break_lam_factor": 1.05}, "break_lam_factor"),
    ):
        with pytest.raises(ValueError, match=match):
            DynamicAdaptationConfig(**cast(Any, bad_cfg))


def test_rolling_step_spec_penalty_blend_eta_override_exact_window_parity() -> None:
    rng = np.random.default_rng(77)
    x_mat = rng.normal(0.0, 0.01, size=(63, 3))
    w_true = np.array([0.5, 0.3, 0.2], dtype=np.float64)
    y_vec = x_mat @ w_true + rng.normal(0.0, 0.001, size=63)
    cons = _simplex_constraints(3)
    w0 = np.array([0.2, 0.4, 0.4], dtype=np.float64)

    etas = {1: 0.02, 2: 0.85}

    def _eta_adapter(ctx: RollingStepContext) -> RollingStepSpec:
        return RollingStepSpec(penalty_blend_eta=etas[ctx.step_index])

    res = invert_rolling(
        x_mat,
        y_vec,
        cons,
        step_days=21,
        eval_start_period=1,
        window_days=42,
        halflife_days=21.0,
        w_init=w0,
        loss="l2",
        lam_turn=0.8,
        penalty_metric="cov_blend",
        penalty_blend_eta=0.50,
        step_adapter=_eta_adapter,
    )
    sw = compute_sample_weights(42, halflife_days=21.0)
    w_p1 = invert_window(
        x_mat[0:42],
        y_vec[0:42],
        cons,
        loss="l2",
        w_prev=w0,
        lam_turn=0.8,
        sample_w=sw,
        penalty_metric="cov_blend",
        penalty_blend_eta=0.02,
    ).weights
    w_p2 = invert_window(
        x_mat[21:63],
        y_vec[21:63],
        cons,
        loss="l2",
        w_prev=w_p1,
        lam_turn=0.8,
        sample_w=sw,
        penalty_metric="cov_blend",
        penalty_blend_eta=0.85,
    ).weights
    np.testing.assert_allclose(res.weights[0], w_p1, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(res.weights[1], w_p2, rtol=0.0, atol=1e-14)


def test_l2_rolling_with_step_adapter_and_zero_top_lam_computes_warm_start_w_prev() -> None:
    x_mat, y_vec, starts, ends, cons = _collinear_panel_with_break(n_periods=6, step_days=21, break_period=4, seed=91)
    seen_first_w_prev: list[NDArray[np.float64] | None] = []

    cfg = DynamicAdaptationConfig(
        window_days=42,
        halflife_days=21.0,
        warm_start_days=21,
        block_days=1,
        enable_break_gate=False,
    )
    dynamic_adapter = build_dynamic_step_adapter(
        cons,
        period_starts=starts,
        period_ends=ends,
        config=cfg,
    )

    def _spying_l2_adapter(ctx: RollingStepContext) -> RollingStepSpec:
        if not seen_first_w_prev:
            seen_first_w_prev.append(None if ctx.w_prev is None else ctx.w_prev.copy())
        return dynamic_adapter(ctx)

    res_warm = invert_rolling(
        x_mat,
        y_vec,
        cons,
        period_starts=starts,
        period_ends=ends,
        eval_start_period=2,
        window_days=42,
        halflife_days=21.0,
        warm_start_days=42,
        loss="l2",
        lam_turn=0.0,
        penalty_metric="cov_blend",
        step_adapter=_spying_l2_adapter,
    )
    assert len(seen_first_w_prev) == 1
    assert seen_first_w_prev[0] is not None
    assert seen_first_w_prev[0].shape == (4,)

    # Whereas warm_start_days=0 must still leave w_prev as None on the first step
    seen_cold_w_prev: list[NDArray[np.float64] | None] = []

    def _spying_cold_adapter(ctx: RollingStepContext) -> RollingStepSpec:
        if not seen_cold_w_prev:
            seen_cold_w_prev.append(ctx.w_prev)
        return dynamic_adapter(ctx)

    res_cold = invert_rolling(
        x_mat,
        y_vec,
        cons,
        period_starts=starts,
        period_ends=ends,
        eval_start_period=2,
        window_days=42,
        halflife_days=21.0,
        warm_start_days=0,
        loss="l2",
        lam_turn=0.0,
        penalty_metric="cov_blend",
        step_adapter=_spying_cold_adapter,
    )
    assert seen_cold_w_prev == [None]
    assert not np.allclose(res_warm.weights[0], res_cold.weights[0])


def test_estimate_rolling_residual_scale_1d_multiday_and_floor() -> None:
    rng = np.random.default_rng(101)
    x_win = rng.normal(0.0, 0.008, size=(50, 3))
    w_ref = np.array([0.4, 0.35, 0.25], dtype=np.float64)
    noise = rng.normal(0.0, 0.0015, size=50)
    y_win = x_win @ w_ref + noise

    sig_1d = estimate_rolling_residual_scale(x_win, y_win, w_ref, block_days=1)
    mad_1d = float(np.median(np.abs(noise - float(np.median(noise)))))
    assert sig_1d == pytest.approx(NORMAL_CONSISTENT_MAD_FACTOR * mad_1d, rel=1e-14)

    sig_2d = estimate_rolling_residual_scale(x_win, y_win, w_ref, block_days=2)
    x_b, y_b, _ = build_multiday_block_samples(x_win, y_win, block_days=2)
    res_b = y_b - x_b @ w_ref
    mad_b = float(np.median(np.abs(res_b - float(np.median(res_b)))))
    assert sig_2d == pytest.approx(NORMAL_CONSISTENT_MAD_FACTOR * mad_b, rel=1e-14)

    # Short window fallback (len(X_win) < block_days): build_multiday_block_samples returns 1d samples unchanged
    sig_short_1d = estimate_rolling_residual_scale(x_win[:3], y_win[:3], w_ref, block_days=1)
    sig_short_4d = estimate_rolling_residual_scale(x_win[:3], y_win[:3], w_ref, block_days=4)
    assert sig_short_4d == pytest.approx(sig_short_1d, rel=1e-14)

    y_exact = x_win @ w_ref
    assert estimate_rolling_residual_scale(x_win, y_exact, w_ref, floor=2.5e-5) == pytest.approx(2.5e-5)

    with pytest.raises(ValueError, match="X_win"):
        estimate_rolling_residual_scale(np.ones(5), y_win, w_ref)
    with pytest.raises(ValueError, match="y_win"):
        estimate_rolling_residual_scale(x_win, np.ones(10), w_ref)
    with pytest.raises(ValueError, match="w_ref"):
        estimate_rolling_residual_scale(x_win, y_win, np.ones(2))
    with pytest.raises(ValueError, match="block_days"):
        estimate_rolling_residual_scale(x_win, y_win, w_ref, block_days=0)
    with pytest.raises(ValueError, match="floor"):
        estimate_rolling_residual_scale(x_win, y_win, w_ref, floor=0.0)


def test_estimate_rolling_residual_scale_asymptotic_gaussian_consistency_across_block_days() -> None:
    rng = np.random.default_rng(2026)
    n_days = 4000
    sigma_daily = 0.0015
    x_win = rng.normal(0.0, 0.006, size=(n_days, 3))
    w_ref = np.array([0.45, 0.35, 0.20], dtype=np.float64)
    y_win = x_win @ w_ref + rng.normal(0.0, sigma_daily, size=n_days)

    for blk in (1, 2, 4, n_days + 500):
        est_sigma = estimate_rolling_residual_scale(x_win, y_win, w_ref, block_days=blk)
        assert abs(est_sigma - sigma_daily) / sigma_daily <= 0.10, (
            f"block_days={blk} yielded {est_sigma:.6e}, expected within +/-10% of {sigma_daily:.6e}"
        )

    # Also verify short-window len(X_win) < block_days Monte Carlo consistency at block_days=4
    short_estimates = [
        estimate_rolling_residual_scale(
            x_win[start : start + 3],
            y_win[start : start + 3],
            w_ref,
            block_days=4,
        )
        for start in range(0, 3900, 3)
    ]
    # Note: 3-point sample MAD expectation for N(0, sigma^2) is ~0.793 * sigma_daily after 1.4826 scaling,
    # whereas under double-division by sqrt(4)=2 it collapsed to ~0.396 * sigma_daily; check parity with 1d:
    short_1d_estimates = [
        estimate_rolling_residual_scale(
            x_win[start : start + 3],
            y_win[start : start + 3],
            w_ref,
            block_days=1,
        )
        for start in range(0, 3900, 3)
    ]
    np.testing.assert_allclose(short_estimates, short_1d_estimates, rtol=0.0, atol=1e-15)


def test_select_regularization_oos_cv_short_fallback_and_regime_discrimination() -> None:
    x_mat, y_vec, starts, ends, cons = _collinear_panel_with_break(n_periods=10, step_days=14, break_period=5, seed=19)

    # Short history (< min_train_periods + 2) returns deterministic midpoint with 0.0 OOS loss
    short_res = select_regularization_oos_cv(
        x_mat[: 5 * 14],
        y_vec[: 5 * 14],
        cons,
        step_days=14,
        lam_grid=(0.10, 0.50, 2.00),
        eta_grid=(0.02, 0.15, 0.40),
        window_days=28,
        warm_start_days=14,
        min_train_periods=4,
    )
    assert short_res == RegularizationTuningResult(
        lam_turn=0.50,
        penalty_blend_eta=0.15,
        best_oos_loss=0.0,
        n_candidates=9,
    )

    # Active walk-forward OOS-CV with step_days matches explicit period_starts/period_ends
    cv_step = select_regularization_oos_cv(
        x_mat,
        y_vec,
        cons,
        step_days=14,
        lam_grid=(0.05, 0.60, 4.00),
        eta_grid=(0.04, 0.20),
        window_days=28,
        halflife_days=14.0,
        warm_start_days=28,
        block_days=2,
        min_train_periods=3,
    )
    cv_bounds = select_regularization_oos_cv(
        x_mat,
        y_vec,
        cons,
        period_starts=starts,
        period_ends=ends,
        lam_grid=(0.05, 0.60, 4.00),
        eta_grid=(0.04, 0.20),
        window_days=28,
        halflife_days=14.0,
        warm_start_days=28,
        block_days=2,
        min_train_periods=3,
    )
    assert cv_step == cv_bounds
    assert cv_step.n_candidates == 6
    assert cv_step.best_oos_loss > 0.0
    # Rapidly shifting weights favor agile turnover penalty over stiff lam=4.0
    assert cv_step.lam_turn < 4.00

    # Verify exact Huber loss formula against midpoint-calibrated common delta
    mid_roll = invert_rolling(
        x_mat,
        y_vec,
        cons,
        period_starts=starts,
        period_ends=ends,
        eval_start_period=3,
        window_days=28,
        halflife_days=14.0,
        warm_start_days=28,
        loss="l2",
        lam_turn=0.60,
        penalty_metric="cov_blend",
        penalty_blend_eta=0.20,
        block_days=2,
    )
    mid_res = mid_roll.oos_y - mid_roll.oos_y_hat
    mid_mad = float(np.median(np.abs(mid_res - float(np.median(mid_res)))))
    common_delta = max(HUBER_GAUSSIAN_95_EFFICIENCY_K * NORMAL_CONSISTENT_MAD_FACTOR * mid_mad, 1e-6)
    best_roll = invert_rolling(
        x_mat,
        y_vec,
        cons,
        period_starts=starts,
        period_ends=ends,
        eval_start_period=3,
        window_days=28,
        halflife_days=14.0,
        warm_start_days=28,
        loss="l2",
        lam_turn=cv_step.lam_turn,
        penalty_metric="cov_blend",
        penalty_blend_eta=cv_step.penalty_blend_eta,
        block_days=2,
    )
    abs_err = np.abs(best_roll.oos_y - best_roll.oos_y_hat)
    expected_huber = float(
        np.mean(np.where(abs_err <= common_delta, 0.5 * (abs_err**2), common_delta * (abs_err - 0.5 * common_delta)))
    )
    assert cv_step.best_oos_loss == pytest.approx(expected_huber, rel=1e-13)

    # Validation failures
    with pytest.raises(ValueError, match="constraints"):
        select_regularization_oos_cv(x_mat, y_vec, cast(Any, "bad"), step_days=14)
    with pytest.raises(ValueError, match="not both"):
        select_regularization_oos_cv(x_mat, y_vec, cons, step_days=14, period_ends=ends)
    with pytest.raises(ValueError, match="lam_grid"):
        select_regularization_oos_cv(x_mat, y_vec, cons, step_days=14, lam_grid=())
    with pytest.raises(ValueError, match="eta_grid"):
        select_regularization_oos_cv(x_mat, y_vec, cons, step_days=14, eta_grid=(1.5,))
    with pytest.raises(ValueError, match="min_train_periods"):
        select_regularization_oos_cv(x_mat, y_vec, cons, step_days=14, min_train_periods=0)
    with pytest.raises(ValueError, match="return_scale"):
        select_regularization_oos_cv(x_mat, y_vec, cons, step_days=14, return_scale=0.0)

    cv_pct = select_regularization_oos_cv(
        100.0 * x_mat,
        100.0 * y_vec,
        cons,
        step_days=14,
        lam_grid=(0.05, 0.60, 4.00),
        eta_grid=(0.04, 0.20),
        window_days=28,
        halflife_days=14.0,
        warm_start_days=28,
        block_days=1,
        min_train_periods=3,
        return_scale=1.0,
    )
    cv_dec_1d = select_regularization_oos_cv(
        x_mat,
        y_vec,
        cons,
        step_days=14,
        lam_grid=(0.05, 0.60, 4.00),
        eta_grid=(0.04, 0.20),
        window_days=28,
        halflife_days=14.0,
        warm_start_days=28,
        block_days=1,
        min_train_periods=3,
        return_scale=100.0,
    )
    assert cv_pct.lam_turn == cv_dec_1d.lam_turn
    assert cv_pct.penalty_blend_eta == cv_dec_1d.penalty_blend_eta


def test_build_dynamic_step_adapter_break_gate_priors_and_edge_branches() -> None:
    x_mat, y_vec, starts, ends, cons = _collinear_panel_with_break(n_periods=16, step_days=21, break_period=8, seed=33)
    recorded_regimes: list[tuple[int, float, bool, float]] = []

    def _prior_builder(
        ctx: RollingStepContext, sig_eps_t: float, is_break_regime: bool
    ) -> tuple[GaussianLinearPrior, ...]:
        assert sig_eps_t > 0.0
        mult = 0.25 if is_break_regime else 1.0
        prior = GaussianLinearPrior(
            name="anchor_0",
            a_vec=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            target=0.25,
            sigma=0.15,
            sig_eps=sig_eps_t,
            weight_mult=mult,
        )
        return (prior,)

    cfg = DynamicAdaptationConfig(
        window_days=84,
        halflife_days=28.0,
        warm_start_days=42,
        block_days=2,
        cv_recalibration_stride=3,
        cv_lookback_periods=6,
        min_cv_train_periods=3,
        lam_grid=(0.40, 0.80),
        eta_grid=(0.05, 0.20),
        enable_break_gate=True,
        break_window_days=42,
        break_alpha=0.01,
        break_min_l1_shift=0.14,
        break_lam_factor=0.25,
        fast_break_alpha=0.02,
    )
    base_adapter = build_dynamic_step_adapter(
        cons,
        period_starts=starts,
        period_ends=ends,
        config=cfg,
        prior_builder=_prior_builder,
    )

    def _spying_adapter(ctx: RollingStepContext) -> RollingStepSpec:
        spec = base_adapter(ctx)
        assert spec.lam_turn is not None
        assert spec.penalty_blend_eta in cfg.eta_grid
        assert spec.recompute_auto_huber_delta is True
        assert spec.gaussian_priors is not None
        assert len(spec.gaussian_priors) == 1
        assert spec.gaussian_priors[0].sig_eps is not None
        is_brk = spec.gaussian_priors[0].weight_mult < 1.0
        recorded_regimes.append((ctx.step_index, spec.lam_turn, is_brk, spec.gaussian_priors[0].sig_eps))
        return spec

    res = invert_rolling(
        x_mat,
        y_vec,
        cons,
        period_starts=starts,
        period_ends=ends,
        eval_start_period=4,
        window_days=cfg.window_days,
        halflife_days=cfg.halflife_days,
        warm_start_days=84,
        loss="huber",
        penalty_metric="cov_blend",
        block_days=cfg.block_days,
        preserve_unblocked_kish=True,
        step_adapter=_spying_adapter,
    )
    assert res.weights.shape == (12, 4)
    # Break at period 8 must trigger break regime and relax lam_turn below min(lam_grid) == 0.40
    break_steps = [step for step, _lam, is_brk, _sig in recorded_regimes if is_brk]
    relaxed_steps = [step for step, lam_val, _brk, _sig in recorded_regimes if lam_val < min(cfg.lam_grid)]
    assert 8 in break_steps
    assert any(s in relaxed_steps for s in (8, 9))
    # Calm early steps before period 8 and late post-cooldown steps return to non-break regime
    assert any(not is_brk for step, _lam, is_brk, _sig in recorded_regimes if step < 8)
    assert any(not is_brk for step, _lam, is_brk, _sig in recorded_regimes if step >= 12)

    # Edge branches: eval_start_period=0 with warm_start_days=0 (w_prev is None on step 0, period_end < break_window_days)
    cfg_short_early = DynamicAdaptationConfig(
        window_days=42,
        warm_start_days=21,
        break_window_days=50,
        enable_break_gate=True,
    )
    adapter_early = build_dynamic_step_adapter(
        cons,
        period_starts=starts[:4],
        period_ends=ends[:4],
        config=cfg_short_early,
        prior_builder=_prior_builder,
    )
    res_early = invert_rolling(
        x_mat[: 4 * 21],
        y_vec[: 4 * 21],
        cons,
        period_starts=starts[:4],
        period_ends=ends[:4],
        eval_start_period=0,
        warm_start_days=0,
        window_days=42,
        loss="l2",
        step_adapter=adapter_early,
    )
    assert res_early.weights.shape == (4, 4)
    assert res_early.prior_tensions_per_period[0] == {}
    assert "anchor_0" in res_early.prior_tensions_per_period[1]

    # Edge branch: enable_break_gate=False and default config=None, prior_builder=None
    adapter_default = build_dynamic_step_adapter(cons, period_starts=starts[:8], period_ends=ends[:8])
    res_default = invert_rolling(
        x_mat[: 8 * 21],
        y_vec[: 8 * 21],
        cons,
        period_starts=starts[:8],
        period_ends=ends[:8],
        eval_start_period=6,
        window_days=84,
        warm_start_days=84,
        loss="huber",
        step_adapter=adapter_default,
    )
    assert res_default.weights.shape == (2, 4)

    cfg_no_gate = DynamicAdaptationConfig(window_days=42, warm_start_days=21, enable_break_gate=False)
    adapter_no_gate = build_dynamic_step_adapter(
        cons,
        period_starts=starts[:5],
        period_ends=ends[:5],
        config=cfg_no_gate,
    )
    res_no_gate = invert_rolling(
        x_mat[: 5 * 21],
        y_vec[: 5 * 21],
        cons,
        period_starts=starts[:5],
        period_ends=ends[:5],
        eval_start_period=2,
        window_days=42,
        warm_start_days=42,
        loss="huber",
        step_adapter=adapter_no_gate,
    )
    assert res_no_gate.weights.shape == (3, 4)

    # Validation errors on build_dynamic_step_adapter
    with pytest.raises(ValueError, match="constraints"):
        build_dynamic_step_adapter(cast(Any, "bad"), period_starts=starts, period_ends=ends)
    with pytest.raises(ValueError, match="period_ends"):
        build_dynamic_step_adapter(cons, period_starts=[0, 21], period_ends=[21, 21])
    with pytest.raises(ValueError, match="period_starts"):
        build_dynamic_step_adapter(cons, period_starts=[0, 15], period_ends=[21, 42])
    with pytest.raises(ValueError, match="config"):
        build_dynamic_step_adapter(cons, period_starts=starts, period_ends=ends, config=cast(Any, "bad"))
    with pytest.raises(ValueError, match="prior_builder"):
        build_dynamic_step_adapter(cons, period_starts=starts, period_ends=ends, prior_builder=cast(Any, 123))
    with pytest.raises(ValueError, match="return_scale"):
        build_dynamic_step_adapter(cons, period_starts=starts, period_ends=ends, return_scale=-1.0)


def test_dynamic_step_adapter_reentrancy_zero_state_leakage_and_negative_cooldown() -> None:
    x_mat, y_vec, starts, ends, cons = _collinear_panel_with_break(n_periods=14, step_days=21, break_period=8, seed=33)
    cfg = DynamicAdaptationConfig(
        window_days=84,
        halflife_days=28.0,
        warm_start_days=42,
        block_days=2,
        cv_recalibration_stride=7,
        cv_lookback_periods=6,
        min_cv_train_periods=3,
        lam_grid=(0.15, 0.70, 2.50),
        eta_grid=(0.04, 0.25),
        enable_break_gate=True,
        break_window_days=42,
        break_alpha=0.01,
        break_min_l1_shift=0.14,
        break_lam_factor=0.25,
        fast_break_alpha=0.02,
    )
    shared_adapter = build_dynamic_step_adapter(
        cons,
        period_starts=starts,
        period_ends=ends,
        config=cfg,
    )
    res1 = invert_rolling(
        x_mat,
        y_vec,
        cons,
        period_starts=starts,
        period_ends=ends,
        eval_start_period=4,
        window_days=cfg.window_days,
        halflife_days=cfg.halflife_days,
        warm_start_days=84,
        loss="huber",
        penalty_metric="cov_blend",
        block_days=cfg.block_days,
        preserve_unblocked_kish=True,
        step_adapter=shared_adapter,
    )
    res2 = invert_rolling(
        x_mat,
        y_vec,
        cons,
        period_starts=starts,
        period_ends=ends,
        eval_start_period=4,
        window_days=cfg.window_days,
        halflife_days=cfg.halflife_days,
        warm_start_days=84,
        loss="huber",
        penalty_metric="cov_blend",
        block_days=cfg.block_days,
        preserve_unblocked_kish=True,
        step_adapter=shared_adapter,
    )
    assert np.array_equal(res1.weights, res2.weights)

    # Also verify direct StepAdapter calls when weights_history is already non-empty and step_index rewinds
    direct_adapter = build_dynamic_step_adapter(
        cons,
        period_starts=starts,
        period_ends=ends,
        config=cfg,
    )
    w_hist = (np.array([0.15, 0.35, 0.35, 0.15], dtype=np.float64),)

    def _make_ctx(step_idx: int) -> RollingStepContext:
        p_start = int(starts[step_idx])
        p_end = int(ends[step_idx])
        return RollingStepContext(
            step_index=step_idx,
            period_start=p_start,
            period_end=p_end,
            X_history=x_mat[:p_end],
            y_history=y_vec[:p_end],
            w_prev=w_hist[0],
            weights_history=w_hist,
            resolved_huber_delta_pct=None,
        )

    spec_first = direct_adapter(_make_ctx(6))
    _ = direct_adapter(_make_ctx(8))
    spec_rewound = direct_adapter(_make_ctx(6))
    assert spec_rewound.lam_turn == spec_first.lam_turn
    assert spec_rewound.penalty_blend_eta == spec_first.penalty_blend_eta

    # Verify _evaluate_break_gate enforces non-negative (ctx.step_index - state.last_break_step) >= 0
    calm_ctx = _make_ctx(4)
    stale_future_break_state = _DynamicAdapterState(
        steps_since_cv=1,
        current_lam=0.70,
        current_eta=0.12,
        last_break_step=10,
        last_seen_step=4,
    )
    lam_calm, is_brk_calm = _evaluate_break_gate(stale_future_break_state, calm_ctx, cfg=cfg)
    assert lam_calm == pytest.approx(0.70)
    assert is_brk_calm is False


def test_dynamic_step_adapter_early_warmup_triggers_oos_cv_immediately_when_eligible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x_mat, y_vec, starts, ends, cons = _collinear_panel_with_break(n_periods=14, step_days=21, break_period=9, seed=55)
    cv_trigger_steps: list[int] = []
    current_step_box: list[int] = [-1]
    orig_select_cv = tuning_mod.select_regularization_oos_cv

    def _spied_select_cv(*args: Any, **kwargs: Any) -> RegularizationTuningResult:
        cv_trigger_steps.append(current_step_box[0])
        return orig_select_cv(*args, **kwargs)

    monkeypatch.setattr(tuning_mod, "select_regularization_oos_cv", _spied_select_cv)

    cfg = DynamicAdaptationConfig(
        window_days=63,
        halflife_days=21.0,
        warm_start_days=42,
        block_days=2,
        cv_recalibration_stride=7,
        cv_lookback_periods=8,
        min_cv_train_periods=3,
        lam_grid=(0.25, 0.85),
        eta_grid=(0.05, 0.20),
        enable_break_gate=False,
    )
    base_adapter = build_dynamic_step_adapter(
        cons,
        period_starts=starts,
        period_ends=ends,
        config=cfg,
    )

    def _tracking_adapter(ctx: RollingStepContext) -> RollingStepSpec:
        current_step_box[0] = ctx.step_index
        return base_adapter(ctx)

    # eval_start_period=2 < min_cv_train_periods + 2 == 5:
    # Steps 2, 3, 4 have < 5 completed periods; Step 5 is the VERY FIRST eligible step and must trigger OOS-CV,
    # followed 7 steps later by Step 12.
    res = invert_rolling(
        x_mat,
        y_vec,
        cons,
        period_starts=starts,
        period_ends=ends,
        eval_start_period=2,
        window_days=cfg.window_days,
        halflife_days=cfg.halflife_days,
        warm_start_days=42,
        loss="huber",
        penalty_metric="cov_blend",
        block_days=cfg.block_days,
        step_adapter=_tracking_adapter,
    )
    assert res.weights.shape == (12, 4)
    assert cv_trigger_steps == [5, 12]


@settings(max_examples=20, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=25_000),
    enable_gate=st.booleans(),
    with_prior=st.booleans(),
)
def test_dynamic_step_adapter_hypothesis_strict_causal_prefix_invariance(
    seed: int,
    enable_gate: bool,
    with_prior: bool,
) -> None:
    step = 12
    n_periods_a = 9
    n_periods_b = 11
    n_assets = 3
    rng = np.random.default_rng(seed)
    x_full = rng.normal(0.0, 0.011, size=(n_periods_b * step, n_assets))
    w_a = np.array([0.5, 0.3, 0.2], dtype=np.float64)
    w_b = np.array([0.1, 0.2, 0.7], dtype=np.float64)
    y_full = np.concatenate(
        [
            x_full[: 5 * step] @ w_a,
            x_full[5 * step :] @ w_b,
        ]
    ) + rng.normal(0.0, 0.0008, size=n_periods_b * step)
    cons = _simplex_constraints(n_assets)

    cutoff_periods = 7
    cutoff_day = cutoff_periods * step
    x_run_a = x_full[: n_periods_a * step].copy()
    y_run_a = y_full[: n_periods_a * step].copy()
    starts_a = np.arange(n_periods_a, dtype=np.int64) * step
    ends_a = starts_a + step

    # Perturb everything strictly after cutoff_day AND append 2 extra future periods in Run B
    x_run_b = x_full.copy()
    y_run_b = y_full.copy()
    x_run_b[cutoff_day:] = -3.0 * x_run_b[cutoff_day:] + 25.0
    y_run_b[cutoff_day:] = -3.0 * y_run_b[cutoff_day:] - 25.0
    starts_b = np.arange(n_periods_b, dtype=np.int64) * step
    ends_b = starts_b + step

    cfg = DynamicAdaptationConfig(
        window_days=36,
        halflife_days=18.0,
        warm_start_days=24,
        block_days=2,
        cv_recalibration_stride=2,
        cv_lookback_periods=5,
        min_cv_train_periods=2,
        lam_grid=(0.25, 0.75),
        eta_grid=(0.05, 0.20),
        enable_break_gate=enable_gate,
        break_window_days=24,
        break_alpha=0.01,
        break_min_l1_shift=0.10,
    )

    def _p_builder(_ctx: RollingStepContext, sig_eps: float, is_brk: bool) -> tuple[GaussianLinearPrior, ...]:
        return (
            GaussianLinearPrior(
                name="p0",
                a_vec=np.array([1.0, -1.0, 0.0], dtype=np.float64),
                target=0.1,
                sigma=0.2,
                sig_eps=sig_eps,
                weight_mult=0.2 if is_brk else 1.0,
            ),
        )

    p_fn = _p_builder if with_prior else None
    adapter_a = build_dynamic_step_adapter(
        cons, period_starts=starts_a, period_ends=ends_a, config=cfg, prior_builder=p_fn
    )
    adapter_b = build_dynamic_step_adapter(
        cons, period_starts=starts_b, period_ends=ends_b, config=cfg, prior_builder=p_fn
    )

    eval_start = 3
    res_a = invert_rolling(
        x_run_a,
        y_run_a,
        cons,
        period_starts=starts_a,
        period_ends=ends_a,
        eval_start_period=eval_start,
        window_days=cfg.window_days,
        halflife_days=cfg.halflife_days,
        warm_start_days=36,
        block_days=cfg.block_days,
        preserve_unblocked_kish=True,
        loss="huber",
        penalty_metric="cov_blend",
        step_adapter=adapter_a,
    )
    res_b = invert_rolling(
        x_run_b,
        y_run_b,
        cons,
        period_starts=starts_b,
        period_ends=ends_b,
        eval_start_period=eval_start,
        window_days=cfg.window_days,
        halflife_days=cfg.halflife_days,
        warm_start_days=36,
        block_days=cfg.block_days,
        preserve_unblocked_kish=True,
        loss="huber",
        penalty_metric="cov_blend",
        step_adapter=adapter_b,
    )
    prefix_eval_count = cutoff_periods - eval_start
    max_diff = float(np.max(np.abs(res_a.weights[:prefix_eval_count] - res_b.weights[:prefix_eval_count])))
    assert max_diff == 0.0
