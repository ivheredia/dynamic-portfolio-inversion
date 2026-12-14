"""Causal multi-period rolling portfolio weight inversion facade."""

from __future__ import annotations

from collections.abc import Sequence

from portfolio_inversion import _rolling_core as _rc
from portfolio_inversion import types as _t
from portfolio_inversion.tuning import DynamicAdaptationConfig, build_dynamic_step_adapter


def _parse_lam_turn_spec(lam_turn: _t.TurnoverPenaltySpec) -> float | None:
    if isinstance(lam_turn, str):
        if lam_turn == "auto":
            return None
        raise ValueError(f"lam_turn must be 'auto' or a non-negative finite float, got {lam_turn!r}.")
    return _t._require_scalar(lam_turn, "lam_turn", 0.0)


def invert_rolling(
    X: _t.FloatArray,
    y: _t.FloatArray,
    constraints: _t.LinearConstraints,
    *,
    step_days: int | None = None,
    period_ends: _rc._PeriodBounds = None,
    period_starts: _rc._PeriodBounds = None,
    eval_start_period: int = 0,
    window_days: int = 126,
    halflife_days: float | None = 35.0,
    block_days: int = 1,
    loss: _t.WindowLossName = "huber",
    lam_turn: _t.TurnoverPenaltySpec = "auto",
    penalty_metric: _t.PenaltyMetric = "cov_blend",
    penalty_blend_eta: float | None = None,
    delta_pct: float | None = None,
    gaussian_priors: Sequence[_t.GaussianLinearPrior] = (),
    conic_constraints: Sequence[_t.ConicRiskConstraint] = (),
    adaptation_config: DynamicAdaptationConfig | None = None,
    step_adapter: _t.StepAdapter | None = None,
    warm_start_days: int | None = 252,
    warm_start_ridge: float = 0.01,
    warm_start_end: int | None = None,
    warm_start_constraints: _t.LinearConstraints | None = None,
    w_init: _t.FloatArray | None = None,
    track_start_period: int | None = None,
    gamma_prior: float = 0.0,
    w_prior: _t.FloatArray | None = None,
    l1_turnover: float = 0.0,
    turn_diag_weights: _t.FloatArray | None = None,
    preserve_unblocked_kish: bool = True,
    on_infeasible: _t.InfeasiblePolicy = "raise",
    solver: _t.QpSolverName = "clarabel",
    return_scale: float = 100.0,
) -> _t.RollingResult:
    """Invert aggregate portfolio returns causally across rolling multi-period windows."""
    if adaptation_config is not None and not isinstance(adaptation_config, DynamicAdaptationConfig):
        raise ValueError("adaptation_config must be a DynamicAdaptationConfig instance or None.")
    parsed_lam = _parse_lam_turn_spec(lam_turn)
    lam1 = _t._require_scalar(l1_turnover, "l1_turnover", 0.0)
    if adaptation_config is not None and (parsed_lam is not None or step_adapter is not None or lam1 > 0.0):
        raise ValueError("adaptation_config requires lam_turn='auto', step_adapter=None, and l1_turnover=0.0.")
    inp = _rc._validate_rolling_inputs(
        X,
        y,
        constraints,
        step_days=step_days,
        period_ends=period_ends,
        period_starts=period_starts,
        eval_start_period=eval_start_period,
        track_start_period=track_start_period,
        window_days=window_days,
        halflife_days=halflife_days,
        block_days=block_days,
        l1_turnover=lam1,
        preserve_unblocked_kish=preserve_unblocked_kish,
        step_adapter=step_adapter,
        on_infeasible=on_infeasible,
        return_scale=return_scale,
    )
    if parsed_lam is None:
        eff_lam = 0.0
        if step_adapter is None and inp.lam1 == 0.0:
            eff_cfg = (
                DynamicAdaptationConfig(
                    window_days=inp.win_days,
                    halflife_days=inp.hl_days,
                    block_days=inp.blk_days,
                )
                if adaptation_config is None
                else adaptation_config
            )
            eff_adapter: _t.StepAdapter | None = build_dynamic_step_adapter(
                constraints,
                period_starts=inp.grid.period_starts,
                period_ends=inp.grid.period_ends,
                config=eff_cfg,
            )
        else:
            eff_adapter = step_adapter
    else:
        eff_lam = parsed_lam
        eff_adapter = step_adapter
    return _rc._execute_rolling_fixed(
        inp,
        loss=loss,
        lam_turn=eff_lam,
        penalty_metric=penalty_metric,
        penalty_blend_eta=penalty_blend_eta,
        delta_pct=delta_pct,
        gaussian_priors=gaussian_priors,
        conic_constraints=conic_constraints,
        step_adapter=eff_adapter,
        warm_start_days=warm_start_days,
        warm_start_ridge=warm_start_ridge,
        warm_start_end=warm_start_end,
        warm_start_constraints=warm_start_constraints,
        w_init=w_init,
        gamma_prior=gamma_prior,
        w_prior=w_prior,
        turn_diag_weights=turn_diag_weights,
        on_infeasible=on_infeasible,
        solver=solver,
    )
