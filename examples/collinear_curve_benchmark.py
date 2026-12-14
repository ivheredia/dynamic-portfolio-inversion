"""Reproducible collinear yield-curve and stale-pricing portfolio inversion benchmark."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

from portfolio_inversion import (
    DynamicAdaptationConfig,
    SyntheticFundDataset,
    SyntheticMarketConfig,
    build_dynamic_step_adapter,
    evaluate_weight_recovery,
    generate_synthetic_fund,
    invert_rolling,
)

_DEFAULT_SEED: Final[int] = 2026
_ROLLING_WINDOW_DAYS: Final[int] = 126
_ROLLING_HALFLIFE_DAYS: Final[float] = 35.0
_WARM_START_DAYS: Final[int] = 252
_ISOTROPIC_LAM_TURN: Final[float] = 0.25
_DYNAMIC_BLOCK_DAYS: Final[int] = 2


@dataclass(frozen=True, slots=True)
class BenchmarkRow:
    """Summary metrics for one rolling portfolio weight inversion estimator."""

    method: str
    mae_pp: float
    rmse_pp: float
    turnover_pp: float
    oos_r2_adj: float
    oos_te_bps: float
    median_solve_ms: float


def run_collinear_curve_benchmark(seed: int = _DEFAULT_SEED) -> tuple[SyntheticFundDataset, tuple[BenchmarkRow, ...]]:
    """Run the three-estimator benchmark on a non-circular collinear synthetic multi-asset fund."""
    dataset = generate_synthetic_fund(SyntheticMarketConfig(seed=seed))
    true_eval = dataset.w_true_periods[dataset.eval_start_period :]
    dynamic_cfg = DynamicAdaptationConfig(
        window_days=_ROLLING_WINDOW_DAYS,
        halflife_days=_ROLLING_HALFLIFE_DAYS,
        block_days=_DYNAMIC_BLOCK_DAYS,
    )
    dynamic_adapter = build_dynamic_step_adapter(
        dataset.constraints,
        period_starts=dataset.period_starts,
        period_ends=dataset.period_ends,
        config=dynamic_cfg,
    )
    specs: tuple[tuple[str, dict[str, Any]], ...] = (
        (
            "Classical Monthly RBSA (Sharpe 1992)",
            {
                "window_days": dataset.config.days_per_period,
                "halflife_days": None,
                "warm_start_days": 0,
                "loss": "l2",
                "lam_turn": 0.0,
            },
        ),
        (
            "Rolling EWMA + Isotropic Turnover QP",
            {
                "window_days": _ROLLING_WINDOW_DAYS,
                "halflife_days": _ROLLING_HALFLIFE_DAYS,
                "warm_start_days": _WARM_START_DAYS,
                "loss": "l2",
                "lam_turn": _ISOTROPIC_LAM_TURN,
                "penalty_metric": "isotropic",
            },
        ),
        (
            "Dynamic CovBlend + Huber + 2d Blocks",
            {
                "window_days": dynamic_cfg.window_days,
                "halflife_days": dynamic_cfg.halflife_days,
                "warm_start_days": _WARM_START_DAYS,
                "loss": "huber",
                "penalty_metric": "cov_blend",
                "block_days": dynamic_cfg.block_days,
                "preserve_unblocked_kish": True,
                "step_adapter": dynamic_adapter,
            },
        ),
    )
    rows: list[BenchmarkRow] = []
    for method_name, kwargs in specs:
        res = invert_rolling(
            dataset.X_daily,
            dataset.y_daily,
            dataset.constraints,
            period_starts=dataset.period_starts,
            period_ends=dataset.period_ends,
            eval_start_period=dataset.eval_start_period,
            **kwargs,
        )
        if res.oos_diagnostics is None:
            raise RuntimeError("Expected at least two evaluation periods for out-of-sample diagnostics.")
        rec = evaluate_weight_recovery(res.weights, true_eval)
        rows.append(
            BenchmarkRow(
                method=method_name,
                mae_pp=rec.mae_pp,
                rmse_pp=rec.rmse_pp,
                turnover_pp=res.mean_l1_turnover_pp,
                oos_r2_adj=res.oos_diagnostics.r2_adj,
                oos_te_bps=res.oos_diagnostics.tracking_error_bps,
                median_solve_ms=res.median_solve_ms,
            )
        )
    return dataset, tuple(rows)


def format_markdown_table(rows: Sequence[BenchmarkRow], *, include_timing: bool = False) -> str:
    """Render benchmark metrics into a deterministic GitHub-Flavored Markdown table."""
    if not rows:
        raise ValueError("rows must contain at least one BenchmarkRow.")
    headers = [
        "Method",
        "Weight MAE (pp)",
        "Weight RMSE (pp)",
        "Mean L1 Turnover (pp)",
        "OOS Adj. R2",
        "OOS TE (bps)",
    ]
    align = [":---", "---:", "---:", "---:", "---:", "---:"]
    if include_timing:
        headers.append("Median Solve (ms)")
        align.append("---:")
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(align) + " |",
    ]
    for row in rows:
        cells = [
            row.method,
            f"{row.mae_pp:.2f}",
            f"{row.rmse_pp:.2f}",
            f"{row.turnover_pp:.2f}",
            f"{row.oos_r2_adj:.4f}",
            f"{row.oos_te_bps:.2f}",
        ]
        if include_timing:
            cells.append(f"{row.median_solve_ms:.2f}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    """CLI entry point printing the reproducible Markdown benchmark table."""
    parser = argparse.ArgumentParser(description="Run collinear yield-curve portfolio inversion benchmark.")
    parser.add_argument("--seed", type=int, default=_DEFAULT_SEED, help="Deterministic RNG seed (default: 2026).")
    parser.add_argument("--include-timing", action="store_true", help="Include machine-dependent solve timing column.")
    args = parser.parse_args()
    _, rows = run_collinear_curve_benchmark(seed=args.seed)
    print(format_markdown_table(rows, include_timing=args.include_timing))


if __name__ == "__main__":
    main()
