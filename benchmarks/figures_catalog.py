"""Catalog of the 5 pure-vector institutional SVG benchmark figures."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FixedLocator, NullLocator

from benchmarks.markdown_report import FullBenchmarkBundle
from benchmarks.plotting_style_and_qa import (
    COLOR_AMBER,
    COLOR_BADGE_BORDER,
    COLOR_BADGE_FILL,
    COLOR_CRIMSON,
    COLOR_GRID_SLATE,
    COLOR_INDIGO,
    COLOR_MUTED_SLATE,
    COLOR_NAVY,
    COLOR_SLATE_BLUE,
    COLOR_SPINE_SLATE,
    COLOR_TEAL,
    COLOR_TEAL_DARK,
    COLOR_WHITE,
    apply_institutional_rcparams,
    export_deterministic_svg,
    style_figure_and_axes,
)
from examples.collinear_curve_benchmark import BenchmarkRow
from portfolio_inversion import FloatArray, evaluate_weight_recovery

FIG1_FILENAME: Final[str] = "fig1_portfolio_share_vs_naive.svg"
FIG2_FILENAME: Final[str] = "fig2_collinearity_and_error_correlations.svg"
FIG3_FILENAME: Final[str] = "fig3_microstructure_crisis_and_solvers.svg"
FIG4_FILENAME: Final[str] = "fig4_multiseed_ablation_and_kappa_sweep.svg"
FIG5_FILENAME: Final[str] = "fig5_lm_hac_breaks_and_scaling.svg"

FIGURE_FILENAMES: Final[tuple[str, ...]] = (
    FIG1_FILENAME,
    FIG2_FILENAME,
    FIG3_FILENAME,
    FIG4_FILENAME,
    FIG5_FILENAME,
)

DETERMINISTIC_SVG_FILENAMES: Final[tuple[str, ...]] = (
    FIG1_FILENAME,
    FIG2_FILENAME,
    FIG4_FILENAME,
)

_PCT_SCALE: Final[float] = 100.0
_SUPTITLE_FONT_SIZE: Final[float] = 12.0
_SUPTITLE_Y_TALL: Final[float] = 0.972
_SUPTITLE_Y_WIDE: Final[float] = 0.945
_PANEL_TITLE_SIZE: Final[float] = 10.0
_PANEL_TITLE_PAD: Final[float] = 8.0
_SMALL_BADGE_SIZE: Final[float] = 8.5
_ANNOTATION_FONT_SIZE: Final[float] = 8.0
_HEATMAP_CELL_FONT_SIZE: Final[float] = 7.6
_COMPACT_LEGEND_SIZE: Final[float] = 7.8
_GRID_ALPHA: Final[float] = 0.65
_LINE_WIDTH_MAIN: Final[float] = 2.1
_LINE_WIDTH_SECONDARY: Final[float] = 1.55
_LINE_WIDTH_BOUNDARY: Final[float] = 1.15
_LINE_WIDTH_MARKER_RULE: Final[float] = 1.25
_MARKER_SIZE_STD: Final[float] = 5.5
_MARKER_SIZE_CRASH: Final[float] = 7.0

# Figure 1 layout and styling constants
_FIG1_SIZE: Final[tuple[float, float]] = (12.4, 8.8)
_FIG1_LEFT: Final[float] = 0.072
_FIG1_RIGHT: Final[float] = 0.978
_FIG1_TOP: Final[float] = 0.818
_FIG1_BOTTOM: Final[float] = 0.068
_FIG1_OUTER_HSPACE: Final[float] = 0.32
_FIG1_INNER_HSPACE: Final[float] = 0.14
_FIG1_HEIGHT_RATIOS: Final[tuple[float, float]] = (3.2, 0.95)
_FIG1_LEGEND_Y: Final[float] = 0.936
_FIG1_LEGEND_NCOL: Final[int] = 4
_FIG1_STACK_ALPHA: Final[float] = 0.88
_FIG1_FX_FILL_ALPHA: Final[float] = 0.15
_FIG1_FUNDED_COUNT: Final[int] = 6
_FIG1_INTERIOR_BOUNDARIES: Final[int] = 5
_FIG1_OVERLAY_COL: Final[int] = 6
_FIG1_SHARE_YTICKS: Final[tuple[float, ...]] = (0.0, 25.0, 50.0, 75.0, 100.0)
_FIG1_FX_YLIM: Final[float] = 16.8
_FIG1_FX_YTICKS: Final[tuple[float, ...]] = (-12.0, 0.0, 12.0)
_FIG1_TICK_STEP_PERIODS: Final[int] = 7
_FIG1_SHIFT_LABEL_X_OFFSET: Final[float] = 0.45
_FIG1_SHIFT_LABEL_Y: Final[float] = 89.0
_FIG1_PILL_ALPHA: Final[float] = 0.90
_FIG1_PILL_PAD: Final[float] = 0.25

_FUNDED_DISPLAY_LABELS: Final[tuple[str, ...]] = (
    "Cash / T-Bills",
    "Mid Gov. Bonds (3-5y)",
    "Long Gov. Bonds (7-15y)",
    "Inflation-Linked Bonds",
    "Corporate Credit",
    "Global Equities",
)
_FUNDED_STACK_COLORS: Final[tuple[str, ...]] = (
    "#CBD5E1",
    "#89AED1",
    COLOR_SLATE_BLUE,
    COLOR_TEAL,
    "#E5A93B",
    "#C85A5A",
)

# Figure 2 layout and styling constants
_FIG2_SIZE: Final[tuple[float, float]] = (16.6, 5.85)
_FIG2_WIDTH_RATIOS: Final[tuple[float, ...]] = (1.0, 0.050, 0.16, 1.0, 1.0, 0.050)
_FIG2_WSPACE: Final[float] = 0.16
_FIG2_LEFT: Final[float] = 0.074
_FIG2_RIGHT: Final[float] = 0.934
_FIG2_TOP: Final[float] = 0.785
_FIG2_BOTTOM: Final[float] = 0.205
_FIG2_TITLE_PAD: Final[float] = 10.0
_FIG2_XLABEL_ROTATION: Final[float] = 58.0
_FIG2_CONTRAST_THRESHOLD: Final[float] = 0.58
_FIG2_CELL_BORDER_WIDTH: Final[float] = 0.9
_FIG2_CURVE_BOX_START: Final[float] = 1.0
_FIG2_CURVE_BOX_SPAN: Final[float] = 4.0
_FIG2_CURVE_BOX_WIDTH: Final[float] = 1.35
_FIG2_CBAR_STEPS: Final[int] = 64
_FIG2_CBAR_OVERLAP_MULT: Final[float] = 1.03
_FIG2_CORR_VMAX: Final[float] = 1.0
_FIG2_CORR_CBAR_TICKS: Final[tuple[float, ...]] = (-1.0, -0.5, 0.0, 0.5, 1.0)
_FIG2_COUPLING_VMAX_PP: Final[float] = 16.0
_FIG2_COUPLING_CBAR_TICKS: Final[tuple[float, ...]] = (-16.0, -8.0, 0.0, 8.0, 16.0)
_FIG2_ZERO_CELL_DISPLAY_TOL: Final[float] = 0.05
_FIG2_COL_PANEL_A: Final[int] = 0
_FIG2_COL_CBAR_A: Final[int] = 1
_FIG2_COL_PANEL_B: Final[int] = 3
_FIG2_COL_PANEL_C: Final[int] = 4
_FIG2_COL_CBAR_BC: Final[int] = 5
_FIG2_CURVE_SLICE_START: Final[int] = 1
_FIG2_CURVE_SLICE_STOP: Final[int] = 5
_SHORT_ASSET_LABELS: Final[tuple[str, ...]] = (
    "Cash / Bills",
    "Mid Gov.",
    "Long Gov.",
    "Infl.-Linked",
    "Corp. Credit",
    "Global Eq.",
    "FX Forward",
)

# Figure 3 layout and styling constants
_FIG3_SIZE: Final[tuple[float, float]] = (14.4, 5.0)
_FIG3_WIDTH_RATIOS: Final[tuple[float, ...]] = (1.0, 1.16, 1.04)
_FIG3_WSPACE: Final[float] = 0.29
_FIG3_LEFT: Final[float] = 0.055
_FIG3_RIGHT: Final[float] = 0.978
_FIG3_TOP: Final[float] = 0.81
_FIG3_BOTTOM: Final[float] = 0.15
_FIG3_STALE_XLIM: Final[tuple[float, float]] = (-2.5, 47.5)
_FIG3_STALE_YLIM: Final[tuple[float, float]] = (1.8, 8.6)
_FIG3_CRISIS_XTICKS: Final[tuple[float, ...]] = (1.0, 8.0, 15.0, 22.0, 29.0, 36.0)
_FIG3_CRISIS_YLIM: Final[tuple[float, float]] = (18.0, 138.0)
_FIG3_CRISIS_SHADE_COLOR: Final[str] = "#FEF3C7"
_FIG3_CRISIS_SHADE_ALPHA: Final[float] = 0.70
_FIG3_BAR_HEIGHT: Final[float] = 0.52
_FIG3_CAP_HALF_HEIGHT: Final[float] = 0.14
_FIG3_SOLVER_XLIM_MULT: Final[float] = 2.15
_FIG3_SOLVER_TEXT_OFFSET_FRAC: Final[float] = 0.04

# Figure 4 layout and styling constants
_FIG4_SIZE: Final[tuple[float, float]] = (14.2, 5.7)
_FIG4_WIDTH_RATIOS: Final[tuple[float, float]] = (1.26, 1.0)
_FIG4_WSPACE: Final[float] = 0.25
_FIG4_LEFT: Final[float] = 0.215
_FIG4_RIGHT: Final[float] = 0.975
_FIG4_TOP: Final[float] = 0.82
_FIG4_BOTTOM: Final[float] = 0.14
_FIG4_BAR_HEIGHT: Final[float] = 0.58
_FIG4_CAP_HALF_HEIGHT: Final[float] = 0.16
_FIG4_XLIM_MULT: Final[float] = 1.26
_FIG4_TEXT_OFFSET_PP: Final[float] = 0.24
_FIG4_KAPPA_TICKS: Final[tuple[float, ...]] = (200.0, 1000.0, 5000.0, 20000.0, 80000.0)
_FIG4_KAPPA_TICK_LABELS: Final[tuple[str, ...]] = ("200", "1k", "5k", "20k", "80k")
_FIG4_KAPPA_YLIM: Final[tuple[float, float]] = (1.0, 10.6)
_FIG4_TOP_DYNAMIC_INDEX_START: Final[int] = 7

_ABLATION_COMPACT_LABELS: Final[tuple[str, ...]] = (
    "1. Classical Monthly RBSA",
    "2. [Neg. Ctrl] Cold-Start QP",
    "3. [Neg. Ctrl] CovPure (eta=0)",
    "4. Warm-Start EWMA L2",
    "5. EWMA + Isotropic QP",
    "6. EWMA + CovBlend QP",
    "7. CovBlend + Huber (1d)",
    "8. CovBlend + Huber + 2d",
    "9. + Noisy Duration Prior",
)

# Figure 5 layout and styling constants
_FIG5_SIZE: Final[tuple[float, float]] = (13.8, 5.2)
_FIG5_WIDTH_RATIOS: Final[tuple[float, float]] = (1.05, 1.05)
_FIG5_WSPACE: Final[float] = 0.25
_FIG5_LEFT: Final[float] = 0.065
_FIG5_RIGHT: Final[float] = 0.975
_FIG5_TOP: Final[float] = 0.81
_FIG5_BOTTOM: Final[float] = 0.16
_FIG5_GROUP_BAR_WIDTH: Final[float] = 0.34
_FIG5_GROUP_HALF_OFFSET: Final[float] = 0.18
_FIG5_BREAK_YLIM: Final[tuple[float, float]] = (0.0, 124.0)
_FIG5_BAR_LABEL_PAD_PCT: Final[float] = 1.8
_FIG5_BAR_ALPHA: Final[float] = 0.88
_FIG5_K_TICKS: Final[tuple[float, ...]] = (5.0, 10.0, 20.0, 40.0)
_FIG5_K_TICK_LABELS: Final[tuple[str, ...]] = ("5", "10", "20", "40")
_FIG5_MS_TICKS: Final[tuple[float, ...]] = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
_FIG5_MS_TICK_LABELS: Final[tuple[str, ...]] = ("0.1", "0.3", "1.0", "3.0", "10", "30")
_FIG5_MS_YLIM: Final[tuple[float, float]] = (0.07, 50.0)
_FIG5_XLIM_K: Final[tuple[float, float]] = (4.4, 46.0)
_FIG5_WINDOW_SHORT: Final[int] = 126
_FIG5_WINDOW_LONG: Final[int] = 504


def _draw_fig1_comparison_block(
    ax_share: Axes,
    ax_fx: Axes,
    *,
    periods_x: FloatArray,
    est_weights: FloatArray,
    true_weights: FloatArray,
    row_metrics: BenchmarkRow,
    block_title: str,
    accent_color: str,
    regime_shift_x: float,
    annotate_shift: bool,
) -> None:
    est_funded_pct = est_weights[:, :_FIG1_FUNDED_COUNT] * _PCT_SCALE
    true_funded_pct = true_weights[:, :_FIG1_FUNDED_COUNT] * _PCT_SCALE
    true_cum_pct = np.cumsum(true_funded_pct, axis=1)

    ax_share.stackplot(
        periods_x,
        est_funded_pct.T,
        colors=_FUNDED_STACK_COLORS,
        alpha=_FIG1_STACK_ALPHA,
        edgecolor="none",
    )
    for boundary_idx in range(_FIG1_INTERIOR_BOUNDARIES):
        ax_share.plot(
            periods_x,
            true_cum_pct[:, boundary_idx],
            color=COLOR_NAVY,
            linestyle="--",
            linewidth=_LINE_WIDTH_BOUNDARY,
        )

    ax_share.axvline(regime_shift_x, color=COLOR_NAVY, linestyle=":", linewidth=_LINE_WIDTH_MARKER_RULE)
    if annotate_shift:
        ax_share.text(
            regime_shift_x + _FIG1_SHIFT_LABEL_X_OFFSET,
            _FIG1_SHIFT_LABEL_Y,
            f"Tactical regime shift (P{int(regime_shift_x)})",
            fontsize=_ANNOTATION_FONT_SIZE,
            fontweight="bold",
            color=COLOR_NAVY,
            va="center",
            ha="left",
            bbox={
                "boxstyle": f"round,pad={_FIG1_PILL_PAD}",
                "facecolor": COLOR_WHITE,
                "edgecolor": COLOR_BADGE_BORDER,
                "alpha": _FIG1_PILL_ALPHA,
            },
        )

    x_min = float(periods_x[0])
    x_max = float(periods_x[-1])
    x_ticks = np.arange(int(x_min), int(x_max) + 1, _FIG1_TICK_STEP_PERIODS, dtype=np.float64)

    ax_share.set_xlim(x_min, x_max)
    ax_share.set_ylim(0.0, _PCT_SCALE)
    ax_share.set_xticks(x_ticks)
    ax_share.set_yticks(_FIG1_SHARE_YTICKS)
    ax_share.set_yticklabels([f"{int(v)}%" for v in _FIG1_SHARE_YTICKS])
    ax_share.set_ylabel("Funded Share (%)")
    ax_share.tick_params(labelbottom=False)
    ax_share.set_title(
        block_title,
        loc="left",
        fontsize=_PANEL_TITLE_SIZE,
        fontweight="bold",
        color=COLOR_NAVY,
        pad=_PANEL_TITLE_PAD,
    )
    metrics_badge = (
        f"MAE {row_metrics.mae_pp:.2f} pp  |  RMSE {row_metrics.rmse_pp:.2f} pp  |  "
        f"Turnover {row_metrics.turnover_pp:.2f} pp/period  |  OOS Adj. R2 {row_metrics.oos_r2_adj:.4f}"
    )
    ax_share.set_title(
        metrics_badge,
        loc="right",
        fontsize=_SMALL_BADGE_SIZE,
        fontweight="bold",
        color=accent_color,
        pad=_PANEL_TITLE_PAD,
    )

    true_fx_pct = true_weights[:, _FIG1_OVERLAY_COL] * _PCT_SCALE
    est_fx_pct = est_weights[:, _FIG1_OVERLAY_COL] * _PCT_SCALE
    ax_fx.axhline(0.0, color=COLOR_SPINE_SLATE, linewidth=_LINE_WIDTH_BOUNDARY)
    ax_fx.axvline(regime_shift_x, color=COLOR_NAVY, linestyle=":", linewidth=_LINE_WIDTH_MARKER_RULE)
    ax_fx.fill_between(periods_x, 0.0, est_fx_pct, color=COLOR_INDIGO, alpha=_FIG1_FX_FILL_ALPHA)
    ax_fx.plot(periods_x, est_fx_pct, color=COLOR_INDIGO, linewidth=_LINE_WIDTH_SECONDARY)
    ax_fx.plot(periods_x, true_fx_pct, color=COLOR_NAVY, linestyle="--", linewidth=_LINE_WIDTH_BOUNDARY)

    ax_fx.set_xlim(x_min, x_max)
    ax_fx.set_ylim(-_FIG1_FX_YLIM, _FIG1_FX_YLIM)
    ax_fx.set_xticks(x_ticks)
    ax_fx.set_xticklabels([f"P{int(v)}" for v in x_ticks])
    ax_fx.set_yticks(_FIG1_FX_YTICKS)
    ax_fx.set_yticklabels([f"{int(v):+d}%" if v != 0.0 else "0%" for v in _FIG1_FX_YTICKS])
    ax_fx.set_ylabel("FX Overlay")
    ax_fx.grid(axis="y", color=COLOR_GRID_SLATE, alpha=_GRID_ALPHA)


def build_fig1_portfolio_share_vs_naive(bundle: FullBenchmarkBundle) -> Figure:
    """Build Figure 1: Classical Monthly RBSA vs Dynamic CovBlend + Huber + 2d Blocks hero showcase."""
    apply_institutional_rcparams()
    ds = bundle.representative_dataset
    true_eval = ds.w_true_periods[ds.eval_start_period :]
    periods_x = np.arange(ds.eval_start_period, ds.config.n_periods, dtype=np.float64)
    regime_shift_x = float(ds.regime_shift_period)

    fig = plt.figure(figsize=_FIG1_SIZE)
    outer_gs = GridSpec(
        2,
        1,
        figure=fig,
        left=_FIG1_LEFT,
        right=_FIG1_RIGHT,
        top=_FIG1_TOP,
        bottom=_FIG1_BOTTOM,
        hspace=_FIG1_OUTER_HSPACE,
    )
    top_gs = GridSpecFromSubplotSpec(
        2,
        1,
        subplot_spec=outer_gs[0],
        height_ratios=list(_FIG1_HEIGHT_RATIOS),
        hspace=_FIG1_INNER_HSPACE,
    )
    bot_gs = GridSpecFromSubplotSpec(
        2,
        1,
        subplot_spec=outer_gs[1],
        height_ratios=list(_FIG1_HEIGHT_RATIOS),
        hspace=_FIG1_INNER_HSPACE,
    )

    ax_top_share = fig.add_subplot(top_gs[0])
    ax_top_fx = fig.add_subplot(top_gs[1])
    ax_bot_share = fig.add_subplot(bot_gs[0])
    ax_bot_fx = fig.add_subplot(bot_gs[1])
    style_figure_and_axes(fig, (ax_top_share, ax_top_fx, ax_bot_share, ax_bot_fx))

    _draw_fig1_comparison_block(
        ax_top_share,
        ax_top_fx,
        periods_x=periods_x,
        est_weights=bundle.representative_rbsa_rolling.weights,
        true_weights=true_eval,
        row_metrics=bundle.representative_rows[0],
        block_title="A. Classical Monthly RBSA (Sharpe 1992, 21d OLS)",
        accent_color=COLOR_CRIMSON,
        regime_shift_x=regime_shift_x,
        annotate_shift=False,
    )
    _draw_fig1_comparison_block(
        ax_bot_share,
        ax_bot_fx,
        periods_x=periods_x,
        est_weights=bundle.representative_dynamic_rolling.weights,
        true_weights=true_eval,
        row_metrics=bundle.representative_rows[-1],
        block_title="B. Dynamic CovBlend + Auto-MAD Huber + 2d (OOS-CV + LM-HAC)",
        accent_color=COLOR_TEAL_DARK,
        regime_shift_x=regime_shift_x,
        annotate_shift=True,
    )
    true_turnover_pp = evaluate_weight_recovery(true_eval, true_eval).true_turnover_pp
    ax_bot_fx.set_xlabel(
        f"Out-of-Sample Evaluation Period ({ds.config.days_per_period} Trading Days/Period, "
        f"Seed {bundle.base_seed}, True Turnover = {true_turnover_pp:.2f} pp/period)"
    )

    legend_handles: list[Artist] = [
        Patch(facecolor=col, edgecolor="none", alpha=_FIG1_STACK_ALPHA, label=lbl)
        for lbl, col in zip(_FUNDED_DISPLAY_LABELS, _FUNDED_STACK_COLORS, strict=True)
    ]
    legend_handles.append(
        Line2D(
            [0.0],
            [0.0],
            color=COLOR_NAVY,
            linestyle="--",
            linewidth=_LINE_WIDTH_BOUNDARY,
            label="True Target (Dashed)",
        )
    )
    legend_handles.append(
        Line2D(
            [0.0],
            [0.0],
            color=COLOR_INDIGO,
            linestyle="-",
            linewidth=_LINE_WIDTH_SECONDARY,
            label="FX Forward Overlay (Solid)",
        )
    )
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, _FIG1_LEGEND_Y),
        ncol=_FIG1_LEGEND_NCOL,
        frameon=True,
        facecolor=COLOR_BADGE_FILL,
        edgecolor=COLOR_BADGE_BORDER,
        fontsize=_ANNOTATION_FONT_SIZE,
    )
    fig.suptitle(
        "Figure 1 — Collinear Yield-Curve & FX Forward Overlay Recovery: Classical RBSA vs. Dynamic Convex Inversion",
        y=_SUPTITLE_Y_TALL,
        fontsize=_SUPTITLE_FONT_SIZE,
        fontweight="bold",
        color=COLOR_NAVY,
    )
    return fig


def _format_heatmap_cell(val: float, value_fmt: str) -> str:
    if value_fmt.startswith("+") and abs(val) < _FIG2_ZERO_CELL_DISPLAY_TOL:
        return format(0.0, value_fmt[1:])
    return format(val, value_fmt)


def _draw_pure_vector_symmetric_heatmap(
    ax: Axes,
    matrix: FloatArray,
    *,
    vmax: float,
    value_fmt: str,
    title: str,
    show_y_labels: bool,
) -> None:
    cmap = matplotlib.colormaps["RdBu_r"]
    n_dim = int(matrix.shape[0])
    for row_idx in range(n_dim):
        for col_idx in range(n_dim):
            val = float(matrix[row_idx, col_idx])
            scaled = float(np.clip(val / vmax, -1.0, 1.0))
            norm_val = 0.5 * (scaled + 1.0)
            rgba = cmap(norm_val)
            rect = Rectangle(
                (float(col_idx), float(row_idx)),
                1.0,
                1.0,
                facecolor=rgba,
                edgecolor=COLOR_WHITE,
                linewidth=_FIG2_CELL_BORDER_WIDTH,
            )
            ax.add_patch(rect)
            text_color = COLOR_WHITE if abs(scaled) >= _FIG2_CONTRAST_THRESHOLD else COLOR_NAVY
            ax.text(
                float(col_idx) + 0.5,
                float(row_idx) + 0.5,
                _format_heatmap_cell(val, value_fmt),
                ha="center",
                va="center",
                fontsize=_HEATMAP_CELL_FONT_SIZE,
                color=text_color,
            )

    curve_box = Rectangle(
        (_FIG2_CURVE_BOX_START, _FIG2_CURVE_BOX_START),
        _FIG2_CURVE_BOX_SPAN,
        _FIG2_CURVE_BOX_SPAN,
        fill=False,
        edgecolor=COLOR_NAVY,
        linewidth=_FIG2_CURVE_BOX_WIDTH,
        linestyle="--",
    )
    ax.add_patch(curve_box)

    centers = [float(i) + 0.5 for i in range(n_dim)]
    ax.set_xlim(0.0, float(n_dim))
    ax.set_ylim(float(n_dim), 0.0)
    ax.set_xticks(centers)
    ax.set_xticklabels(_SHORT_ASSET_LABELS, rotation=_FIG2_XLABEL_ROTATION, ha="right")
    ax.set_yticks(centers)
    if show_y_labels:
        ax.set_yticklabels(_SHORT_ASSET_LABELS)
    else:
        ax.tick_params(labelleft=False)
    ax.set_title(title, fontsize=_PANEL_TITLE_SIZE, fontweight="bold", color=COLOR_NAVY, pad=_FIG2_TITLE_PAD)


def _draw_pure_vector_colorbar(
    ax_cb: Axes,
    *,
    vmax: float,
    ticks: tuple[float, ...],
    tick_fmt: str,
    label: str,
) -> None:
    cmap = matplotlib.colormaps["RdBu_r"]
    span = 2.0 * vmax
    step_h = span / float(_FIG2_CBAR_STEPS)
    for idx in range(_FIG2_CBAR_STEPS):
        y_low = -vmax + float(idx) * step_h
        norm_mid = (float(idx) + 0.5) / float(_FIG2_CBAR_STEPS)
        band = Rectangle(
            (0.0, y_low),
            1.0,
            step_h * _FIG2_CBAR_OVERLAP_MULT,
            facecolor=cmap(norm_mid),
            edgecolor="none",
        )
        ax_cb.add_patch(band)

    ax_cb.set_xlim(0.0, 1.0)
    ax_cb.set_ylim(-vmax, vmax)
    ax_cb.set_xticks([])
    ax_cb.yaxis.tick_right()
    ax_cb.yaxis.set_label_position("right")
    ax_cb.set_yticks(ticks)
    zero_label = format(0.0, tick_fmt.lstrip("+"))
    ax_cb.set_yticklabels([format(v, tick_fmt) if v != 0.0 else zero_label for v in ticks])
    ax_cb.set_ylabel(label)


def build_fig2_collinearity_and_error_correlations(bundle: FullBenchmarkBundle) -> Figure:
    """Build Figure 2: Pure-vector 7x7 factor return correlations and signed RMS weight-error coupling (pp)."""
    apply_institutional_rcparams()
    s2 = bundle.collinearity_study
    rbsa_curve_mae = float(np.mean(s2.rbsa_per_asset_mae_pp[_FIG2_CURVE_SLICE_START:_FIG2_CURVE_SLICE_STOP]))
    prior_curve_mae = float(np.mean(s2.prior_model_per_asset_mae_pp[_FIG2_CURVE_SLICE_START:_FIG2_CURVE_SLICE_STOP]))

    fig = plt.figure(figsize=_FIG2_SIZE)
    gs = GridSpec(
        1,
        len(_FIG2_WIDTH_RATIOS),
        figure=fig,
        width_ratios=list(_FIG2_WIDTH_RATIOS),
        wspace=_FIG2_WSPACE,
        left=_FIG2_LEFT,
        right=_FIG2_RIGHT,
        top=_FIG2_TOP,
        bottom=_FIG2_BOTTOM,
    )
    ax_a = fig.add_subplot(gs[0, _FIG2_COL_PANEL_A])
    ax_cb_a = fig.add_subplot(gs[0, _FIG2_COL_CBAR_A])
    ax_b = fig.add_subplot(gs[0, _FIG2_COL_PANEL_B])
    ax_c = fig.add_subplot(gs[0, _FIG2_COL_PANEL_C])
    ax_cb_bc = fig.add_subplot(gs[0, _FIG2_COL_CBAR_BC])
    style_figure_and_axes(fig, (ax_a, ax_cb_a, ax_b, ax_c, ax_cb_bc), hide_top_right_spines=False)

    _draw_pure_vector_symmetric_heatmap(
        ax_a,
        s2.factor_return_corr,
        vmax=_FIG2_CORR_VMAX,
        value_fmt=".2f",
        title=f"(A) Factor Return Corr(X)\nCondition Number kappa = {s2.representative_condition_number:,.0f}",
        show_y_labels=True,
    )
    _draw_pure_vector_colorbar(
        ax_cb_a,
        vmax=_FIG2_CORR_VMAX,
        ticks=_FIG2_CORR_CBAR_TICKS,
        tick_fmt="+.1f",
        label="Factor Return Corr",
    )
    _draw_pure_vector_symmetric_heatmap(
        ax_b,
        s2.rbsa_error_signed_rms_pp,
        vmax=_FIG2_COUPLING_VMAX_PP,
        value_fmt="+.1f",
        title=(
            f"(B) Error Coupling — Classical RBSA (pp)\nsign(Cov)*sqrt(|Cov|) | Curve MAE = {rbsa_curve_mae:.2f} pp"
        ),
        show_y_labels=False,
    )
    curve_drop_pct = (1.0 - prior_curve_mae / rbsa_curve_mae) * _PCT_SCALE
    _draw_pure_vector_symmetric_heatmap(
        ax_c,
        s2.prior_model_error_signed_rms_pp,
        vmax=_FIG2_COUPLING_VMAX_PP,
        value_fmt="+.1f",
        title=(
            f"(C) Error Coupling — CovBlend + 2d + Prior (pp)\n"
            f"Curve 4-Node MAE = {prior_curve_mae:.2f} pp (-{curve_drop_pct:.1f}%)"
        ),
        show_y_labels=False,
    )
    _draw_pure_vector_colorbar(
        ax_cb_bc,
        vmax=_FIG2_COUPLING_VMAX_PP,
        ticks=_FIG2_COUPLING_CBAR_TICKS,
        tick_fmt="+.0f",
        label="Signed RMS Error Coupling (pp)",
    )

    fig.suptitle(
        "Figure 2 — Collinear Yield-Curve Diagnostics: Factor Return Correlations vs. Signed RMS Weight-Error Coupling (pp)",
        y=_SUPTITLE_Y_WIDE,
        fontsize=_SUPTITLE_FONT_SIZE,
        fontweight="bold",
        color=COLOR_NAVY,
    )
    return fig


def _plot_fig3_panel_a_stale_pricing(ax: Axes, bundle: FullBenchmarkBundle) -> None:
    rows = bundle.microstructure_study.stale_rows
    x_pct = [r.stale_fraction * _PCT_SCALE for r in rows]
    y_mag2 = [r.mag2_neg_ctrl_curve_mae_pp for r in rows]
    y_1d = [r.l2_1d_curve_mae_pp for r in rows]
    y_2d = [r.huber_2d_curve_mae_pp for r in rows]

    ax.plot(
        x_pct,
        y_mag2,
        color=COLOR_CRIMSON,
        linestyle="--",
        linewidth=_LINE_WIDTH_SECONDARY,
        marker="^",
        markersize=_MARKER_SIZE_STD,
        label="[Neg. Ctrl] Squared-Mag Wt",
    )
    ax.plot(
        x_pct,
        y_1d,
        color=COLOR_SLATE_BLUE,
        linestyle="-",
        linewidth=_LINE_WIDTH_SECONDARY,
        marker="o",
        markersize=_MARKER_SIZE_STD,
        label="1d L2 (CovBlend)",
    )
    ax.plot(
        x_pct,
        y_2d,
        color=COLOR_TEAL,
        linestyle="-",
        linewidth=_LINE_WIDTH_MAIN,
        marker="s",
        markersize=_MARKER_SIZE_STD,
        label="2d Huber + CovBlend",
    )
    ax.set_xlim(_FIG3_STALE_XLIM[0], _FIG3_STALE_XLIM[1])
    ax.set_ylim(_FIG3_STALE_YLIM[0], _FIG3_STALE_YLIM[1])
    ax.set_xticks(x_pct)
    ax.set_xticklabels([f"{int(v)}%" for v in x_pct])
    ax.set_xlabel("T+1 Stale-Pricing Lag Fraction")
    ax.set_ylabel("Curve 4-Node MAE (pp)")
    ax.set_title(
        "(A) T+1 Stale-Pricing Attenuation", fontsize=_PANEL_TITLE_SIZE, fontweight="bold", pad=_PANEL_TITLE_PAD
    )
    ax.grid(axis="y", color=COLOR_GRID_SLATE, alpha=_GRID_ALPHA)
    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor=COLOR_BADGE_FILL,
        edgecolor=COLOR_BADGE_BORDER,
        fontsize=_COMPACT_LEGEND_SIZE,
    )


def _plot_fig3_panel_b_socp_crisis(ax: Axes, bundle: FullBenchmarkBundle) -> None:
    s5 = bundle.socp_crisis_study
    x_periods = np.asarray(s5.eval_periods, dtype=np.float64)
    ax.axvspan(
        float(s5.crisis_start_eval_period),
        float(s5.crisis_end_eval_period),
        color=_FIG3_CRISIS_SHADE_COLOR,
        alpha=_FIG3_CRISIS_SHADE_ALPHA,
        label=f"{s5.crisis_vol_multiplier:.1f}x Vol Shock (P{s5.crisis_start_eval_period}-P{s5.crisis_end_eval_period})",
    )
    ax.axhline(
        s5.sigma_cap_bps,
        color=COLOR_MUTED_SLATE,
        linestyle="--",
        linewidth=_LINE_WIDTH_MARKER_RULE,
        label=f"Sigma Cap ({s5.sigma_cap_bps:.1f} bps)",
    )
    ax.plot(
        x_periods,
        s5.nosocp_daily_vol_bps,
        color=COLOR_SLATE_BLUE,
        linestyle=":",
        linewidth=_LINE_WIDTH_SECONDARY,
        label="Unconstrained QP",
    )
    ax.plot(
        x_periods,
        s5.soft_socp_daily_vol_bps,
        color=COLOR_TEAL,
        linestyle="-",
        linewidth=_LINE_WIDTH_MAIN,
        label=f"Soft-Slack SOCP ({s5.soft_infeasible_count} crashes)",
    )
    crash_x = np.asarray(s5.hard_infeasible_eval_periods, dtype=np.float64)
    crash_y = np.asarray([s5.nosocp_daily_vol_bps[p - 1] for p in s5.hard_infeasible_eval_periods], dtype=np.float64)
    ax.plot(
        crash_x,
        crash_y,
        color=COLOR_CRIMSON,
        linestyle="none",
        marker="x",
        markersize=_MARKER_SIZE_CRASH,
        markeredgewidth=2.0,
        label=f"Hard SOCP Crash ({s5.hard_infeasible_count} periods)",
    )

    ax.set_xlim(float(x_periods[0]), float(x_periods[-1]))
    ax.set_ylim(_FIG3_CRISIS_YLIM[0], _FIG3_CRISIS_YLIM[1])
    ax.set_xticks(_FIG3_CRISIS_XTICKS)
    ax.set_xticklabels([f"P{int(v)}" for v in _FIG3_CRISIS_XTICKS])
    ax.set_xlabel("OOS Evaluation Period (Cash <= 20%)")
    ax.set_ylabel("Portfolio Daily Volatility (bps)")
    ax.set_title(
        "(B) 2.5x Volatility Shock & SOCP Cones", fontsize=_PANEL_TITLE_SIZE, fontweight="bold", pad=_PANEL_TITLE_PAD
    )
    ax.grid(axis="y", color=COLOR_GRID_SLATE, alpha=_GRID_ALPHA)
    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor=COLOR_BADGE_FILL,
        edgecolor=COLOR_BADGE_BORDER,
        fontsize=_COMPACT_LEGEND_SIZE,
    )


def _plot_fig3_panel_c_solvers(ax: Axes, bundle: FullBenchmarkBundle) -> None:
    rows = bundle.solver_study.qp_parity_rows
    y_pos = np.arange(len(rows), dtype=np.float64)
    bar_colors = (COLOR_TEAL, COLOR_SLATE_BLUE, COLOR_MUTED_SLATE, COLOR_MUTED_SLATE)
    max_p95 = max(r.p95_solve_ms for r in rows)
    x_upper = max_p95 * _FIG3_SOLVER_XLIM_MULT
    text_pad = x_upper * _FIG3_SOLVER_TEXT_OFFSET_FRAC

    for idx, row in enumerate(rows):
        y_val = float(y_pos[idx])
        ax.barh(
            y_val,
            row.median_solve_ms,
            height=_FIG3_BAR_HEIGHT,
            color=bar_colors[idx % len(bar_colors)],
            edgecolor="none",
        )
        ax.plot(
            [row.median_solve_ms, row.p95_solve_ms], [y_val, y_val], color=COLOR_NAVY, linewidth=_LINE_WIDTH_SECONDARY
        )
        ax.plot(
            [row.p95_solve_ms, row.p95_solve_ms],
            [y_val - _FIG3_CAP_HALF_HEIGHT, y_val + _FIG3_CAP_HALF_HEIGHT],
            color=COLOR_NAVY,
            linewidth=_LINE_WIDTH_SECONDARY,
        )
        note = (
            f"{row.median_solve_ms:.2f} ms (Ref.)"
            if row.solver_name == "CVXOPT"
            else f"{row.median_solve_ms:.2f} ms ({row.agreement_digits_vs_cvxopt:.1f} dig.)"
        )
        ax.text(
            row.p95_solve_ms + text_pad,
            y_val,
            note,
            va="center",
            ha="left",
            fontsize=_ANNOTATION_FONT_SIZE,
            color=COLOR_NAVY,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([r.solver_name for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0.0, x_upper)
    ax.set_xlabel("Median & P95 Solve Latency (ms)")
    ax.set_title(
        "(C) 4-Solver QP Speed & Agreement", fontsize=_PANEL_TITLE_SIZE, fontweight="bold", pad=_PANEL_TITLE_PAD
    )
    ax.grid(axis="x", color=COLOR_GRID_SLATE, alpha=_GRID_ALPHA)


def build_fig3_microstructure_crisis_and_solvers(bundle: FullBenchmarkBundle) -> Figure:
    """Build Figure 3: T+1 stale-pricing sweep, 2.5x SOCP volatility crisis, and 4-solver QP speed/parity."""
    apply_institutional_rcparams()
    fig = plt.figure(figsize=_FIG3_SIZE)
    gs = GridSpec(
        1,
        len(_FIG3_WIDTH_RATIOS),
        figure=fig,
        width_ratios=list(_FIG3_WIDTH_RATIOS),
        wspace=_FIG3_WSPACE,
        left=_FIG3_LEFT,
        right=_FIG3_RIGHT,
        top=_FIG3_TOP,
        bottom=_FIG3_BOTTOM,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])
    style_figure_and_axes(fig, (ax_a, ax_b, ax_c))

    _plot_fig3_panel_a_stale_pricing(ax_a, bundle)
    _plot_fig3_panel_b_socp_crisis(ax_b, bundle)
    _plot_fig3_panel_c_solvers(ax_c, bundle)

    fig.suptitle(
        "Figure 3 — Microstructure T+1 Attenuation, 2.5x Volatility Crisis Resilience, and 4-Solver Optimality Parity",
        y=_SUPTITLE_Y_WIDE,
        fontsize=_SUPTITLE_FONT_SIZE,
        fontweight="bold",
        color=COLOR_NAVY,
    )
    return fig


def _ablation_bar_color(idx: int, is_neg_ctrl: bool) -> str:
    if idx == 0:
        return COLOR_MUTED_SLATE
    if is_neg_ctrl:
        return COLOR_AMBER if idx == 1 else COLOR_CRIMSON
    if idx >= _FIG4_TOP_DYNAMIC_INDEX_START:
        return COLOR_TEAL if idx == _FIG4_TOP_DYNAMIC_INDEX_START else COLOR_TEAL_DARK
    return COLOR_SLATE_BLUE


def _plot_fig4_panel_a_ablation(ax: Axes, bundle: FullBenchmarkBundle) -> None:
    rows = bundle.ablation_study.rows
    y_pos = np.arange(len(rows), dtype=np.float64)
    max_p90 = max(r.p90_mae_pp for r in rows)

    for idx, row in enumerate(rows):
        y_val = float(y_pos[idx])
        color = _ablation_bar_color(idx, row.is_negative_control)
        ax.barh(y_val, row.mean_mae_pp, height=_FIG4_BAR_HEIGHT, color=color, edgecolor="none")
        ax.plot([row.p10_mae_pp, row.p90_mae_pp], [y_val, y_val], color=COLOR_NAVY, linewidth=_LINE_WIDTH_SECONDARY)
        for end_x in (row.p10_mae_pp, row.p90_mae_pp):
            ax.plot(
                [end_x, end_x],
                [y_val - _FIG4_CAP_HALF_HEIGHT, y_val + _FIG4_CAP_HALF_HEIGHT],
                color=COLOR_NAVY,
                linewidth=_LINE_WIDTH_BOUNDARY,
            )
        ax.text(
            row.p90_mae_pp + _FIG4_TEXT_OFFSET_PP,
            y_val,
            f"{row.mean_mae_pp:.2f} pp",
            va="center",
            ha="left",
            fontsize=_ANNOTATION_FONT_SIZE,
            color=COLOR_NAVY,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(_ABLATION_COMPACT_LABELS)
    ax.invert_yaxis()
    ax.set_xlim(0.0, max_p90 * _FIG4_XLIM_MULT)
    ax.set_xlabel("Mean Weight MAE & [P10, P90] Range (pp)")
    ax.set_title(
        f"(A) {bundle.ablation_study.n_seeds}-Seed Monte Carlo Ablation Ladder",
        fontsize=_PANEL_TITLE_SIZE,
        fontweight="bold",
        pad=_PANEL_TITLE_PAD,
    )
    ax.grid(axis="x", color=COLOR_GRID_SLATE, alpha=_GRID_ALPHA)

    legend_items: list[Artist] = [
        Patch(facecolor=COLOR_MUTED_SLATE, label="Classical RBSA"),
        Patch(facecolor=COLOR_CRIMSON, label="Neg. Controls (Amber/Red)"),
        Patch(facecolor=COLOR_SLATE_BLUE, label="1d EWMA / Huber"),
        Patch(facecolor=COLOR_TEAL_DARK, label="2d Huber + Prior"),
        Line2D([0.0], [0.0], color=COLOR_NAVY, linewidth=_LINE_WIDTH_SECONDARY, label="[P10, P90] Range"),
    ]
    ax.legend(
        handles=legend_items,
        loc="lower right",
        frameon=True,
        facecolor=COLOR_BADGE_FILL,
        edgecolor=COLOR_BADGE_BORDER,
        fontsize=_COMPACT_LEGEND_SIZE,
    )


def _plot_fig4_panel_b_kappa_sweep(ax: Axes, bundle: FullBenchmarkBundle) -> None:
    k_rows = bundle.collinearity_study.kappa_rows
    kappas = [r.condition_number for r in k_rows]
    series_specs = (
        ([r.rbsa_mae_pp for r in k_rows], COLOR_MUTED_SLATE, "--", "o", "Classical Monthly RBSA"),
        ([r.isotropic_qp_mae_pp for r in k_rows], COLOR_SLATE_BLUE, "-.", "^", "EWMA + Isotropic QP"),
        ([r.covblend_huber_2d_mae_pp for r in k_rows], COLOR_TEAL, "-", "s", "CovBlend + Huber + 2d"),
        ([r.duration_prior_mae_pp for r in k_rows], COLOR_TEAL_DARK, "-", "D", "+ Noisy Duration Prior"),
    )
    for y_vals, col, lstyle, mrk, lbl in series_specs:
        ax.plot(
            kappas,
            y_vals,
            color=col,
            linestyle=lstyle,
            linewidth=_LINE_WIDTH_MAIN if lstyle == "-" else _LINE_WIDTH_SECONDARY,
            marker=mrk,
            markersize=_MARKER_SIZE_STD,
            label=lbl,
        )

    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(list(_FIG4_KAPPA_TICKS)))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(_FIG4_KAPPA_TICK_LABELS)
    ax.set_ylim(_FIG4_KAPPA_YLIM[0], _FIG4_KAPPA_YLIM[1])
    ax.set_xlabel("Funded Sample Condition Number kappa(Sigma)")
    ax.set_ylabel("Mean Weight MAE (pp)")
    ax.set_title(
        "(B) Yield-Curve Collinearity Sweep",
        fontsize=_PANEL_TITLE_SIZE,
        fontweight="bold",
        pad=_PANEL_TITLE_PAD,
    )
    ax.grid(axis="both", color=COLOR_GRID_SLATE, alpha=_GRID_ALPHA)
    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor=COLOR_BADGE_FILL,
        edgecolor=COLOR_BADGE_BORDER,
        fontsize=_COMPACT_LEGEND_SIZE,
    )


def build_fig4_multiseed_ablation_and_kappa_sweep(bundle: FullBenchmarkBundle) -> Figure:
    """Build Figure 4: Multi-seed ablation ladder with [P10, P90] whiskers and kappa(Sigma) sweep."""
    apply_institutional_rcparams()
    fig = plt.figure(figsize=_FIG4_SIZE)
    gs = GridSpec(
        1,
        2,
        figure=fig,
        width_ratios=list(_FIG4_WIDTH_RATIOS),
        wspace=_FIG4_WSPACE,
        left=_FIG4_LEFT,
        right=_FIG4_RIGHT,
        top=_FIG4_TOP,
        bottom=_FIG4_BOTTOM,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    style_figure_and_axes(fig, (ax_a, ax_b))

    _plot_fig4_panel_a_ablation(ax_a, bundle)
    _plot_fig4_panel_b_kappa_sweep(ax_b, bundle)

    fig.suptitle(
        f"Figure 4 — Monte Carlo Multi-Seed Ablation ({bundle.ablation_study.n_seeds} Seeds) & Yield-Curve Collinearity Sweep",
        y=_SUPTITLE_Y_WIDE,
        fontsize=_SUPTITLE_FONT_SIZE,
        fontweight="bold",
        color=COLOR_NAVY,
    )
    return fig


def _plot_fig5_panel_a_breaks(ax: Axes, bundle: FullBenchmarkBundle) -> None:
    row_01, row_001 = bundle.break_study.rows
    chi2_vals = (
        row_01.classical_chi2_null_false_alarm_pct,
        row_001.classical_chi2_null_false_alarm_pct,
        row_01.classical_chi2_alt_power_pct,
        row_001.classical_chi2_alt_power_pct,
    )
    hac_vals = (
        row_01.lm_hac_null_false_alarm_pct,
        row_001.lm_hac_null_false_alarm_pct,
        row_01.lm_hac_alt_power_pct,
        row_001.lm_hac_alt_power_pct,
    )
    cat_labels = (
        "H0 False Alarm\n(alpha = 1.0%)",
        "H0 False Alarm\n(alpha = 0.1%)",
        "H1 Power (+18 pp)\n(alpha = 1.0%)",
        "H1 Power (+18 pp)\n(alpha = 0.1%)",
    )
    x_centers = np.arange(len(cat_labels), dtype=np.float64)
    x_chi2 = x_centers - _FIG5_GROUP_HALF_OFFSET
    x_hac = x_centers + _FIG5_GROUP_HALF_OFFSET

    ax.bar(
        x_chi2,
        chi2_vals,
        width=_FIG5_GROUP_BAR_WIDTH,
        color=COLOR_CRIMSON,
        alpha=_FIG5_BAR_ALPHA,
        label="Classical Homoskedastic Chi-Square",
    )
    ax.bar(
        x_hac,
        hac_vals,
        width=_FIG5_GROUP_BAR_WIDTH,
        color=COLOR_TEAL,
        alpha=_FIG5_BAR_ALPHA,
        label="HC2 + Winsorized LM-HAC",
    )
    for x_pos, val in zip(x_chi2, chi2_vals, strict=True):
        ax.text(
            float(x_pos),
            val + _FIG5_BAR_LABEL_PAD_PCT,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=_ANNOTATION_FONT_SIZE,
            color=COLOR_CRIMSON,
        )
    for x_pos, val in zip(x_hac, hac_vals, strict=True):
        ax.text(
            float(x_pos),
            val + _FIG5_BAR_LABEL_PAD_PCT,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=_ANNOTATION_FONT_SIZE,
            color=COLOR_TEAL_DARK,
        )

    ax.set_xticks(x_centers)
    ax.set_xticklabels(cat_labels)
    ax.set_ylim(_FIG5_BREAK_YLIM[0], _FIG5_BREAK_YLIM[1])
    ax.set_ylabel("Rejection / Detection Rate (%)")
    ax.set_title(
        f"(A) Break Size (H0 Fat Tails) & Power ({bundle.break_study.n_replications} Reps)",
        fontsize=_PANEL_TITLE_SIZE,
        fontweight="bold",
        pad=_PANEL_TITLE_PAD,
    )
    ax.grid(axis="y", color=COLOR_GRID_SLATE, alpha=_GRID_ALPHA)
    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor=COLOR_BADGE_FILL,
        edgecolor=COLOR_BADGE_BORDER,
        fontsize=_COMPACT_LEGEND_SIZE,
    )


def _plot_fig5_panel_b_scaling(ax: Axes, bundle: FullBenchmarkBundle) -> None:
    cells = bundle.solver_study.scaling_grid
    k_vals = [float(k) for k in bundle.solver_study.k_grid]
    by_kw = {(c.n_assets, c.window_days): c for c in cells}

    qp_126 = [by_kw[(int(k), _FIG5_WINDOW_SHORT)].qp_median_solve_ms for k in k_vals]
    qp_504 = [by_kw[(int(k), _FIG5_WINDOW_LONG)].qp_median_solve_ms for k in k_vals]
    hb_126 = [by_kw[(int(k), _FIG5_WINDOW_SHORT)].huber_median_solve_ms for k in k_vals]
    hb_504 = [by_kw[(int(k), _FIG5_WINDOW_LONG)].huber_median_solve_ms for k in k_vals]

    curve_specs = (
        (qp_126, COLOR_SLATE_BLUE, "--", "o", "L2 QP (W = 126d)"),
        (qp_504, COLOR_NAVY, "-", "s", "L2 QP (W = 504d)"),
        (hb_126, COLOR_TEAL, "--", "^", "Auto-MAD Huber (W = 126d)"),
        (hb_504, COLOR_TEAL_DARK, "-", "D", "Auto-MAD Huber (W = 504d)"),
    )
    for y_ms, col, lstyle, mrk, lbl in curve_specs:
        ax.plot(
            k_vals,
            y_ms,
            color=col,
            linestyle=lstyle,
            linewidth=_LINE_WIDTH_MAIN if lstyle == "-" else _LINE_WIDTH_SECONDARY,
            marker=mrk,
            markersize=_MARKER_SIZE_STD,
            label=lbl,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(_FIG5_XLIM_K[0], _FIG5_XLIM_K[1])
    ax.set_ylim(_FIG5_MS_YLIM[0], _FIG5_MS_YLIM[1])
    ax.xaxis.set_major_locator(FixedLocator(list(_FIG5_K_TICKS)))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(_FIG5_K_TICK_LABELS)
    ax.yaxis.set_major_locator(FixedLocator(list(_FIG5_MS_TICKS)))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels(_FIG5_MS_TICK_LABELS)

    ax.set_xlabel("Number of Funded Assets (K)")
    ax.set_ylabel("Median Solve Latency (ms, log scale)")
    ax.set_title(
        "(B) Clarabel Interior-Point Latency Scaling (K x W)",
        fontsize=_PANEL_TITLE_SIZE,
        fontweight="bold",
        pad=_PANEL_TITLE_PAD,
    )
    ax.grid(axis="both", color=COLOR_GRID_SLATE, alpha=_GRID_ALPHA)
    ax.legend(
        loc="upper left",
        ncol=2,
        frameon=True,
        facecolor=COLOR_BADGE_FILL,
        edgecolor=COLOR_BADGE_BORDER,
        fontsize=_COMPACT_LEGEND_SIZE,
    )


def build_fig5_lm_hac_breaks_and_scaling(bundle: FullBenchmarkBundle) -> Figure:
    """Build Figure 5: LM-HAC vs classical chi-square break detection and Clarabel K x W scaling."""
    apply_institutional_rcparams()
    fig = plt.figure(figsize=_FIG5_SIZE)
    gs = GridSpec(
        1,
        2,
        figure=fig,
        width_ratios=list(_FIG5_WIDTH_RATIOS),
        wspace=_FIG5_WSPACE,
        left=_FIG5_LEFT,
        right=_FIG5_RIGHT,
        top=_FIG5_TOP,
        bottom=_FIG5_BOTTOM,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    style_figure_and_axes(fig, (ax_a, ax_b))

    _plot_fig5_panel_a_breaks(ax_a, bundle)
    _plot_fig5_panel_b_scaling(ax_b, bundle)

    fig.suptitle(
        "Figure 5 — Heavy-Tailed Structural-Break Control (LM-HAC vs. Chi-Square) & Clarabel Solve Latency Scaling",
        y=_SUPTITLE_Y_WIDE,
        fontsize=_SUPTITLE_FONT_SIZE,
        fontweight="bold",
        color=COLOR_NAVY,
    )
    return fig


def render_all_benchmark_figures(
    bundle: FullBenchmarkBundle,
    assets_dir: Path,
    *,
    png_preview_dir: Path | None = None,
) -> tuple[Path, ...]:
    """Build, audit for 0-px visual overlaps, and export all 5 deterministic pure-vector SVG figures."""
    builders: tuple[tuple[str, Callable[[FullBenchmarkBundle], Figure]], ...] = (
        (FIG1_FILENAME, build_fig1_portfolio_share_vs_naive),
        (FIG2_FILENAME, build_fig2_collinearity_and_error_correlations),
        (FIG3_FILENAME, build_fig3_microstructure_crisis_and_solvers),
        (FIG4_FILENAME, build_fig4_multiseed_ablation_and_kappa_sweep),
        (FIG5_FILENAME, build_fig5_lm_hac_breaks_and_scaling),
    )
    written_paths: list[Path] = []
    for filename, builder_fn in builders:
        fig = builder_fn(bundle)
        try:
            svg_out = assets_dir / filename
            png_out = (png_preview_dir / filename.replace(".svg", ".png")) if png_preview_dir is not None else None
            written_paths.append(export_deterministic_svg(fig, svg_out, png_preview_path=png_out))
        finally:
            plt.close(fig)
    return tuple(written_paths)
