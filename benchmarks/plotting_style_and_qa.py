"""Institutional Matplotlib styling, pure-vector deterministic SVG export, and 0-px overlap QA."""

from __future__ import annotations

import io
import os
import re
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")

from matplotlib.axes import Axes
from matplotlib.axis import Axis
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.text import Text
from matplotlib.transforms import Bbox, BboxBase

# Institutional sober color palette (100% opaque white canvas for GitHub Light & Dark Mode)
COLOR_WHITE: Final[str] = "#FFFFFF"
COLOR_NAVY: Final[str] = "#0F172A"
COLOR_SLATE_BLUE: Final[str] = "#3B6998"
COLOR_INDIGO: Final[str] = "#4338CA"
COLOR_TEAL: Final[str] = "#0D9488"
COLOR_TEAL_DARK: Final[str] = "#115E59"
COLOR_AMBER: Final[str] = "#D97706"
COLOR_CRIMSON: Final[str] = "#DC2626"
COLOR_MUTED_SLATE: Final[str] = "#64748B"
COLOR_SPINE_SLATE: Final[str] = "#94A3B8"
COLOR_GRID_SLATE: Final[str] = "#E2E8F0"
COLOR_BADGE_FILL: Final[str] = "#F8FAFC"
COLOR_BADGE_BORDER: Final[str] = "#CBD5E1"

SVG_HASHSALT: Final[str] = "dpi-v010"
FONT_STACK: Final[tuple[str, ...]] = (
    "Inter",
    "-apple-system",
    "BlinkMacSystemFont",
    "DejaVu Sans",
    "Arial",
    "sans-serif",
)

DEFAULT_OVERLAP_TOLERANCE_PX: Final[float] = 0.5
PNG_PREVIEW_DPI: Final[int] = 200

_BASE_FONT_SIZE: Final[float] = 9.5
_AXES_TITLE_SIZE: Final[float] = 10.5
_AXES_LABEL_SIZE: Final[float] = 9.0
_TICK_LABEL_SIZE: Final[float] = 8.5
_LEGEND_FONT_SIZE: Final[float] = 8.5
_SPINE_WIDTH: Final[float] = 0.8
_GRID_WIDTH: Final[float] = 0.6

_DC_DATE_RE: Final[re.Pattern[str]] = re.compile(r"\s*<dc:date>.*?</dc:date>", flags=re.DOTALL)


@dataclass(frozen=True, slots=True)
class _VisibleTextBox:
    role: str
    text: str
    bbox: Bbox


def apply_institutional_rcparams() -> None:
    """Configure deterministic pure-vector SVG rendering and institutional typography."""
    matplotlib.rcParams.update(
        {
            "svg.fonttype": "none",
            "svg.hashsalt": SVG_HASHSALT,
            "font.family": "sans-serif",
            "font.sans-serif": list(FONT_STACK),
            "font.size": _BASE_FONT_SIZE,
            "axes.titlesize": _AXES_TITLE_SIZE,
            "axes.labelsize": _AXES_LABEL_SIZE,
            "xtick.labelsize": _TICK_LABEL_SIZE,
            "ytick.labelsize": _TICK_LABEL_SIZE,
            "legend.fontsize": _LEGEND_FONT_SIZE,
            "figure.facecolor": COLOR_WHITE,
            "axes.facecolor": COLOR_WHITE,
            "savefig.facecolor": COLOR_WHITE,
            "savefig.edgecolor": "none",
            "savefig.transparent": False,
            "axes.edgecolor": COLOR_SPINE_SLATE,
            "axes.linewidth": _SPINE_WIDTH,
            "axes.labelcolor": COLOR_NAVY,
            "xtick.color": COLOR_NAVY,
            "ytick.color": COLOR_NAVY,
            "text.color": COLOR_NAVY,
            "grid.color": COLOR_GRID_SLATE,
            "grid.linewidth": _GRID_WIDTH,
            "axes.unicode_minus": False,
        }
    )


def style_figure_and_axes(
    fig: Figure,
    axes: Sequence[Axes],
    *,
    hide_top_right_spines: bool = True,
) -> None:
    """Apply solid white opaque canvas backgrounds and clean institutional spine styling."""
    fig.patch.set_facecolor(COLOR_WHITE)
    fig.patch.set_alpha(1.0)
    for ax in axes:
        ax.set_facecolor(COLOR_WHITE)
        for side in ("left", "bottom", "top", "right"):
            ax.spines[side].set_color(COLOR_SPINE_SLATE)
            ax.spines[side].set_linewidth(_SPINE_WIDTH)
        if hide_top_right_spines:
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)


def _append_text_box(
    txt: Text,
    role: str,
    *,
    seen_ids: set[int],
    out: list[_VisibleTextBox],
) -> None:
    obj_id = id(txt)
    if obj_id in seen_ids or not txt.get_visible():
        return
    content = txt.get_text().strip()
    if not content:
        return
    if "$" in content:
        raise AssertionError(f"Forbidden '$' character found in Matplotlib text {content!r} ({role}).")
    bbox = txt.get_window_extent()
    if bbox.width <= 0.0 or bbox.height <= 0.0:
        return
    seen_ids.add(obj_id)
    out.append(_VisibleTextBox(role=role, text=content, bbox=bbox))


def _collect_legend_boxes(
    legend: Legend | None,
    prefix: str,
    *,
    seen_ids: set[int],
    out: list[_VisibleTextBox],
) -> None:
    if legend is None or not legend.get_visible():
        return
    _append_text_box(legend.get_title(), f"{prefix}.legend_title", seen_ids=seen_ids, out=out)
    for idx, txt in enumerate(legend.get_texts()):
        _append_text_box(txt, f"{prefix}.legend[{idx}]", seen_ids=seen_ids, out=out)


def _collect_axis_tick_boxes(
    axis_obj: Axis,
    limits: tuple[float, float],
    prefix: str,
    *,
    seen_ids: set[int],
    out: list[_VisibleTextBox],
) -> None:
    lo, hi = (limits[0], limits[1]) if limits[0] <= limits[1] else (limits[1], limits[0])
    span_tol = 1e-9 * max(1.0, abs(hi - lo))
    for idx, tick in enumerate(axis_obj.get_major_ticks()):
        loc = float(tick.get_loc())
        if loc < lo - span_tol or loc > hi + span_tol:
            continue
        _append_text_box(tick.label1, f"{prefix}.tick1[{idx}]", seen_ids=seen_ids, out=out)
        _append_text_box(tick.label2, f"{prefix}.tick2[{idx}]", seen_ids=seen_ids, out=out)


def _collect_single_axes_boxes(
    ax: Axes,
    ax_idx: int,
    *,
    seen_ids: set[int],
    out: list[_VisibleTextBox],
) -> None:
    if not ax.get_visible():
        return
    prefix = f"ax[{ax_idx}]"
    _append_text_box(ax.title, f"{prefix}.title", seen_ids=seen_ids, out=out)
    for side_attr in ("_left_title", "_right_title"):
        maybe_title = getattr(ax, side_attr, None)
        if isinstance(maybe_title, Text):
            _append_text_box(maybe_title, f"{prefix}.{side_attr}", seen_ids=seen_ids, out=out)

    _append_text_box(ax.xaxis.label, f"{prefix}.xlabel", seen_ids=seen_ids, out=out)
    _append_text_box(ax.yaxis.label, f"{prefix}.ylabel", seen_ids=seen_ids, out=out)
    _append_text_box(ax.xaxis.get_offset_text(), f"{prefix}.xoffset", seen_ids=seen_ids, out=out)
    _append_text_box(ax.yaxis.get_offset_text(), f"{prefix}.yoffset", seen_ids=seen_ids, out=out)

    _collect_axis_tick_boxes(ax.xaxis, ax.get_xlim(), f"{prefix}.x", seen_ids=seen_ids, out=out)
    _collect_axis_tick_boxes(ax.yaxis, ax.get_ylim(), f"{prefix}.y", seen_ids=seen_ids, out=out)

    for txt_idx, txt in enumerate(ax.texts):
        _append_text_box(txt, f"{prefix}.text[{txt_idx}]", seen_ids=seen_ids, out=out)
    _collect_legend_boxes(ax.get_legend(), prefix, seen_ids=seen_ids, out=out)


def _collect_all_figure_text_boxes(fig: Figure) -> list[_VisibleTextBox]:
    seen_ids: set[int] = set()
    boxes: list[_VisibleTextBox] = []
    for idx, txt in enumerate(fig.texts):
        _append_text_box(txt, f"fig.text[{idx}]", seen_ids=seen_ids, out=boxes)
    for leg_idx, legend in enumerate(fig.legends):
        _collect_legend_boxes(legend, f"fig.legend[{leg_idx}]", seen_ids=seen_ids, out=boxes)
    for ax_idx, ax in enumerate(fig.axes):
        _collect_single_axes_boxes(ax, ax_idx, seen_ids=seen_ids, out=boxes)
    return boxes


def _verify_canvas_containment(
    boxes: Sequence[_VisibleTextBox],
    fig_bbox: BboxBase,
    tolerance_px: float,
) -> None:
    for item in boxes:
        outside = (
            item.bbox.x0 < fig_bbox.x0 - tolerance_px
            or item.bbox.y0 < fig_bbox.y0 - tolerance_px
            or item.bbox.x1 > fig_bbox.x1 + tolerance_px
            or item.bbox.y1 > fig_bbox.y1 + tolerance_px
        )
        if outside:
            raise AssertionError(
                f"Text {item.text!r} ({item.role}) overflows figure canvas bounds "
                f"({fig_bbox.x0:.1f}, {fig_bbox.y0:.1f}, {fig_bbox.x1:.1f}, {fig_bbox.y1:.1f}) "
                f"with bbox ({item.bbox.x0:.1f}, {item.bbox.y0:.1f}, {item.bbox.x1:.1f}, {item.bbox.y1:.1f})."
            )


def _verify_pairwise_disjoint(boxes: Sequence[_VisibleTextBox], tolerance_px: float) -> None:
    n_boxes = len(boxes)
    for idx_a in range(n_boxes):
        box_a = boxes[idx_a]
        for idx_b in range(idx_a + 1, n_boxes):
            box_b = boxes[idx_b]
            overlap_w = min(box_a.bbox.x1, box_b.bbox.x1) - max(box_a.bbox.x0, box_b.bbox.x0)
            overlap_h = min(box_a.bbox.y1, box_b.bbox.y1) - max(box_a.bbox.y0, box_b.bbox.y0)
            if overlap_w > tolerance_px and overlap_h > tolerance_px:
                raise AssertionError(
                    f"Visual text overlap ({overlap_w:.2f}px x {overlap_h:.2f}px > {tolerance_px:.2f}px) "
                    f"between {box_a.text!r} ({box_a.role}) and {box_b.text!r} ({box_b.role})."
                )


def assert_zero_visual_overlaps(
    fig: Figure,
    *,
    tolerance_px: float = DEFAULT_OVERLAP_TOLERANCE_PX,
) -> None:
    """Assert that no visible text overflows the canvas or overlaps another text by ``> tolerance_px``."""
    if tolerance_px < 0.0:
        raise ValueError(f"tolerance_px must be >= 0.0, got {tolerance_px}.")
    fig.canvas.draw()
    boxes = _collect_all_figure_text_boxes(fig)
    _verify_canvas_containment(boxes, fig.bbox, tolerance_px)
    _verify_pairwise_disjoint(boxes, tolerance_px)


def _atomic_write_text(target_path: Path, content: str) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_raw = tempfile.mkstemp(
        prefix=f".{target_path.name}.",
        suffix=".tmp",
        dir=str(target_path.parent),
    )
    tmp_path = Path(tmp_raw)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        tmp_path.replace(target_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_png_preview(fig: Figure, png_preview_path: Path) -> None:
    png_preview_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_raw = tempfile.mkstemp(
        prefix=f".{png_preview_path.name}.",
        suffix=".tmp",
        dir=str(png_preview_path.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_raw)
    try:
        fig.savefig(
            tmp_path,
            format="png",
            dpi=PNG_PREVIEW_DPI,
            facecolor=COLOR_WHITE,
            edgecolor="none",
            transparent=False,
        )
        tmp_path.replace(png_preview_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def export_deterministic_svg(
    fig: Figure,
    out_path: Path,
    *,
    png_preview_path: Path | None = None,
) -> Path:
    """Audit 0-px text overlaps, strip variable ``<dc:date>``, and atomically write a pure-vector SVG."""
    fig.patch.set_facecolor(COLOR_WHITE)
    fig.patch.set_alpha(1.0)
    assert_zero_visual_overlaps(fig)

    svg_buffer = io.StringIO()
    fig.savefig(
        svg_buffer,
        format="svg",
        facecolor=COLOR_WHITE,
        edgecolor="none",
        transparent=False,
    )
    cleaned_svg = _DC_DATE_RE.sub("", svg_buffer.getvalue())
    if "dc:date" in cleaned_svg:
        raise AssertionError(f"Residual dc:date metadata remained in SVG output for {out_path.name}.")
    if "image/png;base64" in cleaned_svg:
        raise AssertionError(f"Embedded base64 raster PNG detected in pure-vector SVG {out_path.name}.")

    _atomic_write_text(out_path, cleaned_svg)
    if png_preview_path is not None:
        _atomic_write_png_preview(fig, png_preview_path)
    return out_path
