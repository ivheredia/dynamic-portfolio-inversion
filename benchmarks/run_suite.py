"""CLI runner and zero-drift verification gate for the 6-study Monte Carlo benchmark suite."""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from benchmarks.figures_catalog import (
    DETERMINISTIC_SVG_FILENAMES,
    FIGURE_FILENAMES,
    render_all_benchmark_figures,
)
from benchmarks.markdown_report import (
    FullBenchmarkBundle,
    check_benchmarks_markdown_sync,
    format_benchmarks_markdown,
)
from benchmarks.plotting_style_and_qa import _atomic_write_text
from benchmarks.studies_ablation_and_collinearity import (
    DEFAULT_ABLATION_SEEDS,
    DEFAULT_BASE_SEED,
    DEFAULT_COLLINEARITY_SEEDS,
    run_ablation_study,
    run_collinearity_and_overlay_study,
)
from benchmarks.studies_microstructure_and_breaks import (
    DEFAULT_BREAK_REPLICATIONS,
    DEFAULT_MICROSTRUCTURE_SEEDS,
    run_break_detector_study,
    run_microstructure_and_kish_study,
)
from benchmarks.studies_socp_and_solvers import (
    DEFAULT_SOLVER_TRIALS,
    run_socp_crisis_study,
    run_solver_parity_and_scaling_study,
)
from examples.collinear_curve_benchmark import run_collinear_curve_benchmark
from portfolio_inversion import (
    DynamicAdaptationConfig,
    RollingResult,
    SyntheticFundDataset,
    build_dynamic_step_adapter,
    invert_rolling,
)

THIS_DIR: Final[Path] = Path(__file__).resolve().parent
DEFAULT_DOCS_DIR: Final[Path] = THIS_DIR.parent / "docs"
BENCHMARKS_MD_FILENAME: Final[str] = "BENCHMARKS.md"
ASSETS_SUBDIR_NAME: Final[str] = "assets"

_QUICK_ABLATION_SEEDS: Final[int] = 4
_QUICK_COLLINEARITY_SEEDS: Final[int] = 3
_QUICK_MICROSTRUCTURE_SEEDS: Final[int] = 3
_QUICK_BREAK_REPLICATIONS: Final[int] = 60
_QUICK_SOLVER_TRIALS: Final[int] = 2

_REP_WINDOW_DAYS: Final[int] = 126
_REP_HALFLIFE_DAYS: Final[float] = 35.0
_REP_WARM_START_DAYS: Final[int] = 252
_REP_DYNAMIC_BLOCK_DAYS: Final[int] = 2


@dataclass(frozen=True, slots=True)
class _SuiteModeBudget:
    ablation_seeds: int
    collinearity_seeds: int
    microstructure_seeds: int
    break_replications: int
    solver_trials: int


_MODE_BUDGETS: Final[dict[str, _SuiteModeBudget]] = {
    "quick": _SuiteModeBudget(
        ablation_seeds=_QUICK_ABLATION_SEEDS,
        collinearity_seeds=_QUICK_COLLINEARITY_SEEDS,
        microstructure_seeds=_QUICK_MICROSTRUCTURE_SEEDS,
        break_replications=_QUICK_BREAK_REPLICATIONS,
        solver_trials=_QUICK_SOLVER_TRIALS,
    ),
    "full": _SuiteModeBudget(
        ablation_seeds=DEFAULT_ABLATION_SEEDS,
        collinearity_seeds=DEFAULT_COLLINEARITY_SEEDS,
        microstructure_seeds=DEFAULT_MICROSTRUCTURE_SEEDS,
        break_replications=DEFAULT_BREAK_REPLICATIONS,
        solver_trials=DEFAULT_SOLVER_TRIALS,
    ),
}


def _compute_representative_rollings(
    dataset: SyntheticFundDataset,
) -> tuple[RollingResult, RollingResult]:
    rbsa_rolling = invert_rolling(
        dataset.X_daily,
        dataset.y_daily,
        dataset.constraints,
        period_starts=dataset.period_starts,
        period_ends=dataset.period_ends,
        eval_start_period=dataset.eval_start_period,
        window_days=dataset.config.days_per_period,
        halflife_days=None,
        warm_start_days=0,
        loss="l2",
        lam_turn=0.0,
    )
    dynamic_cfg = DynamicAdaptationConfig(
        window_days=_REP_WINDOW_DAYS,
        halflife_days=_REP_HALFLIFE_DAYS,
        block_days=_REP_DYNAMIC_BLOCK_DAYS,
    )
    dynamic_adapter = build_dynamic_step_adapter(
        dataset.constraints,
        period_starts=dataset.period_starts,
        period_ends=dataset.period_ends,
        config=dynamic_cfg,
    )
    dynamic_rolling = invert_rolling(
        dataset.X_daily,
        dataset.y_daily,
        dataset.constraints,
        period_starts=dataset.period_starts,
        period_ends=dataset.period_ends,
        eval_start_period=dataset.eval_start_period,
        window_days=_REP_WINDOW_DAYS,
        halflife_days=_REP_HALFLIFE_DAYS,
        warm_start_days=_REP_WARM_START_DAYS,
        loss="huber",
        penalty_metric="cov_blend",
        block_days=_REP_DYNAMIC_BLOCK_DAYS,
        preserve_unblocked_kish=True,
        step_adapter=dynamic_adapter,
    )
    return rbsa_rolling, dynamic_rolling


def execute_benchmark_suite(
    *,
    mode: str = "full",
    base_seed: int = DEFAULT_BASE_SEED,
) -> FullBenchmarkBundle:
    """Execute the representative showcase and all 6 Monte Carlo studies under ``mode``."""
    if mode not in _MODE_BUDGETS:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {tuple(_MODE_BUDGETS)}.")
    if base_seed < 0:
        raise ValueError(f"base_seed must be >= 0, got {base_seed}.")

    budget = _MODE_BUDGETS[mode]
    rep_dataset, rep_rows = run_collinear_curve_benchmark(seed=base_seed)
    rep_rbsa, rep_dynamic = _compute_representative_rollings(rep_dataset)

    s1 = run_ablation_study(n_seeds=budget.ablation_seeds, base_seed=base_seed)
    s2 = run_collinearity_and_overlay_study(n_seeds=budget.collinearity_seeds, base_seed=base_seed)
    s3 = run_microstructure_and_kish_study(n_seeds=budget.microstructure_seeds, base_seed=base_seed)
    s4 = run_break_detector_study(n_replications=budget.break_replications, base_seed=base_seed)
    s5 = run_socp_crisis_study(seed=base_seed)
    s6 = run_solver_parity_and_scaling_study(n_trials=budget.solver_trials, base_seed=base_seed)

    return FullBenchmarkBundle(
        mode=mode,
        base_seed=base_seed,
        representative_dataset=rep_dataset,
        representative_rows=rep_rows,
        representative_rbsa_rolling=rep_rbsa,
        representative_dynamic_rolling=rep_dynamic,
        ablation_study=s1,
        collinearity_study=s2,
        microstructure_study=s3,
        break_study=s4,
        socp_crisis_study=s5,
        solver_study=s6,
    )


def _verify_committed_svg_file(committed_path: Path, fresh_path: Path, *, require_byte_identity: bool) -> list[str]:
    if not committed_path.is_file():
        return [f"Missing committed SVG figure: {committed_path}"]
    svg_bytes = committed_path.read_bytes()
    if not svg_bytes:
        return [f"Empty committed SVG figure: {committed_path}"]
    svg_text = svg_bytes.decode("utf-8")
    issues: list[str] = []
    if "dc:date" in svg_text:
        issues.append(f"{committed_path.name} contains non-deterministic dc:date metadata.")
    if "image/png;base64" in svg_text:
        issues.append(f"{committed_path.name} embeds a rasterized base64 PNG image.")
    if "$" in svg_text:
        issues.append(f"{committed_path.name} contains a forbidden '$' character.")
    if require_byte_identity and svg_bytes != fresh_path.read_bytes():
        issues.append(f"{committed_path.name} differs byte-for-byte from freshly rendered deterministic SVG.")
    return issues


def _run_check_mode(
    bundle: FullBenchmarkBundle,
    output_dir: Path,
    *,
    png_preview_dir: Path | None,
) -> int:
    errors: list[str] = []
    md_path = output_dir / BENCHMARKS_MD_FILENAME
    if not md_path.is_file():
        errors.append(f"Missing committed benchmark report: {md_path}")
    else:
        errors.extend(check_benchmarks_markdown_sync(md_path.read_text(encoding="utf-8"), bundle))

    committed_assets = output_dir / ASSETS_SUBDIR_NAME
    deterministic_set = frozenset(DETERMINISTIC_SVG_FILENAMES)
    with tempfile.TemporaryDirectory() as tmp_raw:
        fresh_assets = Path(tmp_raw) / ASSETS_SUBDIR_NAME
        render_all_benchmark_figures(bundle, fresh_assets, png_preview_dir=png_preview_dir)
        for fname in FIGURE_FILENAMES:
            errors.extend(
                _verify_committed_svg_file(
                    committed_assets / fname,
                    fresh_assets / fname,
                    require_byte_identity=(fname in deterministic_set),
                )
            )

    if errors:
        print(f"[BENCHMARK SYNC FAILURE] {len(errors)} issue(s) detected:", file=sys.stderr)
        for item in errors:
            print(f"  - {item}", file=sys.stderr)
        return 1

    print(
        f"[OK] Benchmark suite --check passed (mode={bundle.mode}, "
        f"{len(FIGURE_FILENAMES)} 0-px audited SVGs, verbatim BENCHMARKS.md sync)."
    )
    return 0


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate or verify the 6-study Monte Carlo benchmark report and 5 pure-vector SVG figures."
    )
    parser.add_argument(
        "--mode",
        choices=("quick", "full"),
        default="full",
        help="Execution budget: 'quick' (4 seeds, CI < 8s) or 'full' (50 seeds, canonical docs/).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_DOCS_DIR,
        help="Target directory for BENCHMARKS.md and assets/fig1..5.svg (default: docs/).",
    )
    parser.add_argument(
        "--png-preview-dir",
        type=Path,
        default=None,
        help="Optional directory to export 200-DPI PNG previews for visual QA.",
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=DEFAULT_BASE_SEED,
        help="Deterministic base RNG seed (default: 2026).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify committed BENCHMARKS.md and deterministic SVGs without overwriting output-dir.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for generating or checking ``docs/BENCHMARKS.md`` and ``docs/assets/fig*.svg``."""
    args = _build_arg_parser().parse_args(argv)
    t0 = time.perf_counter()
    bundle = execute_benchmark_suite(mode=args.mode, base_seed=args.base_seed)
    output_dir = Path(args.output_dir)
    preview_dir = Path(args.png_preview_dir) if args.png_preview_dir is not None else None

    if args.check:
        return _run_check_mode(bundle, output_dir, png_preview_dir=preview_dir)

    assets_dir = output_dir / ASSETS_SUBDIR_NAME
    written_svgs = render_all_benchmark_figures(bundle, assets_dir, png_preview_dir=preview_dir)
    md_path = output_dir / BENCHMARKS_MD_FILENAME
    _atomic_write_text(md_path, format_benchmarks_markdown(bundle))
    elapsed = time.perf_counter() - t0
    print(
        f"[OK] Wrote {md_path} and {len(written_svgs)} pure-vector SVGs in {assets_dir} "
        f"(mode={args.mode}, elapsed={elapsed:.2f}s)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
