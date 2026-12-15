"""Unit, Hypothesis, and README-parity tests for portfolio_inversion.synthetic and collinear_curve_benchmark."""

from __future__ import annotations

import contextlib
import io
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, cast

import hypothesis.strategies as st
import numpy as np
import pytest
from hypothesis import given, settings

import portfolio_inversion as pi
from benchmarks.markdown_report import VERIFIED_BENCHMARK_REFERENCES
from examples.collinear_curve_benchmark import (
    BenchmarkRow,
    format_markdown_table,
    run_collinear_curve_benchmark,
)
from portfolio_inversion.synthetic import (
    SyntheticFundDataset,
    SyntheticMarketConfig,
    WeightRecoveryMetrics,
    evaluate_weight_recovery,
    generate_synthetic_fund,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_7_ASSETS = (
    "short_rate",
    "govt_mid",
    "govt_long",
    "linker_long",
    "corp_credit",
    "global_equity",
    "fx_forward_overlay",
)


def test_synthetic_top_level_reexports() -> None:
    for symbol in (
        "SyntheticMarketConfig",
        "SyntheticFundDataset",
        "WeightRecoveryMetrics",
        "generate_synthetic_fund",
        "evaluate_weight_recovery",
    ):
        assert hasattr(pi, symbol), f"Missing top-level export: {symbol}"
        assert symbol in pi.__all__, f"Missing __all__ entry: {symbol}"


def test_default_synthetic_fund_factor_structure_drift_and_non_circularity() -> None:
    dataset = generate_synthetic_fund()
    assert isinstance(dataset, SyntheticFundDataset)
    assert dataset.asset_names == EXPECTED_7_ASSETS
    assert dataset.funded_mask.dtype == np.bool_
    assert tuple(dataset.funded_mask.tolist()) == (True, True, True, True, True, True, False)

    total_days = dataset.config.n_periods * dataset.config.days_per_period
    assert dataset.X_daily.shape == (total_days, 7)
    assert dataset.y_daily.shape == (total_days,)
    assert dataset.w_target_periods.shape == (dataset.config.n_periods, 7)
    assert dataset.w_true_periods.shape == (dataset.config.n_periods, 7)
    assert dataset.w_true_daily.shape == (total_days, 7)
    assert dataset.eval_start_period == dataset.config.warmup_periods == 12
    assert dataset.regime_shift_period == dataset.config.regime_shift_period == 26

    # Collinear fixed-income factor structure
    assert dataset.config.stale_fraction == pytest.approx(0.08)
    assert dataset.config.idiosyncratic_noise_bps == pytest.approx(4.5)
    assert dataset.config.basis_tracking_noise_bps == pytest.approx(1.8)
    assert dataset.config.outlier_prob == pytest.approx(0.014)
    assert dataset.config.outlier_scale_bps == pytest.approx(55.0)
    assert dataset.condition_number >= 4500.0
    assert np.isclose(dataset.condition_number, float(np.linalg.cond(dataset.true_covariance)), rtol=1e-12)
    pop_corr_mid_long = float(
        dataset.true_covariance[1, 2] / np.sqrt(dataset.true_covariance[1, 1] * dataset.true_covariance[2, 2])
    )
    sample_corr_mid_long = float(np.corrcoef(dataset.X_daily[:, 1], dataset.X_daily[:, 2])[0, 1])
    assert pop_corr_mid_long >= 0.92
    assert sample_corr_mid_long >= 0.92

    # Non-zero intra-period buy-and-hold drift and exact daily funded simplex conservation
    np.testing.assert_allclose(dataset.w_true_daily[0], dataset.w_target_periods[0], rtol=0.0, atol=1e-14)
    assert float(np.max(np.abs(dataset.w_true_daily[1] - dataset.w_target_periods[0]))) > 1e-5
    assert np.allclose(dataset.w_true_daily[:, dataset.funded_mask].sum(axis=1), 1.0, atol=1e-12)
    assert np.allclose(dataset.w_true_periods[:, dataset.funded_mask].sum(axis=1), 1.0, atol=1e-12)
    assert np.allclose(dataset.w_target_periods[:, dataset.funded_mask].sum(axis=1), 1.0, atol=1e-12)

    # Realistic true turnover and tactical regime shift with full target feasibility
    eval_true = dataset.w_true_periods[dataset.eval_start_period :]
    self_metrics = evaluate_weight_recovery(eval_true, eval_true)
    assert self_metrics.mae_pp == 0.0
    assert self_metrics.rmse_pp == 0.0
    assert self_metrics.max_abs_error_pp == 0.0
    assert 2.0 <= self_metrics.true_turnover_pp <= 6.5
    assert self_metrics.estimated_turnover_pp == self_metrics.true_turnover_pp

    rs = dataset.regime_shift_period
    shift_l1_pp = float(np.sum(np.abs(dataset.w_target_periods[rs] - dataset.w_target_periods[rs - 1])) * 100.0)
    assert 20.0 <= shift_l1_pp <= 36.0
    assert max(dataset.constraints.max_violation(w) for w in dataset.w_target_periods) <= 1e-12

    # Non-circularity (zero oracle): changing seed changes true weights but never structural constraints
    other = generate_synthetic_fund(SyntheticMarketConfig(seed=9999))
    assert not np.allclose(dataset.w_target_periods, other.w_target_periods)
    np.testing.assert_array_equal(dataset.constraints.A_eq, other.constraints.A_eq)
    np.testing.assert_array_equal(dataset.constraints.b_eq, other.constraints.b_eq)
    np.testing.assert_array_equal(dataset.constraints.G_ineq, other.constraints.G_ineq)
    np.testing.assert_array_equal(dataset.constraints.h_ineq, other.constraints.h_ineq)

    # Read-only array protection
    for arr in (
        dataset.funded_mask,
        dataset.X_daily,
        dataset.y_daily,
        dataset.w_target_periods,
        dataset.w_true_periods,
        dataset.w_true_daily,
        dataset.period_starts,
        dataset.period_ends,
        dataset.true_covariance,
    ):
        assert not arr.flags.writeable


def test_synthetic_variants_without_overlay_stale_extremes_and_gaussian_shocks() -> None:
    ds_tight_eq = generate_synthetic_fund(
        SyntheticMarketConfig(n_periods=6, warmup_periods=2, regime_shift_period=3, max_equity_weight=0.15)
    )
    assert max(ds_tight_eq.constraints.max_violation(w) for w in ds_tight_eq.w_target_periods) <= 1e-12

    ds_funded_only = generate_synthetic_fund(SyntheticMarketConfig(include_unfunded_overlay=False, student_df=None))
    assert ds_funded_only.asset_names == EXPECTED_7_ASSETS[:6]
    assert ds_funded_only.X_daily.shape[1] == 6
    assert ds_funded_only.funded_mask.all()
    assert ds_funded_only.condition_number >= 1500.0
    assert np.allclose(ds_funded_only.w_true_daily.sum(axis=1), 1.0, atol=1e-12)
    assert max(ds_funded_only.constraints.max_violation(w) for w in ds_funded_only.w_target_periods) <= 1e-12

    # Exact T+1 stale pricing mechanics when noise, basis, and outliers are disabled
    base_kwargs: dict[str, Any] = {
        "n_periods": 6,
        "warmup_periods": 2,
        "days_per_period": 10,
        "regime_shift_period": 3,
        "idiosyncratic_noise_bps": 0.0,
        "basis_tracking_noise_bps": 0.0,
        "outlier_prob": 0.0,
        "outlier_scale_bps": 0.0,
        "seed": 42,
    }
    ds_s0 = generate_synthetic_fund(SyntheticMarketConfig(stale_fraction=0.0, **base_kwargs))
    ds_s1 = generate_synthetic_fund(SyntheticMarketConfig(stale_fraction=1.0, **base_kwargs))

    np.testing.assert_allclose(
        ds_s0.y_daily,
        np.sum(ds_s0.w_true_daily * ds_s0.X_daily, axis=1),
        rtol=0.0,
        atol=1e-14,
    )
    stale_cols = (2, 3, 4)
    x_full_lag = ds_s1.X_daily.copy()
    x_full_lag[0, stale_cols] = 0.0
    x_full_lag[1:, stale_cols] = ds_s1.X_daily[:-1, stale_cols]
    np.testing.assert_allclose(
        ds_s1.y_daily,
        np.sum(ds_s1.w_true_daily * x_full_lag, axis=1),
        rtol=0.0,
        atol=1e-14,
    )


@settings(max_examples=18, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=50_000),
    include_overlay=st.booleans(),
    stale_fraction=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    use_gaussian=st.booleans(),
)
def test_synthetic_hypothesis_simplex_drift_and_feasibility_invariants(
    seed: int,
    include_overlay: bool,
    stale_fraction: float,
    use_gaussian: bool,
) -> None:
    cfg = SyntheticMarketConfig(
        n_periods=8,
        warmup_periods=2,
        days_per_period=7,
        regime_shift_period=4,
        include_unfunded_overlay=include_overlay,
        stale_fraction=stale_fraction,
        student_df=None if use_gaussian else 5.0,
        seed=seed,
    )
    ds = generate_synthetic_fund(cfg)
    assert ds.condition_number >= 1500.0
    assert np.allclose(ds.w_true_daily[:, ds.funded_mask].sum(axis=1), 1.0, atol=1e-12)
    assert float(np.max(np.abs(ds.w_true_daily[1] - ds.w_target_periods[0]))) > 0.0
    assert max(ds.constraints.max_violation(w) for w in ds.w_target_periods) <= 1e-12


def test_synthetic_and_weight_recovery_validation_errors() -> None:
    with pytest.raises(ValueError, match="config"):
        generate_synthetic_fund(cast(Any, "bad_config"))
    with pytest.raises(ValueError, match="n_periods"):
        SyntheticMarketConfig(n_periods=1)
    with pytest.raises(ValueError, match="warmup_periods"):
        SyntheticMarketConfig(n_periods=6, warmup_periods=6)
    with pytest.raises(ValueError, match="regime_shift_period"):
        SyntheticMarketConfig(n_periods=6, warmup_periods=2, regime_shift_period=6)
    with pytest.raises(ValueError, match="student_df"):
        SyntheticMarketConfig(student_df=2.0)
    with pytest.raises(ValueError, match="stale_fraction"):
        SyntheticMarketConfig(stale_fraction=1.2)
    with pytest.raises(ValueError, match="max_equity_weight"):
        SyntheticMarketConfig(max_equity_weight=0.05)

    single_est = np.array([[0.50, 0.50]], dtype=np.float64)
    single_true = np.array([[0.45, 0.55]], dtype=np.float64)
    m_single = evaluate_weight_recovery(single_est, single_true)
    assert isinstance(m_single, WeightRecoveryMetrics)
    assert np.isclose(m_single.mae_pp, 5.0, atol=1e-12)
    assert m_single.estimated_turnover_pp == 0.0
    assert m_single.true_turnover_pp == 0.0

    with pytest.raises(ValueError, match="shape"):
        evaluate_weight_recovery(np.ones((3, 2)), np.ones((2, 2)))
    with pytest.raises(ValueError, match="2D"):
        evaluate_weight_recovery(np.ones(3), np.ones(3))
    with pytest.raises(ValueError, match="mae_pp"):
        WeightRecoveryMetrics(-0.1, 0.0, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="rows"):
        format_markdown_table([])


def test_benchmark_empirical_superiority_over_sharpe_and_exact_readme_sync() -> None:
    t0 = time.perf_counter()
    dataset, rows = run_collinear_curve_benchmark(seed=2026)
    elapsed_s = time.perf_counter() - t0
    assert elapsed_s < 2.0, f"Benchmark took {elapsed_s:.3f}s (must finish in < 2.0s)"
    assert isinstance(dataset, SyntheticFundDataset)
    assert len(rows) == 3
    assert all(isinstance(r, BenchmarkRow) for r in rows)

    sharpe_row, ewma_iso_row, full_row = rows
    assert sharpe_row.method == "Classical Monthly RBSA (Sharpe 1992)"
    assert ewma_iso_row.method == "Rolling EWMA + Isotropic Turnover QP"
    assert full_row.method == "Dynamic CovBlend + Huber + 2d Blocks"

    # >= 40% MAE reduction and >= 75% turnover reduction vs Sharpe (1992)
    assert full_row.mae_pp <= 0.60 * sharpe_row.mae_pp
    assert full_row.turnover_pp <= 0.25 * sharpe_row.turnover_pp
    assert full_row.mae_pp < ewma_iso_row.mae_pp
    assert full_row.rmse_pp < ewma_iso_row.rmse_pp
    assert full_row.oos_r2_adj >= 0.90
    assert full_row.oos_r2_adj > sharpe_row.oos_r2_adj
    assert full_row.oos_te_bps < sharpe_row.oos_te_bps
    assert (sharpe_row.is_r2_adj - sharpe_row.oos_r2_adj) > 0.02
    assert abs(full_row.is_r2_adj - full_row.oos_r2_adj) < 0.005
    assert (sharpe_row.is_r2_adj - sharpe_row.oos_r2_adj) > 10.0 * abs(full_row.is_r2_adj - full_row.oos_r2_adj)
    assert all(r.median_solve_ms > 0.0 for r in rows)

    # Exact character-for-character synchronization with README.md
    table_md = format_markdown_table(rows)
    table_with_timing = format_markdown_table(rows, include_timing=True)
    assert "Median Solve (ms)" in table_with_timing
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert table_md in readme_text, (
        "README.md benchmark table is out of sync with format_markdown_table(rows).\n"
        f"Expected verbatim table:\n{table_md}"
    )

    # CLI execution check
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "examples" / "collinear_curve_benchmark.py")],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        check=True,
    )
    assert table_md in proc.stdout


def _extract_readme_python_blocks(readme_text: str) -> list[str]:
    pattern = re.compile(r"^```python\s*\n(.*?)^```\s*$", re.MULTILINE | re.DOTALL)
    return [match.group(1) for match in pattern.finditer(readme_text)]


def _count_unescaped_pipes(line: str) -> int:
    return len(re.findall(r"(?<!\\)\|", line))


def _validate_single_gfm_table(block: list[str], tbl_idx: int) -> None:
    assert len(block) >= 3, (
        f"README.md table #{tbl_idx} must have >= 3 lines (header, separator, >= 1 row), got {len(block)}."
    )
    expected_pipes = _count_unescaped_pipes(block[1])
    assert expected_pipes >= 3, f"README.md table #{tbl_idx} separator row has too few pipes: {block[1]!r}"
    sep_cells = block[1].strip()[1:-1].split("|")
    assert all(re.fullmatch(r":?-{3,}:?", cell.strip()) is not None for cell in sep_cells), (
        f"README.md table #{tbl_idx} has malformed GFM alignment row: {block[1]!r}"
    )
    for row_idx, line in enumerate(block, start=1):
        assert line.rstrip().endswith("|"), f"README.md table #{tbl_idx} row {row_idx} does not end with '|': {line!r}"
        actual_pipes = _count_unescaped_pipes(line)
        assert actual_pipes == expected_pipes, (
            f"README.md table #{tbl_idx} row {row_idx} has {actual_pipes} unescaped '|' "
            f"vs {expected_pipes} in alignment row:\n"
            f"  row      : {line}\n"
            f"  separator: {block[1]}"
        )


def _validate_readme_gfm_tables(md_text: str) -> list[list[str]]:
    table_blocks: list[list[str]] = []
    current_block: list[str] = []
    in_fence = False
    for raw_line in md_text.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("```"):
            if current_block:
                table_blocks.append(current_block)
                current_block = []
            in_fence = not in_fence
            continue
        if not in_fence and raw_line.startswith("|"):
            current_block.append(raw_line)
        elif current_block:
            table_blocks.append(current_block)
            current_block = []
    if current_block:
        table_blocks.append(current_block)

    assert len(table_blocks) >= 1, "Expected at least 1 GFM Markdown table in README.md."
    for tbl_idx, block in enumerate(table_blocks, start=1):
        _validate_single_gfm_table(block, tbl_idx)
    return table_blocks


def test_readme_python_snippets_execute_and_references_katex_hygiene() -> None:
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")

    # 1. Execute every ```python ... ``` fenced block in an isolated namespace
    python_blocks = _extract_readme_python_blocks(readme_text)
    assert len(python_blocks) >= 2, f"Expected >= 2 Python blocks in README.md, got {len(python_blocks)}."

    outputs: list[str] = []
    namespaces: list[dict[str, Any]] = []
    for idx, code_block in enumerate(python_blocks, start=1):
        buf = io.StringIO()
        isolated_ns: dict[str, Any] = {"__name__": f"__readme_block_{idx}__"}
        with contextlib.redirect_stdout(buf):
            exec(compile(code_block, f"<README.md:python_block_{idx}>", "exec"), isolated_ns)
        out = buf.getvalue().strip()
        assert out, f"README.md Python block {idx} produced empty stdout."
        outputs.append(out)
        namespaces.append(isolated_ns)

    qs1_non_comment_code = "\n".join(
        line.split("#", 1)[0] for line in python_blocks[0].splitlines() if not line.lstrip().startswith("#")
    )
    assert "w_prev" not in qs1_non_comment_code
    assert "lam_turn" not in qs1_non_comment_code

    w_true_qs1 = np.asarray(namespaces[0]["w_true"], dtype=np.float64)
    x_win_qs1 = np.asarray(namespaces[0]["X_win"], dtype=np.float64)
    res_qs1 = namespaces[0]["result"]
    assert float(np.max(np.abs(res_qs1.weights - w_true_qs1))) < 0.08
    assert float(res_qs1.primal_violation) <= 1e-10
    asset_vols_bps = np.std(x_win_qs1, axis=0) * 1e4
    assert 1.5 <= float(asset_vols_bps[0]) <= 6.0
    assert 20.0 <= float(asset_vols_bps[1]) <= 50.0
    assert 45.0 <= float(asset_vols_bps[2]) <= 85.0
    assert 80.0 <= float(asset_vols_bps[3]) <= 145.0
    assert float(np.corrcoef(x_win_qs1[:, 1], x_win_qs1[:, 2])[0, 1]) >= 0.80

    assert "violation=" in outputs[0]
    assert "Weight MAE: 2.27 pp | Turnover: 2.95 pp" in outputs[1]

    # 2. Assert zero "oracle" jargon, zero "sig_eps" clutter, and key Stage 2d editorial sections
    assert "oracle" not in readme_text.lower(), "Forbidden 'oracle' jargon found in README.md."
    assert "sig_eps" not in readme_text, "Internal override 'sig_eps' should not appear in README.md."
    assert "## Quality Assurance & Numerical Guarantees" not in readme_text
    assert "**Soft-Slack Second-Order Risk Cones ($\\mathcal{K} _ m$):**" in readme_text
    assert "exceeds the hard-cone dual multiplier" in readme_text
    assert "shifting Long and Mid Gov. Bonds (-11 pp, -2 pp)" in readme_text
    assert "**`-46 bps`**, from `0.9422` to `0.9376`, across `50` seeds" in readme_text
    assert "**Online Auto-Calibration vs. User-Configurable Structural Arguments:**" in readme_text
    assert "daily decimal returns, 0.01 = 1%" in readme_text

    # 3. Validate uniform unescaped '|' column counts across all GFM Markdown tables in README.md
    malformed_table = "| Method | Max |Delta w| |\n| :--- | ---: |\n| Baseline | 0.00 |\n"
    with pytest.raises(AssertionError, match="unescaped '\\|'"):
        _validate_readme_gfm_tables(malformed_table)
    readme_tables = _validate_readme_gfm_tables(readme_text)
    assert len(readme_tables) == 1

    # 4. Assert all 17 verified references appear numbered 1..17 in ## References
    #    AND their first-citation positions in the README body are strictly increasing
    assert len(VERIFIED_BENCHMARK_REFERENCES) == 17
    refs_pos = readme_text.find("## References")
    cite_pos = readme_text.find("## Citation")
    assert 0 <= refs_pos < cite_pos, "README.md must include '## References' before '## Citation'."
    body_before_refs = readme_text[:refs_pos]
    refs_section = readme_text[refs_pos:cite_pos]

    expected_numbered_refs = [f"{idx}. {ref}" for idx, ref in enumerate(VERIFIED_BENCHMARK_REFERENCES, start=1)]
    actual_ref_lines = [
        line.strip()
        for line in refs_section.splitlines()
        if line.strip() and not line.startswith("## ") and line.strip() != "---"
    ]
    assert actual_ref_lines == expected_numbered_refs, (
        "## References in README.md must list 1..17 matching VERIFIED_BENCHMARK_REFERENCES verbatim."
    )

    first_citation_positions: list[int] = []
    for idx, ref_entry in enumerate(VERIFIED_BENCHMARK_REFERENCES, start=1):
        first_surname = ref_entry.split(",", 1)[0].strip()
        year_match = re.search(r"\((\d{4})\)", ref_entry)
        assert year_match is not None, f"Could not parse year from reference #{idx}: {ref_entry}"
        cite_re = re.compile(rf"\b{re.escape(first_surname)}[^();\n]*?\b{year_match.group(1)}\b")
        body_match = cite_re.search(body_before_refs)
        assert body_match is not None, (
            f"Reference #{idx} ({first_surname}, {year_match.group(1)}) not cited in README.md body."
        )
        first_citation_positions.append(body_match.start())

    for idx in range(len(first_citation_positions) - 1):
        assert first_citation_positions[idx] < first_citation_positions[idx + 1], (
            f"README.md first-appearance citation order violated between #{idx + 1} "
            f"(pos={first_citation_positions[idx]}) and #{idx + 2} (pos={first_citation_positions[idx + 1]})."
        )

    # 5. Assert KaTeX & GitHub GFM-Math hygiene (display '$$' at col 0, zero GFM '_' or backslash-stripping traps)
    gfm_stripped_math_re = re.compile(r"\\[!,:;|{}%]|%|\\text\{--\}")

    def _assert_gfm_math_expr_clean(expr: str, loc: str, *, is_inline: bool) -> None:
        assert "*" not in expr, f"{loc} use '\\ast' instead of '*' in math: {expr!r}"
        bad_esc = gfm_stripped_math_re.search(expr)
        assert bad_esc is None, f"{loc} GFM-incompatible math escape/token {bad_esc.group(0)!r} in {expr!r}"
        if is_inline:
            for m_u in re.finditer(r"_", expr):
                pos = m_u.start()
                left_ch = expr[pos - 1] if pos > 0 else ""
                right_ch = expr[pos + 1] if pos + 1 < len(expr) else ""
                is_intraword = left_ch.isalnum() and right_ch.isalnum()
                is_space_padded = left_ch == " " and right_ch == " "
                assert is_intraword or is_space_padded, (
                    f"{loc} non-intraword '_' must be space-padded (' _ ') for GitHub GFM safety in ${expr}$"
                )

    with pytest.raises(AssertionError, match="space-padded"):
        _assert_gfm_math_expr_clean(r"\bar{h}_m + \sum_{b=1}^B x_b", "probe", is_inline=True)
    with pytest.raises(AssertionError, match="GFM-incompatible"):
        _assert_gfm_math_expr_clean(r"\|w - w_0\|_2^2", "probe", is_inline=False)

    in_fence = False
    display_delim_lines: list[int] = []
    in_display_math = False
    total_inline_spans = 0
    for lineno, line in enumerate(readme_text.splitlines(), start=1):
        stripped = line.lstrip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if "$$" in line:
            assert line == "$$", f"README.md:L{lineno} display math '$$' must sit alone at column 0: {line!r}"
            display_delim_lines.append(lineno)
            in_display_math = not in_display_math
            continue
        if in_display_math:
            _assert_gfm_math_expr_clean(line, f"README.md:L{lineno}", is_inline=False)
        else:
            no_code_line = re.sub(r"`[^`]*`", "", line)
            assert r"\begin{aligned}" not in no_code_line, (
                f"README.md:L{lineno} '\\begin{{aligned}}' prohibited inside single-line math."
            )
            assert re.search(r"\(\$[^$]*[()][^$]*\$\)", no_code_line) is None, (
                f"README.md:L{lineno} GitHub GFM fails on '($...$)' containing nested parentheses: {line!r}"
            )
            inline_matches = list(re.finditer(r"\$([^$]+)\$", no_code_line))
            total_inline_spans += len(inline_matches)
            assert no_code_line.count("$") == 2 * len(inline_matches), (
                f"README.md:L{lineno} unbalanced inline '$' delimiters: {line!r}"
            )
            for match in inline_matches:
                s_idx, e_idx = match.start(), match.end()
                prev_ch = no_code_line[s_idx - 1] if s_idx > 0 else " "
                next_ch = no_code_line[e_idx] if e_idx < len(no_code_line) else " "
                assert prev_ch in (" ", "("), (
                    f"README.md:L{lineno} opening '$' preceded by {prev_ch!r} breaks GitHub GFM math: {line!r}"
                )
                assert not next_ch.isalnum(), (
                    f"README.md:L{lineno} closing '$' followed by {next_ch!r} breaks GitHub GFM math: {line!r}"
                )
                _assert_gfm_math_expr_clean(match.group(1), f"README.md:L{lineno}", is_inline=True)

    assert len(display_delim_lines) >= 4
    assert len(display_delim_lines) % 2 == 0, f"Unbalanced '$$' count in README.md at lines {display_delim_lines}."
    assert total_inline_spans >= 20, f"Expected >= 20 inline '$...$' math spans in README.md, got {total_inline_spans}."

    # 6. Assert numbered figure captions and institutional asset labels (zero internal identifiers)
    fig1_pos = readme_text.find("*Figure 1.")
    fig2_pos = readme_text.find("*Figure 2.")
    fig3_pos = readme_text.find("*Figure 3.")
    assert 0 <= fig1_pos < fig2_pos < fig3_pos, "README.md must include sequential *Figure 1..3.* captions."
    for internal_token in (
        "short_rate",
        "govt_mid",
        "govt_long",
        "linker_long",
        "corp_credit",
        "global_equity",
        "fx_forward_overlay",
        "w_short_rate",
        "Linker Long",
    ):
        assert internal_token not in readme_text, f"Internal asset token {internal_token!r} leaked into README.md."
