"""Fast deterministic unit and causality tests for the Phase 2 benchmark suite."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

import benchmarks
from benchmarks.figures_catalog import FIGURE_FILENAMES, build_fig1_portfolio_share_vs_naive
from benchmarks.markdown_report import (
    VERIFIED_BENCHMARK_REFERENCES,
    FullBenchmarkBundle,
    check_benchmarks_markdown_sync,
    format_benchmarks_markdown,
)
from benchmarks.plotting_style_and_qa import (
    COLOR_CRIMSON,
    COLOR_INDIGO,
    COLOR_TEAL_DARK,
    apply_institutional_rcparams,
    assert_zero_visual_overlaps,
    export_deterministic_svg,
    style_figure_and_axes,
)
from benchmarks.run_suite import execute_benchmark_suite, main
from benchmarks.studies_ablation_and_collinearity import (
    DURATION_PROXY_YEARS,
    DURATION_TRUE_YEARS,
    AblationRow,
    AblationStudyResult,
    CollinearityStudyResult,
    KappaSweepRow,
    ZeroOverlayClampResult,
    ZeroOverlayClampRow,
    calibrate_causal_warm_start_sig_eps,
    generate_collinearity_scaled_fund,
    invert_with_lagged_duration_prior,
    run_ablation_study,
    run_collinearity_and_overlay_study,
)
from benchmarks.studies_microstructure_and_breaks import (
    BreakDetectorRow,
    BreakPowerStudyResult,
    KishStackingComparison,
    MicrostructureStudyResult,
    StalePricingRow,
    _build_stacked_multihorizon_adapter,
    _KishWindowCounts,
    run_break_detector_study,
    run_microstructure_and_kish_study,
)
from benchmarks.studies_socp_and_solvers import (
    LatencyGridCell,
    SocpCrisisStudyResult,
    SolverBenchmarkResult,
    SolverParityRow,
    run_socp_crisis_study,
    run_solver_parity_and_scaling_study,
)
from portfolio_inversion import (
    SyntheticFundDataset,
    SyntheticMarketConfig,
    generate_synthetic_fund,
    invert_rolling,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

EXPECTED_ABLATION_METHODS: tuple[str, ...] = (
    "Classical Monthly RBSA (Sharpe 1992)",
    "[Neg. Control] Cold-Start Turnover QP",
    "[Neg. Control] Pure Return-Space Penalty (CovPure, eta=0)",
    "Causal Warm-Start + EWMA L2 (No Turnover)",
    "Rolling EWMA + Isotropic Turnover QP",
    "Rolling EWMA + CovBlend Turnover QP",
    "Dynamic CovBlend + Auto-MAD Huber (1d)",
    "Dynamic CovBlend + Huber + 2d Blocks",
    "Dynamic CovBlend + Huber + 2d Blocks + Noisy Lagged Duration Prior",
)


EXPECTED_VERIFIED_REFERENCE_PREFIXES: tuple[str, ...] = (
    "Sharpe, W. F. (1992).",
    "Lobosco, A., & DiBartolomeo, D. (1997).",
    "ter Horst, J. R., Nijman, T. E., & de Roon, F. A. (2004).",
    "Scholes, M., & Williams, J. (1977).",
    "Dimson, E. (1979).",
    "Getmansky, M., Lo, A. W., & Makarov, I. (2004).",
    "Huber, P. J. (1964).",
    "Fung, W., & Hsieh, D. A. (1997).",
    "Swinkels, L., & Van der Sluis, P. J. (2006).",
    "Mamaysky, H., Spiegel, M., & Zhang, H. (2008).",
    "Lobo, M. S., Vandenberghe, L., Boyd, S., & Lebret, H. (1998).",
    "Goulart, P. J., & Chen, Y. (2026).",
    "Stellato, B., Banjac, G., Goulart, P., Bemporad, A., & Boyd, S. (2020).",
    "Ledoit, O., & Wolf, M. (2004).",
    "Kish, L. (1965).",
    "MacKinnon, J. G., & White, H. (1985).",
    "Newey, W. K., & West, K. D. (1987).",
)


def _count_unescaped_pipes(line: str) -> int:
    return len(re.findall(r"(?<!\\)\|", line))


def _validate_gfm_markdown_tables(md_text: str) -> list[list[str]]:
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

    assert len(table_blocks) >= 8, f"Expected >= 8 GFM tables in BENCHMARKS.md, found {len(table_blocks)}."
    for tbl_idx, block in enumerate(table_blocks, start=1):
        assert len(block) >= 3, (
            f"Table #{tbl_idx} must have >= 3 lines (header, separator, >= 1 row), got {len(block)}."
        )
        expected_pipes = _count_unescaped_pipes(block[1])
        assert expected_pipes >= 3, f"Table #{tbl_idx} separator row has too few pipes: {block[1]!r}"
        sep_cells = block[1].strip()[1:-1].split("|")
        assert all(re.fullmatch(r":?-{3,}:?", c.strip()) is not None for c in sep_cells), (
            f"Table #{tbl_idx} has malformed GFM alignment row: {block[1]!r}"
        )
        for row_idx, line in enumerate(block, start=1):
            assert line.rstrip().endswith("|"), f"Table #{tbl_idx} row {row_idx} does not end with '|': {line!r}"
            actual_pipes = _count_unescaped_pipes(line)
            assert actual_pipes == expected_pipes, (
                f"Table #{tbl_idx} row {row_idx} has {actual_pipes} unescaped '|' vs {expected_pipes} in alignment row:\n"
                f"  row      : {line}\n"
                f"  separator: {block[1]}"
            )
    return table_blocks


def test_committed_benchmarks_md_gfm_tables_and_zero_oracle() -> None:
    broken_table_doc = "\n".join(
        [
            "| Method | Max |Delta w| |",
            "| :--- | ---: |",
            "| Baseline | 0.00 |",
            "",
        ]
        * 8
    )
    with pytest.raises(AssertionError, match="unescaped '\\|'"):
        _validate_gfm_markdown_tables(broken_table_doc)

    committed_path = REPO_ROOT / "docs" / "BENCHMARKS.md"
    assert committed_path.is_file()
    committed_md = committed_path.read_text(encoding="utf-8")
    assert "oracle" not in committed_md.lower()
    assert (
        "| Method | Weight MAE (pp) | Weight RMSE (pp) | Mean L1 Turnover (pp) | IS Adj. R2 | OOS Adj. R2 | OOS TE (bps) |"
        in committed_md
    )
    assert (
        "| Mean L1 Turnover (pp) | IS Adj. R2 | OOS Adj. R2 | OOS TE (bps) | Paired Win vs RBSA (%) |" in committed_md
    )
    blocks = _validate_gfm_markdown_tables(committed_md)
    assert len(blocks) == 10
    for lineno, line in enumerate(committed_md.splitlines(), start=1):
        if line.lstrip().startswith("```"):
            continue
        no_code = re.sub(r"`[^`]*`", "", line)
        assert re.search(r"\(\$[^$]*[()][^$]*\$\)", no_code) is None, (
            f"BENCHMARKS.md:L{lineno} '($...$)' with nested parentheses breaks GitHub GFM: {line!r}"
        )
        for m in re.finditer(r"\$([^$]+)\$", no_code):
            expr = m.group(1)
            assert re.search(r"\\[!,:;|{}%]|%|\\text\{--\}", expr) is None, (
                f"BENCHMARKS.md:L{lineno} GFM-stripped escape in ${expr}$"
            )
            for mu in re.finditer(r"_", expr):
                p = mu.start()
                lc = expr[p - 1] if p > 0 else ""
                rc = expr[p + 1] if p + 1 < len(expr) else ""
                assert (lc.isalnum() and rc.isalnum()) or (lc == " " and rc == " "), (
                    f"BENCHMARKS.md:L{lineno} unpadded non-intraword '_' in ${expr}$"
                )


def test_core_and_example_do_not_load_matplotlib() -> None:
    probe = (
        "import sys\n"
        "import portfolio_inversion\n"
        "import examples.collinear_curve_benchmark\n"
        "loaded = [m for m in sys.modules if m == 'matplotlib' or m.startswith('matplotlib.')]\n"
        "assert not loaded, f'Unexpected matplotlib modules loaded: {loaded}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        check=True,
    )
    assert proc.returncode == 0


def test_calibrate_causal_warm_start_sig_eps_gaussian_consistency() -> None:
    ds = generate_synthetic_fund(SyntheticMarketConfig(seed=2026))
    rng = np.random.default_rng(2026)
    n_days = 4000
    sigma_daily = 0.0015
    x_sim = rng.normal(0.0, 0.006, size=(n_days, ds.constraints.n_assets))
    w_true = ds.w_true_periods[0]
    y_sim = x_sim @ w_true + rng.normal(0.0, sigma_daily, size=n_days)

    for blk in (1, 2, 4):
        est_sig = calibrate_causal_warm_start_sig_eps(
            x_sim,
            y_sim,
            ds.constraints,
            first_end=n_days,
            block_days=blk,
        )
        assert abs(est_sig - sigma_daily) / sigma_daily <= 0.10, (
            f"calibrate_causal_warm_start_sig_eps(block_days={blk})={est_sig:.6e}, expected ~{sigma_daily:.6e}"
        )


def test_study1_ablation_ordering_and_causal_lagged_duration_prior() -> None:
    assert DURATION_TRUE_YEARS == (0.25, 4.5, 11.5, 8.5, 5.5, 0.0, 0.0)
    assert DURATION_PROXY_YEARS == (0.30, 4.3, 11.2, 8.7, 5.3, 0.0, 0.0)

    res = run_ablation_study(n_seeds=4, base_seed=2026)
    assert isinstance(res, AblationStudyResult)
    assert res.n_seeds == 4
    assert res.base_seed == 2026
    assert res.seeds == (2026, 2027, 2028, 2029)
    assert len(res.rows) == 9
    assert tuple(r.method for r in res.rows) == EXPECTED_ABLATION_METHODS

    by_name: dict[str, AblationRow] = {r.method: r for r in res.rows}
    for row in res.rows:
        assert isinstance(row, AblationRow)
        assert row.p10_mae_pp <= row.p50_mae_pp <= row.p90_mae_pp
        assert row.std_mae_pp >= 0.0
        assert row.mean_rmse_pp >= row.mean_mae_pp
        assert 0.85 <= row.mean_is_r2_adj <= 1.0
        assert 0.85 <= row.mean_oos_r2_adj <= 1.0
        assert row.mean_oos_te_bps > 0.0

    rbsa = by_name["Classical Monthly RBSA (Sharpe 1992)"]
    neg_cold = by_name["[Neg. Control] Cold-Start Turnover QP"]
    neg_covpure = by_name["[Neg. Control] Pure Return-Space Penalty (CovPure, eta=0)"]
    covblend_qp = by_name["Rolling EWMA + CovBlend Turnover QP"]
    huber_2d = by_name["Dynamic CovBlend + Huber + 2d Blocks"]
    huber_2d_prior = by_name["Dynamic CovBlend + Huber + 2d Blocks + Noisy Lagged Duration Prior"]

    assert neg_cold.is_negative_control is True
    assert neg_covpure.is_negative_control is True
    assert rbsa.is_negative_control is False
    assert covblend_qp.is_negative_control is False
    assert huber_2d_prior.is_negative_control is False

    assert rbsa.paired_win_rate_vs_rbsa_pct == 0.0
    assert neg_cold.mean_mae_pp > covblend_qp.mean_mae_pp
    assert neg_covpure.mean_mae_pp > covblend_qp.mean_mae_pp
    assert huber_2d.mean_mae_pp < covblend_qp.mean_mae_pp
    assert huber_2d_prior.mean_mae_pp < huber_2d.mean_mae_pp
    assert huber_2d_prior.mean_curve_mae_pp < huber_2d.mean_curve_mae_pp
    assert huber_2d_prior.paired_win_rate_vs_rbsa_pct == 100.0
    assert (rbsa.mean_is_r2_adj - rbsa.mean_oos_r2_adj) > (huber_2d.mean_is_r2_adj - huber_2d.mean_oos_r2_adj)

    # Strict causal prefix invariance (0.0 look-ahead): corrupting future true weights and returns
    # at period >= cutoff_period must leave all past estimated weights identical to 0.0 (< 1e-12).
    cfg = SyntheticMarketConfig(n_periods=10, warmup_periods=3, regime_shift_period=6, seed=2026)
    ds_base = generate_synthetic_fund(cfg)
    roll_base = invert_with_lagged_duration_prior(ds_base)

    cutoff_period = 7
    cutoff_day = int(ds_base.period_starts[cutoff_period])
    x_mut = ds_base.X_daily.copy()
    y_mut = ds_base.y_daily.copy()
    w_true_mut = ds_base.w_true_periods.copy()
    x_mut[cutoff_day:] = x_mut[cutoff_day:] * -2.5 + 0.03
    y_mut[cutoff_day:] = y_mut[cutoff_day:] - 0.04
    w_true_mut[cutoff_period:, :6] = np.array([0.05, 0.05, 0.55, 0.20, 0.10, 0.05], dtype=np.float64)
    w_true_mut[cutoff_period:, 6] = -0.11

    ds_perturbed = SyntheticFundDataset(
        config=ds_base.config,
        asset_names=ds_base.asset_names,
        funded_mask=ds_base.funded_mask,
        X_daily=x_mut,
        y_daily=y_mut,
        w_target_periods=ds_base.w_target_periods,
        w_true_periods=w_true_mut,
        w_true_daily=ds_base.w_true_daily,
        period_starts=ds_base.period_starts,
        period_ends=ds_base.period_ends,
        eval_start_period=ds_base.eval_start_period,
        regime_shift_period=ds_base.regime_shift_period,
        true_covariance=ds_base.true_covariance,
        condition_number=ds_base.condition_number,
        constraints=ds_base.constraints,
    )
    roll_perturbed = invert_with_lagged_duration_prior(ds_perturbed)

    eval_prefix_count = cutoff_period - ds_base.eval_start_period
    assert eval_prefix_count == 4
    prefix_max_diff = float(
        np.max(np.abs(roll_base.weights[:eval_prefix_count] - roll_perturbed.weights[:eval_prefix_count]))
    )
    assert prefix_max_diff == 0.0
    assert (
        float(np.max(np.abs(roll_base.weights[eval_prefix_count:] - roll_perturbed.weights[eval_prefix_count:]))) > 1e-3
    )


def test_zero_oracle_lagged_duration_prior_when_eval_starts_at_period_zero() -> None:
    cfg_zero_warmup = SyntheticMarketConfig(n_periods=6, warmup_periods=0, regime_shift_period=4, seed=2026)
    ds_zero = generate_synthetic_fund(cfg_zero_warmup)
    assert ds_zero.eval_start_period == 0

    w_true_mut = ds_zero.w_true_periods.copy()
    w_true_mut[0, :6] = np.array([0.75, 0.05, 0.05, 0.05, 0.05, 0.05], dtype=np.float64)
    w_true_mut[1, :6] = np.array([0.05, 0.05, 0.70, 0.10, 0.05, 0.05], dtype=np.float64)
    ds_zero_mut = SyntheticFundDataset(
        config=ds_zero.config,
        asset_names=ds_zero.asset_names,
        funded_mask=ds_zero.funded_mask,
        X_daily=ds_zero.X_daily,
        y_daily=ds_zero.y_daily,
        w_target_periods=ds_zero.w_target_periods,
        w_true_periods=w_true_mut,
        w_true_daily=ds_zero.w_true_daily,
        period_starts=ds_zero.period_starts,
        period_ends=ds_zero.period_ends,
        eval_start_period=ds_zero.eval_start_period,
        regime_shift_period=ds_zero.regime_shift_period,
        true_covariance=ds_zero.true_covariance,
        condition_number=ds_zero.condition_number,
        constraints=ds_zero.constraints,
    )

    roll_a = invert_with_lagged_duration_prior(ds_zero)
    roll_b = invert_with_lagged_duration_prior(ds_zero_mut)
    assert roll_a.prior_tensions_per_period[0] == {}
    assert roll_a.prior_tensions_per_period[1] == {}
    assert float(np.max(np.abs(roll_a.weights[:2] - roll_b.weights[:2]))) == 0.0
    assert float(np.max(np.abs(roll_a.weights[2:] - roll_b.weights[2:]))) > 1e-4

    sink_a: list[_KishWindowCounts] = []
    sink_b: list[_KishWindowCounts] = []
    stacked_a = invert_rolling(
        ds_zero.X_daily,
        ds_zero.y_daily,
        ds_zero.constraints,
        period_starts=ds_zero.period_starts,
        period_ends=ds_zero.period_ends,
        eval_start_period=0,
        window_days=126,
        halflife_days=35.0,
        warm_start_days=0,
        loss="huber",
        lam_turn=0.5,
        penalty_metric="cov_blend",
        step_adapter=_build_stacked_multihorizon_adapter(
            ds_zero,
            preserve_unblocked_kish=True,
            kish_stats_sink=sink_a,
        ),
    )
    stacked_b = invert_rolling(
        ds_zero_mut.X_daily,
        ds_zero_mut.y_daily,
        ds_zero_mut.constraints,
        period_starts=ds_zero_mut.period_starts,
        period_ends=ds_zero_mut.period_ends,
        eval_start_period=0,
        window_days=126,
        halflife_days=35.0,
        warm_start_days=0,
        loss="huber",
        lam_turn=0.5,
        penalty_metric="cov_blend",
        step_adapter=_build_stacked_multihorizon_adapter(
            ds_zero_mut,
            preserve_unblocked_kish=True,
            kish_stats_sink=sink_b,
        ),
    )
    assert stacked_a.prior_tensions_per_period[0] == {}
    assert stacked_a.prior_tensions_per_period[1] == {}
    assert float(np.max(np.abs(stacked_a.weights[:2] - stacked_b.weights[:2]))) == 0.0
    assert float(np.max(np.abs(stacked_a.weights[2:] - stacked_b.weights[2:]))) > 1e-4


def test_study2_kappa_sweep_and_zero_overlay_clamp() -> None:
    # Verify exact parity with generate_synthetic_fund when specific_vol_scale == 1.0
    ds_std = generate_synthetic_fund(SyntheticMarketConfig(seed=2026))
    ds_scaled_one = generate_collinearity_scaled_fund(seed=2026, specific_vol_scale=1.0)
    np.testing.assert_array_equal(ds_std.X_daily, ds_scaled_one.X_daily)
    np.testing.assert_array_equal(ds_std.y_daily, ds_scaled_one.y_daily)
    np.testing.assert_array_equal(ds_std.w_true_periods, ds_scaled_one.w_true_periods)

    res = run_collinearity_and_overlay_study(n_seeds=3, base_seed=2026)
    assert isinstance(res, CollinearityStudyResult)
    assert res.n_seeds == 3
    assert res.base_seed == 2026
    assert len(res.kappa_rows) == 5

    kappas = [row.condition_number for row in res.kappa_rows]
    assert all(isinstance(row, KappaSweepRow) for row in res.kappa_rows)
    assert kappas == sorted(kappas)
    assert all(kappas[i] < kappas[i + 1] for i in range(len(kappas) - 1))
    assert kappas[0] < 500.0
    assert kappas[-1] > 25_000.0
    for row in res.kappa_rows:
        assert row.covblend_huber_2d_mae_pp < row.rbsa_mae_pp
        assert row.duration_prior_mae_pp < row.rbsa_mae_pp

    # Verify representative 7x7 visualization matrices for fig2
    assert len(res.asset_names) == 7
    assert res.representative_condition_number > 1500.0
    for corr_mat in (res.factor_return_corr, res.rbsa_weight_error_corr, res.prior_model_weight_error_corr):
        assert corr_mat.shape == (7, 7)
        assert not corr_mat.flags.writeable
        np.testing.assert_allclose(corr_mat, corr_mat.T, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(np.diag(corr_mat), np.ones(7), rtol=0.0, atol=1e-12)
        assert float(np.max(np.abs(corr_mat))) <= 1.0 + 1e-12

    for srms_mat, per_asset_mae in (
        (res.rbsa_error_signed_rms_pp, res.rbsa_per_asset_mae_pp),
        (res.prior_model_error_signed_rms_pp, res.prior_model_per_asset_mae_pp),
    ):
        assert srms_mat.shape == (7, 7)
        assert not srms_mat.flags.writeable
        np.testing.assert_allclose(srms_mat, srms_mat.T, rtol=0.0, atol=1e-12)
        assert np.all(np.diag(srms_mat) >= per_asset_mae - 1e-12)
    assert float(np.min(res.rbsa_error_signed_rms_pp[1:5, 1:5])) < -8.0
    assert float(np.mean(np.diag(res.prior_model_error_signed_rms_pp)[1:5])) < 0.5 * float(
        np.mean(np.diag(res.rbsa_error_signed_rms_pp)[1:5])
    )

    assert res.rbsa_per_asset_mae_pp.shape == (7,)
    assert res.prior_model_per_asset_mae_pp.shape == (7,)
    assert float(np.mean(res.prior_model_per_asset_mae_pp)) < float(np.mean(res.rbsa_per_asset_mae_pp))

    # Verify zero-overlay clamp sub-experiment
    assert isinstance(res.zero_overlay_clamp, ZeroOverlayClampResult)
    assert len(res.zero_overlay_rows) >= 2
    assert res.zero_overlay_clamp.rows == res.zero_overlay_rows
    assert res.zero_overlay_clamp.clamped_fx_mae_pp == 0.0
    assert res.zero_overlay_clamp.unclamped_fx_mae_pp > 0.25
    for z_row in res.zero_overlay_rows:
        assert isinstance(z_row, ZeroOverlayClampRow)
        assert z_row.clamped_fx_mae_pp == 0.0
        assert z_row.unclamped_fx_mae_pp > 0.25


def test_study3_stale_pricing_mag2_failure_and_kish_dilution() -> None:
    res = run_microstructure_and_kish_study(n_seeds=3, base_seed=2026)
    assert isinstance(res, MicrostructureStudyResult)
    assert res.n_seeds == 3
    assert res.base_seed == 2026
    assert len(res.stale_rows) == 4
    assert tuple(r.stale_fraction for r in res.stale_rows) == (0.00, 0.15, 0.30, 0.45)

    for row in res.stale_rows:
        assert isinstance(row, StalePricingRow)
        assert row.huber_2d_curve_mae_pp < row.l2_1d_curve_mae_pp
        assert row.huber_2d_curve_mae_pp < row.mag2_neg_ctrl_curve_mae_pp
        assert row.mag2_neg_ctrl_curve_mae_pp > row.l2_1d_curve_mae_pp
        assert row.mag2_neg_ctrl_turnover_pp > row.l2_1d_turnover_pp

    biases_1d = [r.l2_1d_short_rate_bias_pp for r in res.stale_rows]
    assert all(biases_1d[idx] < biases_1d[idx + 1] for idx in range(len(biases_1d) - 1))

    row_45 = res.stale_rows[-1]
    assert row_45.stale_fraction == 0.45
    assert row_45.l2_1d_short_rate_bias_pp > 10.0
    assert abs(row_45.huber_2d_short_rate_bias_pp) < abs(row_45.l2_1d_short_rate_bias_pp)

    kish = res.kish_comparison
    assert isinstance(kish, KishStackingComparison)
    assert kish.window_days == 126
    assert kish.stacked_row_count == 251
    assert 84.0 <= kish.unblocked_1d_kish <= 87.0
    assert 169.0 <= kish.naive_stacked_kish <= 173.0
    ratio = kish.naive_stacked_kish / kish.preserved_unblocked_kish
    assert 1.95 <= ratio <= 2.02
    assert 0.49 <= kish.naive_stacked_prior_precision_ratio <= 0.52
    assert kish.preserved_kish_duration_error_years < kish.naive_stacked_duration_error_years
    assert kish.preserved_kish_curve_mae_pp < kish.naive_stacked_curve_mae_pp


def test_study4_lm_hac_controls_false_alarms_vs_classical_chi2() -> None:
    res = run_break_detector_study(n_replications=60, base_seed=2026)
    assert isinstance(res, BreakPowerStudyResult)
    assert res.n_replications == 60
    assert res.base_seed == 2026
    assert res.window_days == 42
    assert res.mean_null_acf1 < 0.0
    assert res.mean_null_excess_kurtosis > 3.0
    assert len(res.rows) == 2
    assert tuple(r.alpha for r in res.rows) == (0.01, 0.001)

    row_01, row_001 = res.rows
    assert isinstance(row_01, BreakDetectorRow)
    assert isinstance(row_001, BreakDetectorRow)

    assert row_01.classical_chi2_null_false_alarm_rate > 0.20
    assert row_01.lm_hac_null_false_alarm_rate < 0.5 * row_01.classical_chi2_null_false_alarm_rate
    assert row_01.lm_hac_null_false_alarm_rate <= 0.06
    assert row_01.lm_hac_alt_power > 0.80
    assert row_01.lm_hac_shift_mae_pp < 8.0

    assert row_001.lm_hac_null_false_alarm_rate <= row_01.lm_hac_null_false_alarm_rate
    assert row_001.lm_hac_null_false_alarm_rate < 0.5 * row_001.classical_chi2_null_false_alarm_rate


def test_study5_socp_crisis_hard_infeasible_and_calm_exact_penalty() -> None:
    res = run_socp_crisis_study(seed=2026)
    assert isinstance(res, SocpCrisisStudyResult)
    assert res.n_eval_periods == 36
    assert res.crisis_start_eval_period == 15
    assert res.crisis_end_eval_period == 22
    assert res.sigma_cap_bps > 0.0

    for series in (
        res.true_daily_vol_bps,
        res.nosocp_daily_vol_bps,
        res.hard_socp_daily_vol_bps,
        res.soft_socp_daily_vol_bps,
        res.soft_slack_pct_series,
    ):
        assert series.shape == (36,)
        assert np.all(np.isfinite(series))

    assert res.hard_infeasible_count >= 4
    assert res.hard_infeasible_periods == res.hard_infeasible_count
    assert len(res.hard_infeasible_eval_periods) == res.hard_infeasible_count
    in_crisis_failures = [
        p for p in res.hard_infeasible_eval_periods if res.crisis_start_eval_period <= p <= res.crisis_end_eval_period
    ]
    assert len(in_crisis_failures) >= 4
    assert res.soft_infeasible_count == 0
    assert res.soft_infeasible_periods == 0

    assert res.calm_max_slack_pct == 0.0
    assert res.calm_max_weight_diff_vs_nosocp < 1e-9
    assert res.calm_max_weight_diff_vs_unconstrained < 1e-9
    assert res.calm_single_step_max_weight_diff < 1e-9
    assert res.max_complementarity_residual < 1e-6
    assert float(np.max(res.soft_slack_pct_series)) > 0.05
    assert float(np.max(res.soft_socp_daily_vol_bps)) < float(np.max(res.nosocp_daily_vol_bps))


def test_study6_four_solver_parity_and_positive_scaling_grid() -> None:
    res = run_solver_parity_and_scaling_study(n_trials=2, base_seed=2026)
    assert isinstance(res, SolverBenchmarkResult)
    assert res.n_trials == 2
    assert len(res.qp_parity_rows) == 4
    assert len(res.socp_parity_rows) == 3
    assert len(res.scaling_grid) == 16

    qp_by_name = {r.solver_name: r for r in res.qp_parity_rows}
    assert tuple(qp_by_name.keys()) == ("Clarabel", "OSQP", "CVXOPT", "SciPy")
    for row in res.qp_parity_rows:
        assert isinstance(row, SolverParityRow)
        assert row.problem_class == "QP"
        assert np.isfinite(row.median_solve_ms)
        assert row.median_solve_ms > 0.0
        assert np.isfinite(row.p95_solve_ms)
        assert row.p95_solve_ms >= row.median_solve_ms
        assert row.max_primal_violation < 1e-7
    assert qp_by_name["Clarabel"].max_abs_weight_diff_vs_cvxopt < 1e-8
    assert qp_by_name["OSQP"].max_abs_weight_diff_vs_cvxopt < 1e-8
    assert qp_by_name["CVXOPT"].max_abs_weight_diff_vs_cvxopt == 0.0
    assert qp_by_name["CVXOPT"].agreement_digits_vs_cvxopt == 16.0
    assert qp_by_name["SciPy"].max_abs_weight_diff_vs_cvxopt < 1e-5

    socp_by_name = {r.solver_name: r for r in res.socp_parity_rows}
    assert tuple(socp_by_name.keys()) == ("Clarabel", "CVXOPT", "SciPy")
    for row in res.socp_parity_rows:
        assert isinstance(row, SolverParityRow)
        assert row.problem_class == "SOCP"
        assert np.isfinite(row.median_solve_ms)
        assert row.median_solve_ms > 0.0
        assert np.isfinite(row.p95_solve_ms)
        assert row.p95_solve_ms >= row.median_solve_ms
        assert row.max_primal_violation < 1e-6
    assert socp_by_name["Clarabel"].max_abs_weight_diff_vs_cvxopt < 1e-6
    assert socp_by_name["SciPy"].max_abs_weight_diff_vs_cvxopt < 1e-6
    assert socp_by_name["CVXOPT"].max_abs_weight_diff_vs_cvxopt == 0.0
    assert socp_by_name["CVXOPT"].agreement_digits_vs_cvxopt == 16.0

    seen_pairs: list[tuple[int, int]] = []
    for cell in res.scaling_grid:
        assert isinstance(cell, LatencyGridCell)
        seen_pairs.append((cell.n_assets, cell.window_days))
        assert np.isfinite(cell.qp_median_solve_ms)
        assert cell.qp_median_solve_ms > 0.0
        assert np.isfinite(cell.qp_p95_solve_ms)
        assert cell.qp_p95_solve_ms >= cell.qp_median_solve_ms
        assert np.isfinite(cell.huber_median_solve_ms)
        assert cell.huber_median_solve_ms > 0.0
        assert np.isfinite(cell.huber_p95_solve_ms)
        assert cell.huber_p95_solve_ms >= cell.huber_median_solve_ms
    expected_pairs = [(k, w) for k in (5, 10, 20, 40) for w in (63, 126, 252, 504)]
    assert seen_pairs == expected_pairs

    for exported in (
        "run_microstructure_and_kish_study",
        "run_break_detector_study",
        "run_socp_crisis_study",
        "run_solver_parity_and_scaling_study",
    ):
        assert exported in benchmarks.__all__


def test_zero_overlap_auditor_rejects_colliding_labels_and_out_of_canvas_text() -> None:
    pytest.importorskip("matplotlib")
    apply_institutional_rcparams()

    fig_collide, ax_collide = plt.subplots(figsize=(6.0, 4.0))
    style_figure_and_axes(fig_collide, (ax_collide,))
    ax_collide.plot([0.0, 1.0], [0.0, 1.0])
    ax_collide.text(0.5, 0.5, "Alpha Colliding Text", fontsize=11)
    ax_collide.text(0.505, 0.505, "Beta Colliding Text", fontsize=11)
    with pytest.raises(AssertionError, match="Alpha Colliding Text"):
        assert_zero_visual_overlaps(fig_collide)
    plt.close(fig_collide)

    fig_oob, ax_oob = plt.subplots(figsize=(6.0, 4.0))
    style_figure_and_axes(fig_oob, (ax_oob,))
    ax_oob.plot([0.0, 1.0], [0.0, 1.0])
    fig_oob.text(1.08, 0.5, "Overflow Outside Canvas", fontsize=11)
    with pytest.raises(AssertionError, match="Overflow Outside Canvas"):
        assert_zero_visual_overlaps(fig_oob)
    plt.close(fig_oob)

    fig_ok, ax_ok = plt.subplots(figsize=(6.5, 4.2))
    style_figure_and_axes(fig_ok, (ax_ok,))
    ax_ok.plot([0.0, 1.0], [0.2, 0.8], label="Clean Trajectory")
    ax_ok.set_title("Clean Non-Overlapping Diagnostic")
    ax_ok.set_xlabel("Period Index")
    ax_ok.set_ylabel("Weight Share (%)")
    ax_ok.text(0.18, 0.72, "Upper Left Note", fontsize=9)
    ax_ok.text(0.58, 0.25, "Lower Right Note", fontsize=9)
    ax_ok.legend(loc="upper right")
    fig_ok.subplots_adjust(left=0.14, right=0.95, bottom=0.16, top=0.88)
    assert_zero_visual_overlaps(fig_ok)
    plt.close(fig_ok)


def test_svg_export_is_byte_identical_and_strips_dc_date(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    apply_institutional_rcparams()

    def _build_probe_fig() -> Figure:
        fig, ax = plt.subplots(figsize=(6.0, 3.8))
        style_figure_and_axes(fig, (ax,))
        ax.plot([1.0, 2.0, 3.0], [2.5, 4.0, 3.2], color="#0D9488", linewidth=2.0, label="Estimator")
        ax.set_title("Deterministic Vector SVG Probe")
        ax.set_xlabel("Step")
        ax.set_ylabel("Error (pp)")
        ax.legend(loc="upper right")
        fig.subplots_adjust(left=0.14, right=0.95, bottom=0.18, top=0.86)
        return fig

    fig_a = _build_probe_fig()
    svg_a = export_deterministic_svg(fig_a, tmp_path / "probe_a.svg", png_preview_path=tmp_path / "probe_a.png")
    plt.close(fig_a)

    fig_b = _build_probe_fig()
    svg_b = export_deterministic_svg(fig_b, tmp_path / "probe_b.svg")
    plt.close(fig_b)

    assert svg_a.read_bytes() == svg_b.read_bytes()
    svg_text = svg_a.read_text(encoding="utf-8")
    assert "dc:date" not in svg_text
    assert "image/png;base64" not in svg_text
    assert "$" not in svg_text
    assert "#ffffff" in svg_text.lower()
    assert (tmp_path / "probe_a.png").is_file()
    assert (tmp_path / "probe_a.png").stat().st_size > 1000


def test_run_suite_quick_end_to_end_and_check_sync(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    expected_svgs = (
        "fig1_portfolio_share_vs_naive.svg",
        "fig2_collinearity_and_error_correlations.svg",
        "fig3_microstructure_crisis_and_solvers.svg",
        "fig4_multiseed_ablation_and_kappa_sweep.svg",
        "fig5_lm_hac_breaks_and_scaling.svg",
    )
    assert expected_svgs == FIGURE_FILENAMES

    preview_dir = tmp_path / "png_previews"
    rc_write = main(["--mode", "quick", "--output-dir", str(tmp_path), "--png-preview-dir", str(preview_dir)])
    assert rc_write == 0

    md_path = tmp_path / "BENCHMARKS.md"
    assert md_path.is_file()
    md_text = md_path.read_text(encoding="utf-8")
    assert "oracle" not in md_text.lower()
    assert "blind to unobserved true portfolio weights" in md_text
    assert "### Online Auto-Calibration vs. User-Configurable Structural Arguments" in md_text
    assert "Online Auto-Calibrated Parameters (From Past Returns Alone, Blind to True Holdings $w_m^\\ast$):" in md_text
    assert "User-Configurable Structural Arguments (Held Constant at Defaults Across Benchmark Seeds):" in md_text
    assert "(origin-centered cone, $w _ {c,0} = 0$, blind to true holdings)" in md_text
    assert "## Reproducibility, Quality Gates & Numerical Guarantees" in md_text
    for sym in (
        "$\\lambda_m$",
        "$\\eta_m$",
        "$\\delta_m$",
        "$\\hat{\\sigma} _ {\\varepsilon,m}$",
        "Window length $W$ (default $126$ trading days)",
        "exponential decay half-life $h$ (default $35$ trading days)",
        "multiday block length $k$ (default $2$ days in dynamic benchmarks)",
    ):
        assert sym in md_text
    for qa_cmd in (
        ".venv/bin/ruff format --check --no-cache .",
        ".venv/bin/ruff check --no-cache .",
        ".venv/bin/mypy --strict src tests examples benchmarks",
        ".venv/bin/pytest --cov=portfolio_inversion --cov-branch --cov-fail-under=100 -v",
        ".venv/bin/python examples/collinear_curve_benchmark.py",
        ".venv/bin/python -m benchmarks.run_suite --mode full --check",
    ):
        assert qa_cmd in md_text
    assert (
        "| Method | Weight MAE (pp) | Weight RMSE (pp) | Mean L1 Turnover (pp) | IS Adj. R2 | OOS Adj. R2 | OOS TE (bps) |"
        in md_text
    )
    assert "| Mean L1 Turnover (pp) | IS Adj. R2 | OOS Adj. R2 | OOS TE (bps) | Paired Win vs RBSA (%) |" in md_text
    assert "| Calm Max Abs. Weight Diff |" in md_text
    assert "| Max Abs. Diff vs CVXOPT |" in md_text
    assert "max abs. weight diff = " in md_text
    table_blocks = _validate_gfm_markdown_tables(md_text)
    assert len(table_blocks) == 10
    assert "Cash / T-Bills <= 20%" in md_text
    assert "from Long Gov. Bonds (7-15y) into Global Equities" in md_text
    assert "($w _ {\\text{FX}}^\\ast = 0$)" in md_text
    for raw_ident in ("w_short_rate", "w_true_overlay", "govt_long", "global_equity"):
        assert raw_ident not in md_text
    assert "assets/fig4_multiseed_ablation_and_kappa_sweep.svg" in md_text
    assert (
        "*Figure 4. 4-seed Monte Carlo ablation ladder with [P10, P90] error ranges "
        "(Panel A) and yield-curve collinearity condition-number sweep (Panel B).*"
    ) in md_text
    assert "assets/fig5_lm_hac_breaks_and_scaling.svg" in md_text
    assert (
        "*Figure 5. Type-I false-alarm control and detection power of HC2/Winsorized LM-HAC vs. "
        "homoskedastic chi-square under fat tails (Panel A), and Clarabel interior-point solve latency "
        "scaling across K x W (Panel B).*"
    ) in md_text
    assert "Falsified Heuristics & Negative Controls" in md_text
    assert "## References" in md_text
    assert (
        "Full bibliographic citations for all referenced works are listed in order of appearance in "
        "[README.md#references](../README.md#references)."
    ) in md_text
    assert len(VERIFIED_BENCHMARK_REFERENCES) == 17
    for citation, expected_prefix in zip(
        VERIFIED_BENCHMARK_REFERENCES, EXPECTED_VERIFIED_REFERENCE_PREFIXES, strict=True
    ):
        assert citation.startswith(expected_prefix), f"Expected prefix {expected_prefix!r}, got {citation!r}"
        assert citation not in md_text

    expected_svg_titles = {
        "fig1_portfolio_share_vs_naive.svg": (
            "Figure 1 — Collinear Yield-Curve &amp; FX Forward Overlay Recovery: "
            "Classical RBSA vs. Dynamic Convex Inversion"
        ),
        "fig2_collinearity_and_error_correlations.svg": (
            "Figure 2 — Collinear Yield-Curve Diagnostics: Factor Return Correlations vs. "
            "Signed RMS Weight-Error Coupling (pp)"
        ),
        "fig3_microstructure_crisis_and_solvers.svg": (
            "Figure 3 — Microstructure T+1 Attenuation, 2.5x Volatility Crisis Resilience, "
            "and 4-Solver Optimality Parity"
        ),
        "fig4_multiseed_ablation_and_kappa_sweep.svg": (
            "Figure 4 — Monte Carlo Multi-Seed Ablation (4 Seeds) &amp; Yield-Curve Collinearity Sweep"
        ),
        "fig5_lm_hac_breaks_and_scaling.svg": (
            "Figure 5 — Heavy-Tailed Structural-Break Control (LM-HAC vs. Chi-Square) "
            "&amp; Clarabel Solve Latency Scaling"
        ),
    }

    assert COLOR_INDIGO == "#4338CA"
    for svg_name in expected_svgs:
        svg_path = tmp_path / "assets" / svg_name
        assert svg_path.is_file(), f"Missing SVG figure: {svg_path}"
        assert svg_path.stat().st_size > 5_000
        svg_txt = svg_path.read_text(encoding="utf-8")
        assert "dc:date" not in svg_txt
        assert "image/png;base64" not in svg_txt
        assert "$" not in svg_txt
        assert expected_svg_titles[svg_name] in svg_txt
        if svg_name == "fig1_portfolio_share_vs_naive.svg":
            assert svg_txt.lower().count(COLOR_INDIGO.lower()) >= 5
            assert svg_txt.lower().count(COLOR_CRIMSON.lower()) == 1
            assert svg_txt.lower().count(COLOR_TEAL_DARK.lower()) == 1
            for label in (
                "Cash / T-Bills",
                "Mid Gov. Bonds (3-5y)",
                "Long Gov. Bonds (7-15y)",
                "Inflation-Linked Bonds",
                "Corporate Credit",
                "Global Equities",
                "FX Forward Overlay (Solid)",
            ):
                assert label in svg_txt
        if svg_name == "fig2_collinearity_and_error_correlations.svg":
            assert "Signed RMS Error Coupling (pp)" in svg_txt
            assert "Error Coupling" in svg_txt
            for short_lbl in (
                "Cash / Bills",
                "Mid Gov.",
                "Long Gov.",
                "Infl.-Linked",
                "Corp. Credit",
                "Global Eq.",
                "FX Forward",
            ):
                assert short_lbl in svg_txt
        png_path = preview_dir / svg_name.replace(".svg", ".png")
        assert png_path.is_file(), f"Missing PNG preview: {png_path}"

    rc_check = main(["--mode", "quick", "--output-dir", str(tmp_path), "--check"])
    assert rc_check == 0

    fresh_bundle = execute_benchmark_suite(mode="quick")
    assert isinstance(fresh_bundle, FullBenchmarkBundle)
    assert all(0.85 <= r.is_r2_adj <= 1.0 for r in fresh_bundle.representative_rows)
    assert (
        fresh_bundle.representative_rows[0].is_r2_adj - fresh_bundle.representative_rows[0].oos_r2_adj
        > fresh_bundle.representative_rows[-1].is_r2_adj - fresh_bundle.representative_rows[-1].oos_r2_adj
    )
    assert check_benchmarks_markdown_sync(md_text, fresh_bundle) == []
    assert check_benchmarks_markdown_sync(format_benchmarks_markdown(fresh_bundle), fresh_bundle) == []

    # Verify Figure 1 FX overlay color consistency (Panel A, Panel B, and Legend)
    fig1 = build_fig1_portfolio_share_vs_naive(fresh_bundle)
    try:
        _, ax_top_fx, _, ax_bot_fx = fig1.axes
        assert ax_top_fx.lines[2].get_color() == COLOR_INDIGO
        assert ax_bot_fx.lines[2].get_color() == COLOR_INDIGO
        fig1_leg = fig1.legends[0]
        leg_by_label = {t.get_text(): h for t, h in zip(fig1_leg.get_texts(), fig1_leg.legend_handles, strict=True)}
        assert "FX Forward Overlay (Solid)" in leg_by_label
        fx_handle = leg_by_label["FX Forward Overlay (Solid)"]
        assert isinstance(fx_handle, Line2D)
        assert fx_handle.get_color() == COLOR_INDIGO
    finally:
        plt.close(fig1)

    # Mutating a Clarabel QP latency cell to another positive finite value must still pass sync check
    clarabel_qp_line_re = re.compile(r"(\| QP \| Clarabel \| )\d+\.\d+( \| )\d+\.\d+( \|)")
    assert clarabel_qp_line_re.search(md_text) is not None
    md_drifted_clock = clarabel_qp_line_re.sub(r"\g<1>0.913\g<2>1.427\g<3>", md_text, count=1)
    assert md_drifted_clock != md_text
    assert check_benchmarks_markdown_sync(md_drifted_clock, fresh_bundle) == []

    # Non-positive latency cell must fail sync check
    md_zero_clock = clarabel_qp_line_re.sub(r"\g<1>0.000\g<2>1.427\g<3>", md_text, count=1)
    assert check_benchmarks_markdown_sync(md_zero_clock, fresh_bundle) != []

    # Mutating a deterministic econometric metric must fail --check
    target_metric = f"{fresh_bundle.representative_rows[0].mae_pp:.2f}"
    replacement_metric = "19.99" if target_metric != "19.99" else "29.99"
    md_tampered = md_text.replace(target_metric, replacement_metric, 1)
    assert md_tampered != md_text
    assert check_benchmarks_markdown_sync(md_tampered, fresh_bundle) != []
    md_path.write_text(md_tampered, encoding="utf-8")
    rc_tampered = main(["--mode", "quick", "--output-dir", str(tmp_path), "--check"])
    assert rc_tampered == 1

    for exported in (
        "COLOR_INDIGO",
        "FullBenchmarkBundle",
        "assert_zero_visual_overlaps",
        "check_benchmarks_markdown_sync",
        "export_deterministic_svg",
        "format_benchmarks_markdown",
        "render_all_benchmark_figures",
    ):
        assert exported in benchmarks.__all__
