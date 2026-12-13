"""Unit and property-based tests for multiday block samples, residual diagnostics, and LM-HAC break test."""

from __future__ import annotations

from typing import Any, cast

import hypothesis.extra.numpy as hnp
import hypothesis.strategies as st
import numpy as np
import pytest
from hypothesis import given, settings
from scipy.stats import f as scipy_f

import portfolio_inversion as pi
from portfolio_inversion import (
    LmHacResult,
    ResidualDiagnostics,
    compute_sample_weights,
)
from portfolio_inversion.diagnostics import (
    build_multiday_block_samples,
    compute_r2_scores,
    compute_residual_diagnostics,
    test_lm_hac_structural_break,
)


def _reference_lm_hac_statistical(
    x_mat: np.ndarray,
    e_vec: np.ndarray,
    *,
    alpha: float = 0.001,
    hac_lags: int = 2,
) -> tuple[bool, float, float, float, np.ndarray]:
    """Reference statistical Newey-West HAC Welch-Satterthwaite LM test for numerical parity verification."""
    t_obs, k_assets = x_mat.shape
    if t_obs < 8 or float(np.trace(x_mat.T @ x_mat)) <= 1e-18:
        return False, 1.0, 0.0, 1.0, np.zeros(k_assets, dtype=np.float64)

    xtx = x_mat.T @ x_mat
    reg = 0.05 * max(float(np.trace(xtx)) / max(k_assets, 1), 1e-18) * np.eye(k_assets, dtype=np.float64)
    p_inv = np.linalg.solve(xtx + reg, np.eye(k_assets, dtype=np.float64))

    h_hat = p_inv @ xtx
    df_fit = float(np.clip(np.trace(h_hat), 0.0, max(float(t_obs) - 4.0, 1.0)))
    h_diag = np.clip(np.sum((x_mat @ p_inv) * x_mat, axis=1), 0.0, 0.85)
    beta_hat = p_inv @ (x_mat.T @ e_vec)
    u_hc2 = (e_vec - x_mat @ beta_hat) / np.sqrt(1.0 - h_diag)

    u_med = float(np.median(u_hc2))
    sig_u = max(1.4826 * float(np.median(np.abs(u_hc2 - u_med))), 1e-6)
    e_rob = np.clip(e_vec, -2.5 * sig_u, 2.5 * sig_u)
    u_rob = np.clip(u_hc2 - u_med, -2.5 * sig_u, 2.5 * sig_u)

    g_vec = x_mat.T @ e_rob
    s_u = x_mat * u_rob[:, None]
    s_u = s_u - np.mean(s_u, axis=0, keepdims=True)
    dof_scale = float(t_obs) / float(max(t_obs - df_fit, 4.0))
    v_white = (s_u.T @ s_u) * dof_scale
    v_c = v_white.copy()
    max_lag = min(int(hac_lags), max(0, t_obs // 4))
    for lag_k in range(1, max_lag + 1):
        w_l = 1.0 - float(lag_k) / float(max_lag + 1)
        gamma_l = (s_u[lag_k:].T @ s_u[:-lag_k]) * dof_scale
        v_c = v_c + w_l * (gamma_l + gamma_l.T)
    v_c = 0.5 * (v_c + v_c.T)
    ev, vec = np.linalg.eigh(v_c)
    v_hac_psd = (vec * np.maximum(ev, 1e-18)[None, :]) @ vec.T
    m_w = p_inv @ v_white
    m_h = p_inv @ v_hac_psd
    v_eff = v_hac_psd if float(np.trace(m_h)) >= float(np.trace(m_w)) else v_white

    q_val = max(0.0, float(g_vec @ (p_inv @ g_vec)))
    m_mat = p_inv @ v_eff
    tr1 = max(float(np.trace(m_mat)), 1e-18)
    tr2 = max(float(np.trace(m_mat @ m_mat)), 1e-18)
    df_sw = float(np.clip((tr1**2) / tr2, 1.0, float(k_assets)))
    lm_sw = df_sw * (q_val / tr1)
    p_val = float(scipy_f.sf(lm_sw / df_sw, dfn=df_sw, dfd=max(float(t_obs) - df_fit, 4.0)))
    return bool(p_val < alpha), p_val, lm_sw, df_sw, beta_hat


def test_diagnostics_top_level_reexports_and_pytest_guard() -> None:
    for symbol in (
        "build_multiday_block_samples",
        "compute_r2_scores",
        "compute_residual_diagnostics",
        "test_lm_hac_structural_break",
    ):
        assert hasattr(pi, symbol), f"Missing top-level export: {symbol}"
        assert symbol in pi.__all__, f"Missing __all__ entry: {symbol}"
    assert getattr(test_lm_hac_structural_break, "__test__", True) is False


def test_build_multiday_block_samples_compounding_overlap_and_non_overlap() -> None:
    x_win = np.array(
        [
            [0.01, -0.02],
            [0.03, 0.01],
            [-0.01, 0.04],
            [0.02, -0.01],
            [0.00, 0.02],
        ],
        dtype=np.float64,
    )
    y_win = np.array([0.005, 0.015, 0.010, 0.002, 0.008], dtype=np.float64)
    ewma_w = compute_sample_weights(5, halflife_days=3.0)

    # Overlapping 2-day blocks: W - k + 1 = 4 rows, normalized by sqrt(2)
    x_ov, y_ov, sw_ov = build_multiday_block_samples(
        x_win, y_win, block_days=2, sample_w=ewma_w, overlap=True, normalize_by_sqrt_k=True
    )
    assert x_ov.shape == (4, 2)
    assert y_ov.shape == (4,)
    assert sw_ov.shape == (4,)
    sqrt2 = float(np.sqrt(2))
    for s in range(4):
        expected_x = ((1.0 + x_win[s]) * (1.0 + x_win[s + 1]) - 1.0) / sqrt2
        expected_y = ((1.0 + y_win[s]) * (1.0 + y_win[s + 1]) - 1.0) / sqrt2
        np.testing.assert_allclose(x_ov[s], expected_x, rtol=0.0, atol=1e-15)
        assert y_ov[s] == pytest.approx(expected_y, abs=1e-15)
    expected_sw_ov = ewma_w[1:] / np.sum(ewma_w[1:])
    np.testing.assert_allclose(sw_ov, expected_sw_ov, rtol=0.0, atol=1e-15)

    # Disjoint 2-day blocks: W // k = 2 rows, unnormalized (scale_div = 1.0)
    x_no, y_no, sw_no = build_multiday_block_samples(
        x_win, y_win, block_days=2, sample_w=None, overlap=False, normalize_by_sqrt_k=False
    )
    assert x_no.shape == (2, 2)
    assert y_no.shape == (2,)
    np.testing.assert_allclose(x_no[0], (1.0 + x_win[0]) * (1.0 + x_win[1]) - 1.0, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(x_no[1], (1.0 + x_win[2]) * (1.0 + x_win[3]) - 1.0, rtol=0.0, atol=1e-15)
    assert y_no[0] == pytest.approx((1.0 + y_win[0]) * (1.0 + y_win[1]) - 1.0, abs=1e-15)
    assert y_no[1] == pytest.approx((1.0 + y_win[2]) * (1.0 + y_win[3]) - 1.0, abs=1e-15)
    np.testing.assert_allclose(sw_no, np.array([0.5, 0.5], dtype=np.float64), rtol=0.0, atol=1e-15)


def test_build_multiday_block_samples_identity_copies_and_zero_endpoint_fallback() -> None:
    x_win = np.array([[0.01, 0.02], [-0.01, 0.03], [0.005, -0.005]], dtype=np.float64)
    y_win = np.array([0.015, 0.010, 0.000], dtype=np.float64)
    raw_w = np.array([2.0, 3.0, 5.0], dtype=np.float64)

    # block_days == 1 returns defensive copies and normalized sample weights
    x_b1, y_b1, sw_b1 = build_multiday_block_samples(x_win, y_win, block_days=1, sample_w=raw_w)
    assert x_b1 is not x_win
    assert y_b1 is not y_win
    np.testing.assert_array_equal(x_b1, x_win)
    np.testing.assert_array_equal(y_b1, y_win)
    np.testing.assert_allclose(sw_b1, np.array([0.2, 0.3, 0.5], dtype=np.float64), rtol=0.0, atol=1e-15)
    x_b1[0, 0] = 99.0
    y_b1[0] = -99.0
    assert x_win[0, 0] == 0.01
    assert y_win[0] == 0.015

    # W < block_days also returns defensive 1d/2d copies and uniform weights when sample_w is None
    x_short, y_short, sw_short = build_multiday_block_samples(x_win, y_win, block_days=5)
    assert x_short is not x_win
    assert y_short is not y_win
    assert y_short.ndim == 1
    np.testing.assert_array_equal(x_short, x_win)
    np.testing.assert_array_equal(y_short, y_win)
    np.testing.assert_allclose(sw_short, np.full(3, 1.0 / 3.0, dtype=np.float64), rtol=0.0, atol=1e-15)

    # Zero weight at selected block endpoints falls back to uniform 1 / n_blocks
    x4 = np.array([[0.01, 0.0], [0.02, 0.0], [0.03, 0.0], [0.04, 0.0]], dtype=np.float64)
    y4 = np.array([0.01, 0.02, 0.03, 0.04], dtype=np.float64)
    sw_zero_ends = np.array([1.0, 0.0, 2.0, 0.0], dtype=np.float64)
    _, _, sw_fb = build_multiday_block_samples(x4, y4, block_days=2, sample_w=sw_zero_ends, overlap=False)
    np.testing.assert_allclose(sw_fb, np.array([0.5, 0.5], dtype=np.float64), rtol=0.0, atol=1e-15)


def test_build_multiday_block_samples_validation_errors() -> None:
    x_ok = np.ones((4, 2), dtype=np.float64) * 0.01
    y_ok = np.ones(4, dtype=np.float64) * 0.01

    with pytest.raises(ValueError, match="block_days"):
        build_multiday_block_samples(x_ok, y_ok, block_days=0)
    with pytest.raises(ValueError, match="block_days"):
        build_multiday_block_samples(x_ok, y_ok, block_days=-3)
    with pytest.raises(ValueError, match="block_days"):
        build_multiday_block_samples(x_ok, y_ok, block_days=cast(Any, True))
    with pytest.raises(ValueError, match="block_days"):
        build_multiday_block_samples(x_ok, y_ok, block_days=cast(Any, 2.5))
    with pytest.raises(ValueError, match="overlap"):
        build_multiday_block_samples(x_ok, y_ok, overlap=cast(Any, 1))
    with pytest.raises(ValueError, match="normalize_by_sqrt_k"):
        build_multiday_block_samples(x_ok, y_ok, normalize_by_sqrt_k=cast(Any, "yes"))
    with pytest.raises(ValueError, match="y_win"):
        build_multiday_block_samples(x_ok, np.ones(3, dtype=np.float64))
    with pytest.raises(ValueError, match="X_win"):
        build_multiday_block_samples(np.array([[np.nan, 0.0], [0.0, 0.0]]), np.zeros(2))
    with pytest.raises(ValueError, match="y_win"):
        build_multiday_block_samples(x_ok, np.array([0.0, np.inf, 0.0, 0.0]))
    with pytest.raises(ValueError, match="sample_w"):
        build_multiday_block_samples(x_ok, y_ok, sample_w=np.array([0.5, -0.1, 0.3, 0.3]))
    with pytest.raises(ValueError, match="sample_w"):
        build_multiday_block_samples(x_ok, y_ok, sample_w=np.zeros(4))
    with pytest.raises(ValueError, match="sample_w"):
        build_multiday_block_samples(x_ok, y_ok, sample_w=np.ones(3))
    with pytest.raises(ValueError, match="sample_w"):
        build_multiday_block_samples(x_ok, y_ok, sample_w=np.array([1.0, np.nan, 1.0, 1.0]))


@st.composite
def _block_sample_inputs(
    draw: st.DrawFn,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray | None, bool, bool]:
    w_len = draw(st.integers(min_value=1, max_value=24))
    k_assets = draw(st.integers(min_value=1, max_value=5))
    ret_elems = st.floats(min_value=-0.4, max_value=0.4, allow_nan=False, allow_infinity=False)
    x_win = draw(hnp.arrays(np.float64, (w_len, k_assets), elements=ret_elems))
    y_win = draw(hnp.arrays(np.float64, (w_len,), elements=ret_elems))
    block_days = draw(st.integers(min_value=1, max_value=7))
    overlap = draw(st.booleans())
    norm_sqrt = draw(st.booleans())
    use_sw = draw(st.booleans())
    sample_w: np.ndarray | None = None
    if use_sw:
        raw_sw = draw(
            hnp.arrays(
                np.float64,
                (w_len,),
                elements=st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
            )
        )
        if float(np.sum(raw_sw)) <= 1e-9:
            raw_sw[0] = 1.0
        sample_w = raw_sw
    return x_win, y_win, block_days, sample_w, overlap, norm_sqrt


@settings(max_examples=60, deadline=None)
@given(data=_block_sample_inputs())
def test_build_multiday_block_samples_hypothesis_invariants(
    data: tuple[np.ndarray, np.ndarray, int, np.ndarray | None, bool, bool],
) -> None:
    x_win, y_win, block_days, sample_w, overlap, norm_sqrt = data
    x_blk, y_blk, sw_blk = build_multiday_block_samples(
        x_win,
        y_win,
        block_days=block_days,
        sample_w=sample_w,
        overlap=overlap,
        normalize_by_sqrt_k=norm_sqrt,
    )
    w_len, k_assets = x_win.shape
    if block_days == 1 or w_len < block_days:
        expected_rows = w_len
    elif overlap:
        expected_rows = w_len - block_days + 1
    else:
        expected_rows = w_len // block_days

    assert x_blk.shape == (expected_rows, k_assets)
    assert y_blk.shape == (expected_rows,)
    assert sw_blk.shape == (expected_rows,)
    assert np.all(np.isfinite(x_blk))
    assert np.all(np.isfinite(y_blk))
    assert np.all(np.isfinite(sw_blk))
    assert np.all(sw_blk >= 0.0)
    assert float(np.sum(sw_blk)) == pytest.approx(1.0, abs=1e-12)


def test_compute_r2_scores_and_residual_diagnostics_exact_and_edge_cases() -> None:
    y_true = np.array([0.01, -0.02, 0.015, 0.005, -0.01, 0.02, -0.005, 0.012], dtype=np.float64)

    # Exact prediction on varying series
    diag_exact = compute_residual_diagnostics(y_true, y_true.copy(), n_features=3, max_lag=5)
    assert isinstance(diag_exact, ResidualDiagnostics)
    assert diag_exact.r2 == 1.0
    assert diag_exact.r2_adj == 1.0
    assert diag_exact.tracking_error_bps == 0.0
    assert diag_exact.excess_kurtosis == 0.0
    assert diag_exact.acf == (0.0,) * 5

    # Constant y_true: exact match -> (1.0, 1.0); nonzero residual -> (0.0, 0.0)
    y_const = np.full(10, 0.003, dtype=np.float64)
    assert compute_r2_scores(y_const, y_const.copy(), n_features=2) == (1.0, 1.0)
    y_off = np.full(10, 0.004, dtype=np.float64)
    assert compute_r2_scores(y_const, y_off, n_features=2) == (0.0, 0.0)
    diag_const_err = compute_residual_diagnostics(y_const, y_off, n_features=2)
    assert diag_const_err.r2 == 0.0
    assert diag_const_err.r2_adj == 0.0
    assert diag_const_err.tracking_error_bps == pytest.approx(0.0, abs=1e-12)
    assert diag_const_err.excess_kurtosis == 0.0
    assert diag_const_err.acf == (0.0,) * 5

    # Degrees-of-freedom guard: n <= n_features + 1 -> r2_adj == r2
    y_pred_partial = y_true * 0.75
    r2_eq, r2_adj_eq = compute_r2_scores(y_true, y_pred_partial, n_features=7)
    assert r2_adj_eq == r2_eq
    r2_lt, r2_adj_lt = compute_r2_scores(y_true, y_pred_partial, n_features=12)
    assert r2_adj_lt == r2_lt
    r2_reg, r2_adj_reg = compute_r2_scores(y_true, y_pred_partial, n_features=2)
    assert r2_adj_reg < r2_reg < 1.0

    # Alternating series (-1)^t: strongly negative ACF(1) (< -0.4), and 0.0 when len <= lag + 2
    alt_5 = np.array([0.01, -0.01, 0.01, -0.01, 0.01], dtype=np.float64)
    diag_alt = compute_residual_diagnostics(alt_5, np.zeros(5, dtype=np.float64), max_lag=5)
    assert diag_alt.acf[0] < -0.4
    assert diag_alt.acf[0] == pytest.approx(-1.0, abs=1e-12)
    assert diag_alt.acf[1] == pytest.approx(1.0, abs=1e-12)
    # len == 5 <= lag + 2 for lags 3, 4, 5
    assert diag_alt.acf[2:] == (0.0, 0.0, 0.0)

    # Degenerate slice dispersion (global sd > 1e-12, but one lag slice has std == 0)
    spike_head = np.array([0.02, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    spike_tail = np.array([0.0, 0.0, 0.0, 0.0, 0.02], dtype=np.float64)
    assert compute_residual_diagnostics(spike_head, np.zeros(5), max_lag=2).acf == (0.0, 0.0)
    assert compute_residual_diagnostics(spike_tail, np.zeros(5), max_lag=2).acf == (0.0, 0.0)
    assert compute_residual_diagnostics(y_true, y_pred_partial, max_lag=0).acf == ()


def test_compute_residual_diagnostics_reference_parity_and_validation() -> None:
    rng = np.random.default_rng(2026)
    y_true = rng.normal(0.0004, 0.008, size=80)
    y_pred = y_true - rng.normal(0.0, 0.0015, size=80)
    diag = compute_residual_diagnostics(y_true, y_pred, n_features=6, max_lag=5)

    res = y_true - y_pred
    expected_te_bps = float(np.std((y_true - y_pred) * 1e4))
    denom = float(np.sum((y_true - np.mean(y_true)) ** 2))
    expected_r2 = 1.0 - float(np.sum(res**2)) / denom
    expected_r2_adj = float(1.0 - (1.0 - expected_r2) * (len(y_true) - 1) / (len(y_true) - 6 - 1))
    sd = float(np.std(res))
    expected_kurt = float(np.mean(((res - np.mean(res)) / sd) ** 4) - 3.0)
    expected_acf = tuple(float(np.corrcoef(res[:-k], res[k:])[0, 1]) for k in range(1, 6))

    assert diag.r2 == expected_r2
    assert diag.r2_adj == expected_r2_adj
    assert diag.tracking_error_bps == expected_te_bps
    assert diag.excess_kurtosis == expected_kurt
    assert diag.acf == expected_acf

    with pytest.raises(ValueError, match="y_pred"):
        compute_r2_scores(np.ones(5), np.ones(4))
    with pytest.raises(ValueError, match="n_features"):
        compute_r2_scores(np.ones(5), np.ones(5), n_features=-1)
    with pytest.raises(ValueError, match="n_features"):
        compute_r2_scores(np.ones(5), np.ones(5), n_features=cast(Any, True))
    with pytest.raises(ValueError, match="max_lag"):
        compute_residual_diagnostics(np.ones(5), np.ones(5), max_lag=-1)
    with pytest.raises(ValueError, match="y_true"):
        compute_residual_diagnostics(np.array([]), np.array([]))


def test_lm_hac_structural_break_null_alternative_short_and_zero_design() -> None:
    rng = np.random.default_rng(42)
    t_obs, k_assets = 60, 5
    x_recent = rng.normal(0.0, 0.01, size=(t_obs, k_assets))

    # Null hypothesis: Gaussian white noise
    e_null = rng.normal(0.0, 0.002, size=t_obs)
    res_null = test_lm_hac_structural_break(x_recent, e_null, alpha=0.001, hac_lags=2)
    assert isinstance(res_null, LmHacResult)
    assert res_null.p_value > 0.05
    assert res_null.detected is False
    assert res_null.lm_stat >= 0.0
    assert 1.0 <= res_null.effective_df <= float(k_assets)
    assert res_null.estimated_shift.shape == (k_assets,)
    assert res_null.estimated_shift.flags.writeable is False

    # Strong structural shift: ||delta_w||_1 == 0.30
    raw_shift = np.array([0.12, -0.08, 0.05, -0.03, 0.02], dtype=np.float64)
    assert float(np.sum(np.abs(raw_shift))) == pytest.approx(0.30, abs=1e-15)
    e_break = x_recent @ raw_shift + rng.normal(0.0, 0.0003, size=t_obs)
    res_break = test_lm_hac_structural_break(x_recent, e_break, alpha=0.001, hac_lags=2)
    assert res_break.p_value < 1e-4
    assert res_break.detected is True
    assert float(np.corrcoef(res_break.estimated_shift, raw_shift)[0, 1]) > 0.85

    # Short sample T < 8 (including T = 5 and T = 0) and zero design X_recent == 0
    for x_deg, e_deg in (
        (rng.normal(0.0, 0.01, size=(5, 4)), rng.normal(0.0, 0.002, size=5)),
        (np.empty((0, 4), dtype=np.float64), np.empty(0, dtype=np.float64)),
        (np.zeros((20, 4), dtype=np.float64), rng.normal(0.0, 0.002, size=20)),
    ):
        res_deg = test_lm_hac_structural_break(x_deg, e_deg)
        assert res_deg.detected is False
        assert res_deg.p_value == 1.0
        assert res_deg.lm_stat == 0.0
        assert res_deg.effective_df == 1.0
        np.testing.assert_array_equal(res_deg.estimated_shift, np.zeros(4, dtype=np.float64))


def test_lm_hac_structural_break_reference_parity_and_envelope_branches() -> None:
    rng = np.random.default_rng(777)

    # Case 1: Positively autocorrelated scores (V_eff selects V_hac_psd)
    x_pos = np.abs(rng.normal(0.01, 0.003, size=(32, 3)))
    ar_noise = np.zeros(32, dtype=np.float64)
    eps = rng.normal(0.0, 0.002, size=32)
    for t in range(1, 32):
        ar_noise[t] = 0.75 * ar_noise[t - 1] + eps[t]

    # Case 2: Negatively autocorrelated scores (V_eff selects V_white conservative envelope)
    x_neg = np.ones((24, 2), dtype=np.float64) * np.array([[0.01, 0.02]], dtype=np.float64)
    x_neg += rng.normal(0.0, 0.001, size=(24, 2))
    alt_res = np.array([0.003 * ((-1.0) ** t) for t in range(24)], dtype=np.float64)

    # Case 3: hac_lags == 0 (White HC2 only, zero Bartlett lags)
    x_w0 = rng.normal(0.0, 0.012, size=(28, 4))
    e_w0 = x_w0 @ np.array([0.08, -0.06, 0.02, -0.04]) + rng.normal(0.0, 0.001, size=28)

    for x_case, e_case, lags in ((x_pos, ar_noise, 2), (x_neg, alt_res, 2), (x_w0, e_w0, 0)):
        got = test_lm_hac_structural_break(x_case, e_case, alpha=0.001, hac_lags=lags)
        exp_det, exp_p, exp_lm, exp_df, exp_beta = _reference_lm_hac_statistical(
            x_case, e_case, alpha=0.001, hac_lags=lags
        )
        assert got.detected is exp_det
        assert abs(got.p_value - exp_p) <= 1e-14
        assert abs(got.lm_stat - exp_lm) <= 1e-14
        assert abs(got.effective_df - exp_df) <= 1e-14
        np.testing.assert_allclose(got.estimated_shift, exp_beta, rtol=0.0, atol=1e-14)


def test_lm_hac_structural_break_validation_errors() -> None:
    x_ok = np.ones((12, 2), dtype=np.float64) * 0.01
    e_ok = np.ones(12, dtype=np.float64) * 0.001

    for bad_alpha in (0.0, 1.0, -0.05, 1.2, np.nan):
        with pytest.raises(ValueError, match="alpha"):
            test_lm_hac_structural_break(x_ok, e_ok, alpha=bad_alpha)
    with pytest.raises(ValueError, match="alpha"):
        test_lm_hac_structural_break(x_ok, e_ok, alpha=cast(Any, True))
    with pytest.raises(ValueError, match="hac_lags"):
        test_lm_hac_structural_break(x_ok, e_ok, hac_lags=-1)
    with pytest.raises(ValueError, match="hac_lags"):
        test_lm_hac_structural_break(x_ok, e_ok, hac_lags=cast(Any, False))
    with pytest.raises(ValueError, match="residuals"):
        test_lm_hac_structural_break(x_ok, np.ones(10, dtype=np.float64))
    with pytest.raises(ValueError, match="X_recent"):
        test_lm_hac_structural_break(np.empty((12, 0), dtype=np.float64), e_ok)
    with pytest.raises(ValueError, match="X_recent"):
        test_lm_hac_structural_break(cast(Any, np.ones(12, dtype=np.float64)), e_ok)


@settings(max_examples=50, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    t_obs=st.integers(min_value=16, max_value=45),
    k_assets=st.integers(min_value=2, max_value=6),
    scale_c=st.floats(min_value=0.25, max_value=4.0, allow_nan=False, allow_infinity=False),
    hac_lags=st.integers(min_value=0, max_value=3),
)
def test_lm_hac_structural_break_hypothesis_scale_invariance(
    seed: int,
    t_obs: int,
    k_assets: int,
    scale_c: float,
    hac_lags: int,
) -> None:
    rng = np.random.default_rng(seed)
    x_mat = rng.normal(0.0, 0.01, size=(t_obs, k_assets))
    shift = rng.normal(0.0, 0.05, size=k_assets)
    residuals = x_mat @ shift + rng.normal(0.0, 0.003, size=t_obs)

    base = test_lm_hac_structural_break(x_mat, residuals, alpha=0.001, hac_lags=hac_lags)
    scaled = test_lm_hac_structural_break(scale_c * x_mat, scale_c * residuals, alpha=0.001, hac_lags=hac_lags)

    assert scaled.p_value == pytest.approx(base.p_value, abs=1e-9)
    assert scaled.lm_stat == pytest.approx(base.lm_stat, abs=1e-9)
    assert scaled.effective_df == pytest.approx(base.effective_df, abs=1e-9)
    np.testing.assert_allclose(scaled.estimated_shift, base.estimated_shift, rtol=0.0, atol=1e-9)
