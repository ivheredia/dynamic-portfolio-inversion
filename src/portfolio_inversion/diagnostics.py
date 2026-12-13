"""Multiday block sample aggregation, return tracking diagnostics, and LM-HAC structural-break testing."""

from __future__ import annotations

from typing import Final

import numpy as np
from scipy.stats import f as _f_dist

from portfolio_inversion import huber_socp as _hs
from portfolio_inversion import regularization as _reg
from portfolio_inversion import types as _t

_BPS_SCALE: Final[float] = 1e4
_RSS_DENOM_TOL: Final[float] = 1e-18
_RESID_STD_TOL: Final[float] = 1e-12
_MIN_ACF_EXTRA_OBS: Final[int] = 2
_KURTOSIS_MOMENT: Final[int] = 4
_NORMAL_KURTOSIS: Final[float] = 3.0
_MIN_HAC_OBS: Final[int] = 8
_RIDGE_TRACE_FRAC: Final[float] = 0.05
_MAX_HC2_LEVERAGE: Final[float] = 0.85
_SIGMA_FLOOR: Final[float] = 1e-6
_WINSOR_Z: Final[float] = 2.5
_MIN_EFFECTIVE_DOF: Final[float] = 4.0
_PSD_EIG_FLOOR: Final[float] = 1e-18
_HAC_MAX_WINDOW_DIVISOR: Final[int] = 4


def build_multiday_block_samples(
    X_win: _t.FloatArray,
    y_win: _t.FloatArray,
    block_days: int = 2,
    *,
    sample_w: _t.FloatArray | None = None,
    overlap: bool = True,
    normalize_by_sqrt_k: bool = True,
) -> tuple[_t.FloatArray, _t.FloatArray, _t.FloatArray]:
    """Aggregate daily returns into overlapping or disjoint k-day compounded return blocks."""
    x_arr = _t._require_matrix(X_win, "X_win")
    w_len = int(x_arr.shape[0])
    y_arr = _t._require_vector(y_win, "y_win", w_len)
    k = _t._require_int(block_days, "block_days", 1)
    use_overlap = _t._require_bool(overlap, "overlap")
    norm_sqrt = _t._require_bool(normalize_by_sqrt_k, "normalize_by_sqrt_k")
    sw_norm = (
        _reg.compute_sample_weights(w_len)
        if sample_w is None
        else _reg._normalize_sample_weights(sample_w, w_len, "sample_w")
    )
    if k == 1 or w_len < k:
        return x_arr.copy(), y_arr.copy(), sw_norm

    starts = range(0, w_len - k + 1, 1 if use_overlap else k)
    scale_div = float(np.sqrt(k)) if norm_sqrt else 1.0
    x_blk = np.vstack([(np.prod(1.0 + x_arr[s : s + k], axis=0) - 1.0) / scale_div for s in starts])
    y_blk = np.asarray([float(np.prod(1.0 + y_arr[s : s + k]) - 1.0) / scale_div for s in starts], dtype=np.float64)
    w_raw = np.asarray([float(sw_norm[s + k - 1]) for s in starts], dtype=np.float64)
    w_sum = float(np.sum(w_raw))
    sw_blk = (
        np.full(w_raw.shape[0], 1.0 / w_raw.shape[0], dtype=np.float64)
        if w_sum <= 0.0
        else np.asarray(w_raw / w_sum, dtype=np.float64)
    )
    return np.asarray(x_blk, dtype=np.float64), y_blk, sw_blk


def compute_r2_scores(y_true: _t.FloatArray, y_pred: _t.FloatArray, n_features: int = 0) -> tuple[float, float]:
    """Compute classical R^2 and degrees-of-freedom-adjusted R^2_adj."""
    y_arr = _t._require_vector(y_true, "y_true")
    n_obs = int(y_arr.shape[0])
    y_hat_arr = _t._require_vector(y_pred, "y_pred", n_obs)
    p_feats = _t._require_int(n_features, "n_features", 0)
    rss = float(np.sum((y_arr - y_hat_arr) ** 2))
    tss = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
    if tss <= _RSS_DENOM_TOL:
        return (1.0, 1.0) if rss <= _RSS_DENOM_TOL else (0.0, 0.0)
    r2 = 1.0 - rss / tss
    if n_obs <= p_feats + 1:
        return float(r2), float(r2)
    return float(r2), float(1.0 - (1.0 - r2) * (n_obs - 1) / (n_obs - p_feats - 1))


def _slice_autocorrelation(res: _t.FloatArray, lag_k: int) -> float:
    if res.shape[0] <= lag_k + _MIN_ACF_EXTRA_OBS:
        return 0.0
    left, right = res[:-lag_k], res[lag_k:]
    if float(np.std(left)) < _RESID_STD_TOL or float(np.std(right)) < _RESID_STD_TOL:
        return 0.0
    return float(np.corrcoef(left, right)[0, 1])


def compute_residual_diagnostics(
    y_true: _t.FloatArray, y_pred: _t.FloatArray, *, n_features: int = 0, max_lag: int = 5
) -> _t.ResidualDiagnostics:
    """Compute R^2, adjusted R^2, tracking error (bps), excess kurtosis, and residual ACF."""
    y_arr = _t._require_vector(y_true, "y_true")
    y_hat_arr = _t._require_vector(y_pred, "y_pred", int(y_arr.shape[0]))
    p_feats, n_lags = _t._require_int(n_features, "n_features", 0), _t._require_int(max_lag, "max_lag", 0)

    r2, r2_adj = compute_r2_scores(y_arr, y_hat_arr, p_feats)
    res = y_arr - y_hat_arr
    te_bps, sd = float(np.std(res * _BPS_SCALE)), float(np.std(res))
    if sd > _RESID_STD_TOL:
        kurt = float(np.mean(((res - np.mean(res)) / sd) ** _KURTOSIS_MOMENT) - _NORMAL_KURTOSIS)
        acf = tuple(_slice_autocorrelation(res, lag_k) for lag_k in range(1, n_lags + 1))
    else:
        kurt, acf = 0.0, (0.0,) * n_lags
    return _t.ResidualDiagnostics(r2=r2, r2_adj=r2_adj, tracking_error_bps=te_bps, excess_kurtosis=kurt, acf=acf)


def _newey_west_score_covariances(
    scores: _t.FloatArray, dof_scale: float, max_lag: int
) -> tuple[_t.FloatArray, _t.FloatArray]:
    v_white = np.asarray((scores.T @ scores) * dof_scale, dtype=np.float64)
    v_hac = v_white.copy()
    for lag_k in range(1, max_lag + 1):
        weight = 1.0 - float(lag_k) / float(max_lag + 1)
        gamma_l = (scores[lag_k:].T @ scores[:-lag_k]) * dof_scale
        v_hac = v_hac + weight * (gamma_l + gamma_l.T)
    eigvals, eigvecs = np.linalg.eigh(0.5 * (v_hac + v_hac.T))
    v_hac_psd = np.asarray((eigvecs * np.maximum(eigvals, _PSD_EIG_FLOOR)[None, :]) @ eigvecs.T, dtype=np.float64)
    return v_white, v_hac_psd


def test_lm_hac_structural_break(
    X_recent: _t.FloatArray, residuals: _t.FloatArray, *, alpha: float = 0.001, hac_lags: int = 2
) -> _t.LmHacResult:
    """Run HC2-studentized, MAD-Winsorized Newey-West HAC Welch-Satterthwaite LM structural-break test."""
    x_arr = _t._to_f64(X_recent, "X_recent", ndim=2)
    t_obs, k_assets = x_arr.shape
    if k_assets < 1:
        raise ValueError("X_recent must have at least 1 column.")
    e_arr = _t._require_vector(residuals, "residuals", t_obs, allow_empty=True)
    alpha_val = _t._require_scalar(alpha, "alpha", 0.0, strict=True)
    lags = _t._require_int(hac_lags, "hac_lags", 0)
    if alpha_val >= 1.0:
        raise ValueError("alpha must satisfy 0.0 < alpha < 1.0.")
    xtx = x_arr.T @ x_arr
    if t_obs < _MIN_HAC_OBS or float(np.trace(xtx)) <= _PSD_EIG_FLOOR:
        return _t.LmHacResult(False, 1.0, 0.0, 1.0, np.zeros(k_assets, dtype=np.float64))

    eye_k = np.eye(k_assets, dtype=np.float64)
    reg = _RIDGE_TRACE_FRAC * max(float(np.trace(xtx)) / k_assets, _PSD_EIG_FLOOR) * eye_k
    p_inv = np.asarray(np.linalg.solve(xtx + reg, eye_k), dtype=np.float64)
    df_fit = float(np.clip(np.trace(p_inv @ xtx), 0.0, max(float(t_obs) - _MIN_EFFECTIVE_DOF, 1.0)))
    h_diag = np.clip(np.sum((x_arr @ p_inv) * x_arr, axis=1), 0.0, _MAX_HC2_LEVERAGE)
    beta_hat = np.asarray(p_inv @ (x_arr.T @ e_arr), dtype=np.float64)
    u_hc2 = (e_arr - x_arr @ beta_hat) / np.sqrt(1.0 - h_diag)

    u_med = float(np.median(u_hc2))
    sig_u = max(_hs.NORMAL_CONSISTENT_MAD_FACTOR * float(np.median(np.abs(u_hc2 - u_med))), _SIGMA_FLOOR)
    win_cap = _WINSOR_Z * sig_u
    e_rob, u_rob = np.clip(e_arr, -win_cap, win_cap), np.clip(u_hc2 - u_med, -win_cap, win_cap)

    score_vec = x_arr.T @ e_rob
    raw_scores = x_arr * u_rob[:, None]
    scores = raw_scores - np.mean(raw_scores, axis=0, keepdims=True)
    denom_dof = max(float(t_obs) - df_fit, _MIN_EFFECTIVE_DOF)
    max_lag = min(lags, max(0, t_obs // _HAC_MAX_WINDOW_DIVISOR))
    v_white, v_hac_psd = _newey_west_score_covariances(scores, float(t_obs) / denom_dof, max_lag)
    v_eff = v_hac_psd if float(np.trace(p_inv @ v_hac_psd)) >= float(np.trace(p_inv @ v_white)) else v_white

    quad_stat = max(0.0, float(score_vec @ (p_inv @ score_vec)))
    m_mat = p_inv @ v_eff
    tr1, tr2 = max(float(np.trace(m_mat)), _PSD_EIG_FLOOR), max(float(np.trace(m_mat @ m_mat)), _PSD_EIG_FLOOR)
    df_sw = float(np.clip((tr1**2) / tr2, 1.0, float(k_assets)))
    lm_sw = df_sw * (quad_stat / tr1)
    p_val = float(_f_dist.sf(lm_sw / df_sw, dfn=df_sw, dfd=denom_dof))
    return _t.LmHacResult(bool(p_val < alpha_val), p_val, lm_sw, df_sw, beta_hat)


test_lm_hac_structural_break.__dict__["__test__"] = False
