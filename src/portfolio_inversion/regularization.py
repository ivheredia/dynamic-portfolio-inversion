"""Sample weighting, Kish-scaled Gaussian priors, PSD factors, and CovBlend QP assembly."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
from sklearn.covariance import LedoitWolf

from portfolio_inversion import types as _t

_MIN_LW_SAMPLES: Final[int] = 2
_TOTAL_VAR_FLOOR: Final[float] = 1e-30
_LW_FALLBACK_SHRINKAGE: Final[float] = 0.05
_DIAG_PENALTY_FLOOR: Final[float] = 0.02
_COV_BLEND_FLOOR: Final[float] = 1e-4
_NUMERIC_FLOOR: Final[float] = 1e-12


def _normalize_sample_weights(weights: _t.FloatArray, window_len: int, name: str = "sample_w") -> _t.FloatArray:
    vec = _t._require_vector(weights, name, window_len)
    with np.errstate(over="ignore"):
        total = float(np.sum(vec))
    if np.any(vec < 0.0) or not np.isfinite(total) or total <= 0.0:
        raise ValueError(f"{name} must be non-negative with finite strictly positive sum.")
    return np.asarray(vec / total, dtype=np.float64)


def compute_sample_weights(window_len: int, halflife_days: float | None = None) -> _t.FloatArray:
    """Return sum-normalized observation weights (uniform or exponential decay)."""
    w_len = _t._require_int(window_len, "window_len", 1)
    if halflife_days is None:
        return np.full(w_len, 1.0 / w_len, dtype=np.float64)
    hl = _t._require_scalar(halflife_days, "halflife_days", 0.0, strict=True)
    raw = np.asarray(0.5 ** (np.arange(w_len - 1, -1, -1, dtype=np.float64) / hl), dtype=np.float64)
    return np.asarray(raw / raw.sum(), dtype=np.float64)


def compute_kish_effective_sample_size(sample_w: _t.FloatArray | None, window_len: int) -> float:
    """Compute Kish effective sample size ``1 / sum(w_i^2)`` for normalized observation weights."""
    w_len = _t._require_int(window_len, "window_len", 1)
    if sample_w is None:
        return float(w_len)
    return float(1.0 / max(float(np.sum(_normalize_sample_weights(sample_w, w_len) ** 2)), _NUMERIC_FLOOR))


def build_gaussian_prior_matrices(
    priors: Sequence[_t.GaussianLinearPrior],
    n_assets: int,
    *,
    w_eff: float,
    default_sig_eps: float | None = None,
    return_scale: float = 100.0,
) -> tuple[_t.FloatArray, _t.FloatArray]:
    """Assemble quadratic penalty matrices ``(P_prior, q_prior)`` for linear Gaussian priors."""
    k = _t._require_int(n_assets, "n_assets", 1)
    eff_w = max(_t._require_scalar(w_eff, "w_eff", 0.0, strict=True), 1.0)
    def_sig = _t._opt_scalar(default_sig_eps, "default_sig_eps", 0.0, strict=True)
    scale = _t._require_scalar(return_scale, "return_scale", 0.0, strict=True)
    p_prior = np.zeros((k, k), dtype=np.float64)
    q_prior = np.zeros(k, dtype=np.float64)
    for prior in priors:
        if prior.a_vec.shape[0] != k:
            raise ValueError(f"Prior '{prior.name}' a_vec must have length {k}, got {prior.a_vec.shape[0]}.")
        eff_sig = prior.sig_eps if prior.sig_eps is not None else def_sig
        if eff_sig is None:
            raise ValueError(
                f"Prior '{prior.name}' has sig_eps=None; provide default_sig_eps or resolve via invert_window/invert_rolling."
            )
        if prior.weight_mult > 0.0:
            prec = prior.weight_mult * ((eff_sig * scale) ** 2) / (eff_w * (prior.sigma**2))
            p_prior = p_prior + 2.0 * prec * np.outer(prior.a_vec, prior.a_vec)
            q_prior = q_prior - 2.0 * prec * prior.target * prior.a_vec
    return np.asarray(0.5 * (p_prior + p_prior.T), dtype=np.float64), q_prior


def compute_gaussian_prior_tensions(w: _t.FloatArray, priors: Sequence[_t.GaussianLinearPrior]) -> dict[str, float]:
    """Return signed z-scores ``(a_vec @ w - target) / sigma`` for each Gaussian prior."""
    w_arr = _t._require_vector(w, "w")
    for prior in priors:
        if prior.a_vec.shape[0] != w_arr.shape[0]:
            raise ValueError(f"Prior '{prior.name}' a_vec length {prior.a_vec.shape[0]} != len(w) {w_arr.shape[0]}.")
    return {p.name: float((float(np.dot(p.a_vec, w_arr)) - p.target) / p.sigma) for p in priors}


def psd_sqrt_factor(cov: _t.FloatArray, tol: float = 1e-15) -> _t.FloatArray:
    """Compute a stable PSD matrix square-root factor ``L`` such that ``||L v||_2^2 == v^T cov_psd v``."""
    cov_arr = _t._require_matrix(cov, "cov", square=True)
    vals, vecs = np.linalg.eigh(0.5 * (cov_arr + cov_arr.T))
    keep = vals > _t._require_scalar(tol, "tol", 0.0)
    if not np.any(keep):
        return np.zeros((1, cov_arr.shape[0]), dtype=np.float64)
    return np.asarray((vecs[:, keep] * np.sqrt(vals[keep])[None, :]).T, dtype=np.float64)


def _resolve_penalty_eta(
    eta: float | None, x_win: _t.FloatArray | None, *, metric: _t.PenaltyMetric, k_assets: int, scale: float
) -> float:
    if eta is not None:
        return _t._require_scalar(eta, "penalty_blend_eta", 0.0, 1.0)
    if x_win is None:
        raise ValueError("Pass explicit eta or provide X_win for analytical Ledoit-Wolf shrinkage.")
    xs = _t._require_matrix(x_win, "X_win", cols=k_assets) * scale
    lw_shrink = _LW_FALLBACK_SHRINKAGE
    if xs.shape[0] >= _MIN_LW_SAMPLES and float(np.sum(np.var(xs, axis=0))) > _TOTAL_VAR_FLOOR:
        try:
            cand = float(LedoitWolf(assume_centered=False).fit(xs).shrinkage_)
            lw_shrink = cand if np.isfinite(cand) else _LW_FALLBACK_SHRINKAGE
        except (ValueError, np.linalg.LinAlgError):
            lw_shrink = _LW_FALLBACK_SHRINKAGE
    floor = _DIAG_PENALTY_FLOOR if metric in ("diag_var", "diag_vol") else _COV_BLEND_FLOOR
    return float(np.clip(lw_shrink, floor, 1.0))


def build_turnover_penalty_matrix(
    H: _t.FloatArray,
    metric: _t.PenaltyMetric = "isotropic",
    eta: float | None = None,
    *,
    X_win: _t.FloatArray | None = None,
    return_scale: float = 100.0,
) -> _t.FloatArray:
    """Build trace-normalized PSD quadratic turnover metric ``M`` from window Hessian ``H``."""
    h_arr = _t._require_matrix(H, "H", square=True)
    if metric not in _t.VALID_PENALTY_METRICS:
        raise ValueError(f"penalty_metric must be in {_t.VALID_PENALTY_METRICS}.")
    scale = _t._require_scalar(return_scale, "return_scale", 0.0, strict=True)
    k_assets = h_arr.shape[0]
    if metric == "isotropic":
        if eta is not None:
            _t._require_scalar(eta, "penalty_blend_eta", 0.0, 1.0)
        return np.eye(k_assets, dtype=np.float64)
    eff_eta = _resolve_penalty_eta(eta, X_win, metric=metric, k_assets=k_assets, scale=scale)
    h_sym = 0.5 * (h_arr + h_arr.T)
    diag_vals = np.maximum(np.diag(h_sym), 0.0)
    diag_mean = max(float(np.mean(diag_vals)), _NUMERIC_FLOOR)
    if metric == "diag_var":
        return np.asarray(np.diag(np.maximum(diag_vals / diag_mean, eff_eta)), dtype=np.float64)
    if metric == "diag_vol":
        return np.asarray(np.diag(np.sqrt(np.maximum(diag_vals / diag_mean, eff_eta))), dtype=np.float64)
    return np.asarray((1.0 - eff_eta) * (h_sym / diag_mean) + eff_eta * np.eye(k_assets), dtype=np.float64)


def _assemble_regularization_terms(
    x_arr: _t.FloatArray,
    h_fit: _t.FloatArray,
    *,
    sample_w: _t.FloatArray,
    w_prev: _t.FloatArray | None = None,
    lam_turn: float = 0.0,
    gamma_prior: float = 0.0,
    w_prior: _t.FloatArray | None = None,
    penalty_metric: _t.PenaltyMetric = "isotropic",
    penalty_blend_eta: float | None = None,
    penalty_sample_w: _t.FloatArray | None = None,
    turn_diag_weights: _t.FloatArray | None = None,
    gaussian_priors: Sequence[_t.GaussianLinearPrior] = (),
    default_sig_eps: float | None = None,
    effective_sample_size: float | None = None,
    return_scale: float = 100.0,
) -> tuple[_t.FloatArray, _t.FloatArray]:
    """Assemble quadratic regularization matrices ``(P_reg, q_reg)`` shared across L2 and Huber solvers."""
    lam, gam = _t._require_scalar(lam_turn, "lam_turn", 0.0), _t._require_scalar(gamma_prior, "gamma_prior", 0.0)
    scale = _t._require_scalar(return_scale, "return_scale", 0.0, strict=True)
    def_sig = _t._opt_scalar(default_sig_eps, "default_sig_eps", 0.0, strict=True)
    if penalty_metric not in _t.VALID_PENALTY_METRICS:
        raise ValueError(f"penalty_metric must be in {_t.VALID_PENALTY_METRICS}.")
    if penalty_blend_eta is not None:
        _t._require_scalar(penalty_blend_eta, "penalty_blend_eta", 0.0, 1.0)
    if effective_sample_size is not None:
        _t._require_scalar(effective_sample_size, "effective_sample_size", 0.0, strict=True)
    w_len, k = x_arr.shape
    wp_prev = None if w_prev is None else _t._require_vector(w_prev, "w_prev", k)
    wp_prior = None if w_prior is None else _t._require_vector(w_prior, "w_prior", k)
    pw = None if penalty_sample_w is None else _normalize_sample_weights(penalty_sample_w, w_len, "penalty_sample_w")
    td_vec = (
        None if turn_diag_weights is None else _t._require_vector(turn_diag_weights, "turn_diag_weights", k, pos=True)
    )
    p_reg = np.zeros((k, k), dtype=np.float64)
    q_reg = np.zeros(k, dtype=np.float64)
    if lam > 0.0 and wp_prev is not None:
        xs_pen = x_arr * scale
        h_pen = h_fit if pw is None else (xs_pen * pw[:, None]).T @ xs_pen
        x_pen = x_arr if pw is None else x_arr * np.sqrt(w_len * pw)[:, None]
        m_mat = build_turnover_penalty_matrix(h_pen, penalty_metric, penalty_blend_eta, X_win=x_pen, return_scale=scale)
        if td_vec is not None:
            s_td = np.sqrt(td_vec)
            scaled = (m_mat * s_td[:, None]) * s_td[None, :]
            m_mat = 0.5 * (scaled + scaled.T)
        p_reg = p_reg + 2.0 * lam * m_mat
        q_reg = q_reg - 2.0 * lam * (m_mat @ wp_prev)
    if gam > 0.0:
        eff_prior = np.full(k, 1.0 / k, dtype=np.float64) if wp_prior is None else wp_prior
        p_reg, q_reg = p_reg + 2.0 * gam * np.eye(k), q_reg - 2.0 * gam * eff_prior
    if gaussian_priors:
        kish_w = compute_kish_effective_sample_size(sample_w, w_len)
        w_eff = kish_w if effective_sample_size is None else float(effective_sample_size)
        p_gp, q_gp = build_gaussian_prior_matrices(
            gaussian_priors,
            k,
            w_eff=w_eff,
            default_sig_eps=def_sig,
            return_scale=scale,
        )
        p_reg, q_reg = p_reg + p_gp, q_reg + q_gp
    return p_reg, q_reg


def build_qp_matrices(
    X_win: _t.FloatArray,
    y_win: _t.FloatArray,
    *,
    sample_w: _t.FloatArray | None = None,
    w_prev: _t.FloatArray | None = None,
    lam_turn: float = 0.0,
    gamma_prior: float = 0.0,
    w_prior: _t.FloatArray | None = None,
    penalty_metric: _t.PenaltyMetric = "isotropic",
    penalty_blend_eta: float | None = None,
    penalty_sample_w: _t.FloatArray | None = None,
    turn_diag_weights: _t.FloatArray | None = None,
    gaussian_priors: Sequence[_t.GaussianLinearPrior] = (),
    default_sig_eps: float | None = None,
    effective_sample_size: float | None = None,
    return_scale: float = 100.0,
    ridge_eps: float = 1e-12,
) -> tuple[_t.FloatArray, _t.FloatArray]:
    """Assemble percentage-scaled canonical QP matrices ``(P, q)`` for ``0.5 w^T P w + q^T w``."""
    x_arr = _t._require_matrix(X_win, "X_win")
    w_len, k_assets = x_arr.shape
    y_arr = _t._require_vector(y_win, "y_win", w_len)
    ridge_val = _t._require_scalar(ridge_eps, "ridge_eps", 0.0)
    scale = _t._require_scalar(return_scale, "return_scale", 0.0, strict=True)
    sw = compute_sample_weights(w_len) if sample_w is None else _normalize_sample_weights(sample_w, w_len, "sample_w")
    sqrt_sw = np.sqrt(sw)
    xw = x_arr * sqrt_sw[:, None]
    yw = y_arr * sqrt_sw
    scale_sq = scale**2
    h_fit = scale_sq * (xw.T @ xw)
    p_reg, q_reg = _assemble_regularization_terms(
        x_arr,
        h_fit,
        sample_w=sw,
        w_prev=w_prev,
        lam_turn=lam_turn,
        gamma_prior=gamma_prior,
        w_prior=w_prior,
        penalty_metric=penalty_metric,
        penalty_blend_eta=penalty_blend_eta,
        penalty_sample_w=penalty_sample_w,
        turn_diag_weights=turn_diag_weights,
        gaussian_priors=gaussian_priors,
        default_sig_eps=default_sig_eps,
        effective_sample_size=effective_sample_size,
        return_scale=scale,
    )
    p_mat = 2.0 * h_fit + p_reg
    p_sym = 0.5 * (p_mat + p_mat.T) + ridge_val * np.eye(k_assets, dtype=np.float64)
    q_vec = -2.0 * scale_sq * (xw.T @ yw) + q_reg
    return np.asarray(p_sym, dtype=np.float64), np.asarray(q_vec, dtype=np.float64)
