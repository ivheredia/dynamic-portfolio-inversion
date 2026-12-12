"""Sample weighting, Kish-scaled Gaussian priors, PSD factors, and CovBlend QP assembly."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
from numpy.typing import NDArray
from sklearn.covariance import LedoitWolf

from portfolio_inversion.types import (
    VALID_PENALTY_METRICS,
    GaussianLinearPrior,
    PenaltyMetric,
)

_VECTOR_NDIM: Final[int] = 1
_MATRIX_NDIM: Final[int] = 2
_MIN_LW_SAMPLES: Final[int] = 2
_TOTAL_VAR_FLOOR: Final[float] = 1e-30
_LW_FALLBACK_SHRINKAGE: Final[float] = 0.05
_DIAG_PENALTY_FLOOR: Final[float] = 0.02
_COV_BLEND_FLOOR: Final[float] = 1e-4
_KISH_DENOM_FLOOR: Final[float] = 1e-12
_DIAG_MEAN_FLOOR: Final[float] = 1e-12


def _validate_finite_vector(
    arr: NDArray[np.float64],
    expected_len: int,
    *,
    name: str,
) -> NDArray[np.float64]:
    vec = np.asarray(arr, dtype=np.float64)
    if vec.ndim != _VECTOR_NDIM or vec.shape[0] != expected_len:
        raise ValueError(f"{name} must be a 1D array of length {expected_len}.")
    if not np.all(np.isfinite(vec)):
        raise ValueError(f"{name} entries must be finite.")
    return vec


def _validate_positive_vector(
    arr: NDArray[np.float64],
    expected_len: int,
    *,
    name: str,
) -> NDArray[np.float64]:
    vec = _validate_finite_vector(arr, expected_len, name=name)
    if np.any(vec <= 0.0):
        raise ValueError(f"{name} must be strictly positive for all K={expected_len} assets.")
    return vec


def _normalize_sample_weights(
    weights: NDArray[np.float64],
    window_len: int,
    *,
    name: str,
) -> NDArray[np.float64]:
    vec = _validate_finite_vector(weights, window_len, name=name)
    total = float(np.sum(vec))
    if np.any(vec < 0.0) or total <= 0.0:
        raise ValueError(f"{name} must be non-negative with strictly positive sum.")
    return np.asarray(vec / total, dtype=np.float64)


def compute_sample_weights(
    window_len: int,
    halflife_days: float | None = None,
) -> NDArray[np.float64]:
    """Return sum-normalized observation weights (uniform or exponential decay)."""
    if window_len <= 0:
        raise ValueError("window_len must be a positive integer.")
    if halflife_days is None:
        return np.full(window_len, 1.0 / window_len, dtype=np.float64)
    hl = float(halflife_days)
    if not np.isfinite(hl) or hl <= 0.0:
        raise ValueError("halflife_days must be finite and strictly positive when provided.")
    ages = np.arange(window_len - 1, -1, -1, dtype=np.float64)
    raw = np.asarray(0.5 ** (ages / hl), dtype=np.float64)
    return np.asarray(raw / raw.sum(), dtype=np.float64)


def compute_kish_effective_sample_size(
    sample_w: NDArray[np.float64] | None,
    window_len: int,
) -> float:
    """Compute Kish effective sample size ``1 / sum(w_i^2)`` for normalized observation weights."""
    if window_len <= 0:
        raise ValueError("window_len must be a positive integer.")
    if sample_w is None:
        return float(window_len)
    eff_sw = _normalize_sample_weights(sample_w, window_len, name="sample_w")
    denom = max(float(np.sum(eff_sw**2)), _KISH_DENOM_FLOOR)
    return float(1.0 / denom)


def build_gaussian_prior_matrices(
    priors: Sequence[GaussianLinearPrior],
    n_assets: int,
    *,
    w_eff: float,
    return_scale: float = 100.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Assemble quadratic penalty matrices ``(P_prior, q_prior)`` for linear Gaussian priors."""
    k_assets = int(n_assets)
    if k_assets <= 0:
        raise ValueError("n_assets must be positive.")
    if not np.isfinite(w_eff) or float(w_eff) <= 0.0:
        raise ValueError("w_eff must be finite and strictly positive.")
    eff_scale = float(return_scale)
    if not np.isfinite(eff_scale) or eff_scale <= 0.0:
        raise ValueError("return_scale must be finite and strictly positive.")

    p_prior = np.zeros((k_assets, k_assets), dtype=np.float64)
    q_prior = np.zeros(k_assets, dtype=np.float64)
    eff_w = max(float(w_eff), 1.0)
    for prior in priors:
        a_vec = prior.a_vec
        if a_vec.shape[0] != k_assets:
            raise ValueError(f"Prior '{prior.name}' a_vec must have length {k_assets}, got {a_vec.shape[0]}.")
        if prior.weight_mult == 0.0:
            continue
        prec = prior.weight_mult * ((prior.sig_eps * eff_scale) ** 2) / (eff_w * (prior.sigma**2))
        p_prior = p_prior + 2.0 * prec * np.outer(a_vec, a_vec)
        q_prior = q_prior - 2.0 * prec * prior.target * a_vec
    return np.asarray(0.5 * (p_prior + p_prior.T), dtype=np.float64), q_prior


def compute_gaussian_prior_tensions(
    w: NDArray[np.float64],
    priors: Sequence[GaussianLinearPrior],
) -> dict[str, float]:
    """Return signed z-scores ``(a_vec @ w - target) / sigma`` for each Gaussian prior."""
    w_arr = np.asarray(w, dtype=np.float64)
    if w_arr.ndim != _VECTOR_NDIM or w_arr.shape[0] == 0 or not np.all(np.isfinite(w_arr)):
        raise ValueError("w must be a non-empty finite 1D array.")
    out: dict[str, float] = {}
    for prior in priors:
        if prior.a_vec.shape[0] != w_arr.shape[0]:
            raise ValueError(
                f"Prior '{prior.name}' a_vec length {prior.a_vec.shape[0]} != len(w) {w_arr.shape[0]}."
            )
        out[prior.name] = float((float(np.dot(prior.a_vec, w_arr)) - prior.target) / prior.sigma)
    return out


def _validate_finite_square_matrix(
    arr: NDArray[np.float64],
    *,
    name: str,
) -> NDArray[np.float64]:
    mat = np.asarray(arr, dtype=np.float64)
    if mat.ndim != _MATRIX_NDIM or mat.shape[0] == 0 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"{name} must be a non-empty square 2D matrix.")
    if not np.all(np.isfinite(mat)):
        raise ValueError(f"{name} entries must be finite.")
    return mat


def psd_sqrt_factor(
    cov: NDArray[np.float64],
    tol: float = 1e-15,
) -> NDArray[np.float64]:
    """Compute a stable PSD matrix square-root factor ``L`` such that ``||L v||_2^2 == v^T cov_psd v``."""
    cov_arr = _validate_finite_square_matrix(cov, name="cov")
    tol_val = float(tol)
    if not np.isfinite(tol_val) or tol_val < 0.0:
        raise ValueError("tol must be finite and non-negative.")

    cov_sym = 0.5 * (cov_arr + cov_arr.T)
    vals, vecs = np.linalg.eigh(cov_sym)
    keep = vals > tol_val
    if not np.any(keep):
        return np.zeros((1, cov_sym.shape[0]), dtype=np.float64)
    return np.asarray((vecs[:, keep] * np.sqrt(vals[keep])[None, :]).T, dtype=np.float64)


def _resolve_penalty_eta(
    x_win: NDArray[np.float64],
    metric: PenaltyMetric,
    return_scale: float,
) -> float:
    """Resolve shrinkage weight ``eta`` analytically via Ledoit-Wolf with degenerate safeguards."""
    xs = x_win * float(return_scale)
    if xs.shape[0] < _MIN_LW_SAMPLES:
        lw_shrink = _LW_FALLBACK_SHRINKAGE
    else:
        total_var = float(np.sum(np.var(xs, axis=0)))
        if not np.isfinite(total_var) or total_var <= _TOTAL_VAR_FLOOR:
            lw_shrink = _LW_FALLBACK_SHRINKAGE
        else:
            try:
                lw_shrink = float(LedoitWolf(assume_centered=False).fit(xs).shrinkage_)
            except (ValueError, np.linalg.LinAlgError):
                lw_shrink = _LW_FALLBACK_SHRINKAGE
            if not np.isfinite(lw_shrink):
                lw_shrink = _LW_FALLBACK_SHRINKAGE
    floor = _DIAG_PENALTY_FLOOR if metric in ("diag_var", "diag_vol") else _COV_BLEND_FLOOR
    return float(np.clip(lw_shrink, floor, 1.0))


def _resolve_turnover_eta(
    eta: float | None,
    x_win: NDArray[np.float64] | None,
    *,
    metric: PenaltyMetric,
    k_assets: int,
    eff_scale: float,
) -> float:
    if eta is not None:
        eta_val = float(eta)
        if not np.isfinite(eta_val) or not (0.0 <= eta_val <= 1.0):
            raise ValueError("penalty_blend_eta must be finite and lie in [0, 1].")
        return eta_val
    if x_win is None:
        raise ValueError("Pass explicit eta or provide X_win for analytical Ledoit-Wolf shrinkage.")
    x_arr = np.asarray(x_win, dtype=np.float64)
    if x_arr.ndim != _MATRIX_NDIM or x_arr.shape[0] == 0 or x_arr.shape[1] != k_assets:
        raise ValueError(f"X_win must be a non-empty 2D matrix with {k_assets} columns.")
    if not np.all(np.isfinite(x_arr)):
        raise ValueError("X_win entries must be finite.")
    return _resolve_penalty_eta(x_arr, metric, eff_scale)


def build_turnover_penalty_matrix(
    H: NDArray[np.float64],
    metric: PenaltyMetric = "isotropic",
    eta: float | None = None,
    *,
    X_win: NDArray[np.float64] | None = None,
    return_scale: float = 100.0,
) -> NDArray[np.float64]:
    """Build trace-normalized PSD quadratic turnover metric ``M`` from window Hessian ``H``."""
    h_arr = _validate_finite_square_matrix(H, name="H")
    if metric not in VALID_PENALTY_METRICS:
        raise ValueError(f"penalty_metric must be in {VALID_PENALTY_METRICS}.")
    eff_scale = float(return_scale)
    if not np.isfinite(eff_scale) or eff_scale <= 0.0:
        raise ValueError("return_scale must be finite and strictly positive.")

    k_assets = h_arr.shape[0]
    if metric == "isotropic":
        if eta is not None:
            _resolve_turnover_eta(eta, None, metric=metric, k_assets=k_assets, eff_scale=eff_scale)
        return np.eye(k_assets, dtype=np.float64)

    eff_eta = _resolve_turnover_eta(eta, X_win, metric=metric, k_assets=k_assets, eff_scale=eff_scale)
    h_sym = 0.5 * (h_arr + h_arr.T)
    diag_vals = np.maximum(np.diag(h_sym), 0.0)
    diag_mean = max(float(np.mean(diag_vals)), _DIAG_MEAN_FLOOR)
    if metric == "diag_var":
        return np.asarray(np.diag(np.maximum(diag_vals / diag_mean, eff_eta)), dtype=np.float64)
    if metric == "diag_vol":
        return np.asarray(np.diag(np.sqrt(np.maximum(diag_vals / diag_mean, eff_eta))), dtype=np.float64)
    return np.asarray((1.0 - eff_eta) * (h_sym / diag_mean) + eff_eta * np.eye(k_assets, dtype=np.float64), dtype=np.float64)


def _validate_qp_inputs(
    x_win: NDArray[np.float64],
    y_win: NDArray[np.float64],
    *,
    lam_turn: float,
    gamma_prior: float,
    penalty_metric: PenaltyMetric,
    penalty_blend_eta: float | None,
    effective_sample_size: float | None,
    return_scale: float,
    ridge_eps: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    x_arr = np.asarray(x_win, dtype=np.float64)
    if x_arr.ndim != _MATRIX_NDIM or x_arr.shape[0] == 0 or x_arr.shape[1] == 0:
        raise ValueError("X_win must be a non-empty 2D array of shape (W, K).")
    if not np.all(np.isfinite(x_arr)):
        raise ValueError("X_win entries must be finite.")

    y_arr = _validate_finite_vector(y_win, x_arr.shape[0], name="y_win")

    if not np.isfinite(lam_turn) or float(lam_turn) < 0.0:
        raise ValueError("lam_turn must be finite and non-negative.")
    if not np.isfinite(gamma_prior) or float(gamma_prior) < 0.0:
        raise ValueError("gamma_prior must be finite and non-negative.")
    if not np.isfinite(return_scale) or float(return_scale) <= 0.0:
        raise ValueError("return_scale must be finite and strictly positive.")
    if not np.isfinite(ridge_eps) or float(ridge_eps) < 0.0:
        raise ValueError("ridge_eps must be finite and non-negative.")
    if penalty_metric not in VALID_PENALTY_METRICS:
        raise ValueError(f"penalty_metric must be in {VALID_PENALTY_METRICS}.")
    if penalty_blend_eta is not None and (
        not np.isfinite(penalty_blend_eta) or not (0.0 <= float(penalty_blend_eta) <= 1.0)
    ):
        raise ValueError("penalty_blend_eta must be finite and lie in [0, 1].")
    if effective_sample_size is not None and (
        not np.isfinite(effective_sample_size) or float(effective_sample_size) <= 0.0
    ):
        raise ValueError("effective_sample_size must be finite and strictly positive.")
    return x_arr, y_arr


def _build_turnover_regularization(
    x_arr: NDArray[np.float64],
    h_fit: NDArray[np.float64],
    *,
    w_prev: NDArray[np.float64],
    lam_turn: float,
    penalty_metric: PenaltyMetric,
    penalty_blend_eta: float | None,
    pw: NDArray[np.float64] | None,
    td_vec: NDArray[np.float64] | None,
    return_scale: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    w_len = x_arr.shape[0]
    if pw is None:
        h_pen = h_fit
        x_pen = x_arr
    else:
        xs_pen = x_arr * float(return_scale)
        h_pen = (xs_pen * pw[:, None]).T @ xs_pen
        x_pen = x_arr * np.sqrt(w_len * pw)[:, None]

    m_mat = build_turnover_penalty_matrix(
        h_pen,
        metric=penalty_metric,
        eta=penalty_blend_eta,
        X_win=x_pen,
        return_scale=return_scale,
    )
    if td_vec is not None:
        sqrt_td = np.sqrt(td_vec)
        m_mat = (m_mat * sqrt_td[:, None]) * sqrt_td[None, :]
        m_mat = 0.5 * (m_mat + m_mat.T)

    lam_val = float(lam_turn)
    return 2.0 * lam_val * m_mat, -2.0 * lam_val * (m_mat @ w_prev)


def build_qp_matrices(
    X_win: NDArray[np.float64],
    y_win: NDArray[np.float64],
    *,
    sample_w: NDArray[np.float64] | None = None,
    w_prev: NDArray[np.float64] | None = None,
    lam_turn: float = 0.0,
    gamma_prior: float = 0.0,
    w_prior: NDArray[np.float64] | None = None,
    penalty_metric: PenaltyMetric = "isotropic",
    penalty_blend_eta: float | None = None,
    penalty_sample_w: NDArray[np.float64] | None = None,
    turn_diag_weights: NDArray[np.float64] | None = None,
    gaussian_priors: Sequence[GaussianLinearPrior] = (),
    effective_sample_size: float | None = None,
    return_scale: float = 100.0,
    ridge_eps: float = 1e-12,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Assemble percentage-scaled canonical QP matrices ``(P, q)`` for ``0.5 w^T P w + q^T w``."""
    x_arr, y_arr = _validate_qp_inputs(
        X_win,
        y_win,
        lam_turn=lam_turn,
        gamma_prior=gamma_prior,
        penalty_metric=penalty_metric,
        penalty_blend_eta=penalty_blend_eta,
        effective_sample_size=effective_sample_size,
        return_scale=return_scale,
        ridge_eps=ridge_eps,
    )
    w_len, k_assets = x_arr.shape
    sw = (
        compute_sample_weights(w_len)
        if sample_w is None
        else _normalize_sample_weights(sample_w, w_len, name="sample_w")
    )
    wp_prev = None if w_prev is None else _validate_finite_vector(w_prev, k_assets, name="w_prev")
    wp_prior = None if w_prior is None else _validate_finite_vector(w_prior, k_assets, name="w_prior")
    pw = (
        None
        if penalty_sample_w is None
        else _normalize_sample_weights(penalty_sample_w, w_len, name="penalty_sample_w")
    )
    td_vec = (
        None
        if turn_diag_weights is None
        else _validate_positive_vector(turn_diag_weights, k_assets, name="turn_diag_weights")
    )

    xw = x_arr * np.sqrt(sw)[:, None]
    yw = y_arr * np.sqrt(sw)
    scale_sq = float(return_scale) ** 2
    h_fit = scale_sq * (xw.T @ xw)

    p_reg = np.zeros((k_assets, k_assets), dtype=np.float64)
    q_reg = np.zeros(k_assets, dtype=np.float64)

    if float(lam_turn) > 0.0 and wp_prev is not None:
        p_turn, q_turn = _build_turnover_regularization(
            x_arr,
            h_fit,
            w_prev=wp_prev,
            lam_turn=lam_turn,
            penalty_metric=penalty_metric,
            penalty_blend_eta=penalty_blend_eta,
            pw=pw,
            td_vec=td_vec,
            return_scale=return_scale,
        )
        p_reg = p_reg + p_turn
        q_reg = q_reg + q_turn

    if float(gamma_prior) > 0.0:
        eff_prior = np.full(k_assets, 1.0 / k_assets, dtype=np.float64) if wp_prior is None else wp_prior
        p_reg = p_reg + 2.0 * float(gamma_prior) * np.eye(k_assets, dtype=np.float64)
        q_reg = q_reg - 2.0 * float(gamma_prior) * eff_prior

    if gaussian_priors:
        w_eff = (
            float(effective_sample_size)
            if effective_sample_size is not None
            else compute_kish_effective_sample_size(sw, w_len)
        )
        p_gp, q_gp = build_gaussian_prior_matrices(
            gaussian_priors,
            k_assets,
            w_eff=w_eff,
            return_scale=return_scale,
        )
        p_reg = p_reg + p_gp
        q_reg = q_reg + q_gp

    p_mat = 2.0 * h_fit + p_reg
    q_vec = -2.0 * scale_sq * (xw.T @ yw) + q_reg
    p_mat = 0.5 * (p_mat + p_mat.T) + float(ridge_eps) * np.eye(k_assets, dtype=np.float64)
    return np.asarray(p_mat, dtype=np.float64), np.asarray(q_vec, dtype=np.float64)
