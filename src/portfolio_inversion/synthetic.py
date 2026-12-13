"""Non-circular multi-factor synthetic fund generator and weight-recovery metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from portfolio_inversion import types as _t

_F6: Final[tuple[str, ...]] = ("short_rate", "govt_mid", "govt_long", "linker_long", "corp_credit", "global_equity")
_NAMES_7: Final[tuple[str, ...]] = (*_F6, "fx_forward_overlay")
_N_FUNDED, _N_FACTORS, _N_BASIS, _EQUITY_COL, _OVERLAY_COL = 6, 5, 3, 5, 6
_STALE_COLS: Final[tuple[int, int, int]] = (2, 3, 4)
_MIN_PERIODS, _MIN_DAYS, _MIN_EQ_CAP, _MIN_DF = 2, 2, 0.10, 2.0
_BPS_SCALE, _PCT_SCALE, _GROSS_FLOOR, _RET_FLOOR, _STD_FLOOR = 1e-4, 100.0, 1e-6, -0.25, 1e-8
_F_VOLS: Final[_t.FloatArray] = np.array([0.0042, 0.0022, 0.0018, 0.0105, 0.0060], dtype=np.float64)
_L_TOP = (0.04, -0.02, 0, 0, 0, 0.75, -0.38, 0, 0, 0, 1.35, 0.32, 0, 0, 0, 1.15, 0.22, 0.38, 0.02, 0)
_L_BOT = (0.90, 0.08, 0.85, 0.10, 0, -0.10, 0.05, 0.20, 1.00, 0.10, 0.05, 0, 0.15, -0.20, 1.00)
_LOADINGS: Final[_t.FloatArray] = np.array((*_L_TOP, *_L_BOT), dtype=np.float64).reshape(len(_NAMES_7), _N_FACTORS)
_SPEC_VOLS: Final[_t.FloatArray] = np.array([0.00016, 0.00050, 0.00060, 0.00070, 0.00075, 0.00180, 0.00120])
_DAILY_DRIFT: Final[_t.FloatArray] = np.array([0.00016, 0.00020, 0.00024, 0.00023, 0.00026, 0.00038, 0.00004])
_BASE_PRE, _BASE_POST = np.array([0.14, 0.22, 0.22, 0.14, 0.10, 0.18]), np.array([0.16, 0.21, 0.16, 0.14, 0.10, 0.23])
_CYC_AMP: Final[_t.FloatArray] = np.array([-0.018, 0.015, 0.018, -0.012, 0.010, -0.014])
_CYC_FREQ: Final[_t.FloatArray] = np.array([0.28, 0.24, 0.22, 0.20, 0.31, 0.25])
_CYC_PHASE: Final[_t.FloatArray] = np.array([0.0, 0.5 * np.pi, 0.4, 0.5 * np.pi, 0.0, 0.0])
_ri, _rs, _os, _iv = _t._require_int, _t._require_scalar, _t._opt_scalar, _t._require_int_vector
_rb, _rm, _ro = _t._require_bool, _t._require_matrix, _t._as_readonly


@dataclass(frozen=True, slots=True)
class SyntheticMarketConfig:
    """Parametric configuration for non-circular collinear fixed-income and multi-asset benchmarks."""

    n_periods: int = 48
    warmup_periods: int = 12
    days_per_period: int = 21
    regime_shift_period: int = 26
    include_unfunded_overlay: bool = True
    max_equity_weight: float = 0.45
    max_overlay_weight: float = 0.15
    stale_fraction: float = 0.30
    student_df: float | None = 5.0
    idiosyncratic_noise_bps: float = 8.0
    basis_tracking_noise_bps: float = 4.0
    outlier_prob: float = 0.015
    outlier_scale_bps: float = 65.0
    seed: int = 2026

    def __post_init__(self) -> None:
        n_p, w_p = _ri(self.n_periods, "n_periods", _MIN_PERIODS), _ri(self.warmup_periods, "warmup_periods", 0)
        r_p = _ri(self.regime_shift_period, "regime_shift_period", 0)
        d_p, sd = _ri(self.days_per_period, "days_per_period", _MIN_DAYS), _ri(self.seed, "seed", 0)
        if w_p >= n_p or r_p >= n_p:
            bad = "warmup_periods" if w_p >= n_p else "regime_shift_period"
            raise ValueError(f"{bad} must be < n_periods ({n_p}).")
        ints = (("n_periods", n_p), ("warmup_periods", w_p), ("days_per_period", d_p), ("regime_shift_period", r_p))
        for fld, iv in (*ints, ("seed", sd)):
            _t._set(self, fld, iv)
        _t._set(self, "include_unfunded_overlay", _rb(self.include_unfunded_overlay, "include_unfunded_overlay"))
        _t._set(self, "student_df", _os(self.student_df, "student_df", _MIN_DF, strict=True))
        for fld in ("max_overlay_weight", "stale_fraction", "outlier_prob"):
            _t._set(self, fld, _rs(getattr(self, fld), fld, 0.0, 1.0))
        _t._set(self, "max_equity_weight", _rs(self.max_equity_weight, "max_equity_weight", _MIN_EQ_CAP, 1.0))
        for fld in ("idiosyncratic_noise_bps", "basis_tracking_noise_bps", "outlier_scale_bps"):
            _t._set(self, fld, _rs(getattr(self, fld), fld, 0.0))


@dataclass(frozen=True, slots=True)
class SyntheticFundDataset:
    """Simulated multi-period fund returns, drifted daily holdings, and structural constraints."""

    config: SyntheticMarketConfig
    asset_names: tuple[str, ...]
    funded_mask: NDArray[np.bool_]
    X_daily: _t.FloatArray
    y_daily: _t.FloatArray
    w_target_periods: _t.FloatArray
    w_true_periods: _t.FloatArray
    w_true_daily: _t.FloatArray
    period_starts: _t.IntArray
    period_ends: _t.IntArray
    eval_start_period: int
    regime_shift_period: int
    true_covariance: _t.FloatArray
    condition_number: float
    constraints: _t.LinearConstraints


@dataclass(frozen=True, slots=True)
class WeightRecoveryMetrics:
    """Weight estimation accuracy and L1 turnover recovery summary in percentage points."""

    mae_pp: float
    rmse_pp: float
    max_abs_error_pp: float
    estimated_turnover_pp: float
    true_turnover_pp: float

    def __post_init__(self) -> None:
        for fld in WeightRecoveryMetrics.__slots__:
            _t._set(self, fld, _rs(getattr(self, fld), fld, 0.0))


def _shocks(rng: np.random.Generator, shape: tuple[int, ...], df: float | None) -> _t.FloatArray:
    z = rng.standard_normal(size=shape) if df is None else rng.standard_t(df, size=shape) * np.sqrt((df - _MIN_DF) / df)
    return np.asarray(z, dtype=np.float64)


def _structural_constraints(funded_mask: NDArray[np.bool_], eq_cap: float, ov_cap: float) -> _t.LinearConstraints:
    k, eye_k = int(funded_mask.shape[0]), np.eye(int(funded_mask.shape[0]), dtype=np.float64)
    lo_neg = np.array([0.0] * _N_FUNDED + ([ov_cap] if k > _N_FUNDED else []), dtype=np.float64)
    hi_pos = np.array([1.0, 1.0, 1.0, 1.0, 1.0, eq_cap] + ([ov_cap] if k > _N_FUNDED else []), dtype=np.float64)
    a_eq = funded_mask.astype(np.float64)[None, :]
    return _t.LinearConstraints(a_eq, np.array([1.0]), np.vstack([-eye_k, eye_k]), np.concatenate([lo_neg, hi_pos]))


def _simulate_targets_and_drift(
    cfg: SyntheticMarketConfig, x_daily: _t.FloatArray, funded_mask: NDArray[np.bool_], rng: np.random.Generator
) -> tuple[_t.FloatArray, _t.FloatArray, _t.FloatArray, _t.IntArray, _t.IntArray]:
    m_cnt, k, dpp = cfg.n_periods, int(funded_mask.shape[0]), cfg.days_per_period
    eq_lim, ov_sc, ov_lim = 0.80 * cfg.max_equity_weight, cfg.max_overlay_weight / 0.15, 0.80 * cfg.max_overlay_weight
    w_target = np.zeros((m_cnt, k), dtype=np.float64)
    for m in range(m_cnt):
        base = _BASE_PRE if m < cfg.regime_shift_period else _BASE_POST
        cyc = _CYC_AMP * np.sin(_CYC_FREQ * m + _CYC_PHASE) + rng.normal(0.0, 0.0025, size=_N_FUNDED)
        rw = np.clip(base + cyc, 0.02, 0.85)
        rw = rw / float(np.sum(rw))
        if rw[_EQUITY_COL] > eq_lim:
            rw[:_EQUITY_COL] *= (1.0 - eq_lim) / float(np.sum(rw[:_EQUITY_COL]))
            rw[_EQUITY_COL] = eq_lim
        w_target[m, :_N_FUNDED] = rw
        if k > _N_FUNDED:
            ov_mu = ((0.025 if m < cfg.regime_shift_period else -0.020) + 0.012 * np.cos(0.30 * m)) * ov_sc
            w_target[m, _OVERLAY_COL] = float(np.clip(ov_mu + float(rng.normal(0.0, 0.002 * ov_sc)), -ov_lim, ov_lim))
    p_starts = _iv(np.arange(m_cnt, dtype=np.int64) * dpp, "period_starts", min_value=0)
    p_ends = _iv(np.arange(1, m_cnt + 1, dtype=np.int64) * dpp, "period_ends", min_value=1)
    w_daily, w_close = np.zeros((m_cnt * dpp, k), dtype=np.float64), np.zeros((m_cnt, k), dtype=np.float64)
    for m in range(m_cnt):
        w_cur = w_target[m].copy()
        for t in range(int(p_starts[m]), int(p_ends[m])):
            w_daily[t] = w_cur
            gross = np.maximum(1.0 + x_daily[t, funded_mask], _GROSS_FLOOR)
            w_cur = w_cur.copy()
            w_cur[funded_mask] = (w_cur[funded_mask] * gross) / float(np.sum(w_cur[funded_mask] * gross))
        w_close[m] = w_cur
    return w_target, w_close, w_daily, p_starts, p_ends


def generate_synthetic_fund(config: SyntheticMarketConfig | None = None) -> SyntheticFundDataset:
    """Generate a non-circular multi-period synthetic fund benchmark with drift and T+1 stale pricing."""
    if not isinstance(cfg := (SyntheticMarketConfig() if config is None else config), SyntheticMarketConfig):
        raise ValueError("config must be a SyntheticMarketConfig instance or None.")
    k = len(_NAMES_7) if cfg.include_unfunded_overlay else _N_FUNDED
    (funded_mask := np.array([idx < _N_FUNDED for idx in range(k)], dtype=np.bool_)).setflags(write=False)
    load_k, spec_k, drift_k = _LOADINGS[:k], _SPEC_VOLS[:k], _DAILY_DRIFT[:k]
    cov = np.asarray((load_k * (_F_VOLS**2)) @ load_k.T + np.diag(spec_k**2), dtype=np.float64)
    rng, t_obs = np.random.default_rng(cfg.seed), cfg.n_periods * cfg.days_per_period
    z_f, z_e = _shocks(rng, (t_obs, _N_FACTORS), cfg.student_df), _shocks(rng, (t_obs, k), cfg.student_df)
    x_daily = np.maximum(drift_k[None, :] + (z_f * _F_VOLS[None, :]) @ load_k.T + z_e * spec_k[None, :], _RET_FLOOR)
    w_target, w_close, w_daily, p_starts, p_ends = _simulate_targets_and_drift(cfg, x_daily, funded_mask, rng)
    x_eff, x_lag = x_daily.copy(), np.vstack([np.zeros((1, len(_STALE_COLS))), x_daily[:-1, _STALE_COLS]])
    x_eff[:, _STALE_COLS] = (1.0 - cfg.stale_fraction) * x_daily[:, _STALE_COLS] + cfg.stale_fraction * x_lag
    f_std = z_f[:, :_N_BASIS] / np.maximum(np.std(z_f[:, :_N_BASIS], axis=0, keepdims=True), _STD_FLOOR)
    b_sig, bounds = (
        (cfg.basis_tracking_noise_bps * _BPS_SCALE) / float(np.sqrt(_N_BASIS)),
        zip(p_starts, p_ends, strict=True),
    )
    b_parts = [f_std[int(s) : int(e)] @ rng.normal(0.0, b_sig, size=_N_BASIS) for s, e in bounds]
    idio = _shocks(rng, (t_obs,), cfg.student_df) * (cfg.idiosyncratic_noise_bps * _BPS_SCALE)
    j_hit, j_sgn = rng.random(size=t_obs) < cfg.outlier_prob, rng.choice(np.array([-1.0, 1.0]), size=t_obs)
    jumps = j_hit * j_sgn * rng.uniform(0.9, 1.4, size=t_obs) * (cfg.outlier_scale_bps * _BPS_SCALE)
    y_daily = np.asarray(np.sum(w_daily * x_eff, axis=1) + np.concatenate(b_parts) + idio + jumps, dtype=np.float64)
    cons = _structural_constraints(funded_mask, cfg.max_equity_weight, cfg.max_overlay_weight)
    arrs = (_ro(x_daily), _ro(y_daily), _ro(w_target), _ro(w_close), _ro(w_daily), p_starts, p_ends)
    tail = (cfg.warmup_periods, cfg.regime_shift_period, _ro(cov), float(np.linalg.cond(cov)), cons)
    return SyntheticFundDataset(cfg, _NAMES_7[:k], funded_mask, *arrs, *tail)


def evaluate_weight_recovery(estimated_weights: _t.FloatArray, true_weights: _t.FloatArray) -> WeightRecoveryMetrics:
    """Compute MAE, RMSE, max absolute error, and L1 turnover recovery in percentage points."""
    est, tru = _rm(estimated_weights, "estimated_weights"), _rm(true_weights, "true_weights")
    if est.shape != tru.shape:
        raise ValueError(f"estimated_weights shape {est.shape} must match true_weights shape {tru.shape}.")
    err = (est - tru) * _PCT_SCALE
    est_t = float(np.mean(np.sum(np.abs(np.diff(est, axis=0)), axis=1)) * _PCT_SCALE) if len(est) > 1 else 0.0
    tru_t = float(np.mean(np.sum(np.abs(np.diff(tru, axis=0)), axis=1)) * _PCT_SCALE) if len(tru) > 1 else 0.0
    mae, rmse, mx = float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err**2))), float(np.max(np.abs(err)))
    return WeightRecoveryMetrics(mae, rmse, mx, est_t, tru_t)
