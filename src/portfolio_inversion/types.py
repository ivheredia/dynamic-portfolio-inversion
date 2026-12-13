"""Immutable mathematical data structures and boundary validators for convex weight inversion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
PenaltyMetric = Literal["isotropic", "diag_var", "diag_vol", "cov_blend"]
QpSolverName = Literal["clarabel", "scipy_slsqp", "osqp", "cvxopt"]
WindowLossName = Literal["l2", "huber"]
VALID_PENALTY_METRICS: Final[tuple[PenaltyMetric, ...]] = ("isotropic", "diag_var", "diag_vol", "cov_blend")
VALID_QP_SOLVERS: Final[tuple[QpSolverName, ...]] = ("clarabel", "scipy_slsqp", "osqp", "cvxopt")
_VEC: Final[int] = 1
_MAT: Final[int] = 2
_REAL_KINDS: Final[tuple[str, ...]] = ("f", "i", "u")


def _require_text(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value


def _require_int(value: int, name: str, min_value: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or int(value) < min_value:
        raise ValueError(f"{name} must be an integer >= {min_value}.")
    return int(value)


def _require_scalar(
    value: float, name: str, low: float | None = None, high: float | None = None, *, strict: bool = False
) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real finite number.")
    scalar = float(value)
    low_bad = low is not None and (scalar <= low if strict else scalar < low)
    if not np.isfinite(scalar) or low_bad or (high is not None and scalar > high):
        raise ValueError(f"{name} must be finite and within valid domain bounds.")
    return scalar


def _to_f64(arr: FloatArray, name: str, ndim: int, *, copy: bool = False) -> FloatArray:
    raw = np.asarray(arr)
    if raw.dtype.kind not in _REAL_KINDS:
        raise ValueError(f"{name} must have a real numeric dtype, got {raw.dtype}.")
    out = np.array(raw, dtype=np.float64, copy=True) if copy else np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(out)) or out.ndim != ndim:
        raise ValueError(f"{name} must be finite ({'2D matrices' if ndim == _MAT else '1D vectors'}).")
    return out


def _require_vector(
    arr: FloatArray, name: str, length: int | None = None, *, pos: bool = False, copy: bool = False
) -> FloatArray:
    vec = _to_f64(arr, name, _VEC, copy=copy)
    if vec.shape[0] == 0 or (length is not None and vec.shape[0] != length) or (pos and np.any(vec <= 0.0)):
        raise ValueError(f"{name} must be a non-empty positive 1D array of length {length}.")
    return vec


def _require_matrix(
    arr: FloatArray, name: str, *, square: bool = False, cols: int | None = None, copy: bool = False
) -> FloatArray:
    mat = _to_f64(arr, name, _MAT, copy=copy)
    if 0 in mat.shape or (square and mat.shape[0] != mat.shape[1]) or (cols is not None and mat.shape[1] != cols):
        raise ValueError(f"{name} must be a non-empty valid square or {cols}-column 2D matrix.")
    return mat


@dataclass(frozen=True, slots=True)
class LinearConstraints:
    """Linear equality ``A_eq @ w == b_eq`` and inequality ``G_ineq @ w <= h_ineq`` constraints."""

    A_eq: FloatArray
    b_eq: FloatArray
    G_ineq: FloatArray
    h_ineq: FloatArray

    def __post_init__(self) -> None:
        a_eq, g_in = (_to_f64(m, n, _MAT, copy=True) for m, n in ((self.A_eq, "A_eq"), (self.G_ineq, "G_ineq")))
        b_eq, h_in = (_to_f64(v, n, _VEC, copy=True) for v, n in ((self.b_eq, "b_eq"), (self.h_ineq, "h_ineq")))
        if (len(a_eq), len(g_in)) != (len(b_eq), len(h_in)) or a_eq.shape[1] != g_in.shape[1] or a_eq.shape[1] < 1:
            raise ValueError("A_eq row count, G_ineq row count, and positive column count K >= 1 must match.")
        for attr, arr in (("A_eq", a_eq), ("b_eq", b_eq), ("G_ineq", g_in), ("h_ineq", h_in)):
            object.__setattr__(self, attr, arr)

    @property
    def n_assets(self) -> int:
        """Number of decision weight variables ``K``."""
        return int(self.A_eq.shape[1])

    def max_violation(self, w: FloatArray) -> float:
        """Return worst-case primal violation across equalities and inequalities."""
        wv = _require_vector(w, "w", self.n_assets)
        eq_err = float(np.max(np.abs(self.A_eq @ wv - self.b_eq))) if len(self.b_eq) else 0.0
        return max(eq_err, float(np.max(np.maximum(0.0, self.G_ineq @ wv - self.h_ineq))) if len(self.h_ineq) else 0.0)


@dataclass(frozen=True, slots=True)
class GaussianLinearPrior:
    """Soft Bayesian Gaussian linear prior ``a_vec @ w ~ N(target, sigma^2)``."""

    name: str
    a_vec: FloatArray
    target: float
    sigma: float
    sig_eps: float
    weight_mult: float = 1.0

    def __post_init__(self) -> None:
        _require_text(self.name, "name")
        object.__setattr__(self, "a_vec", _require_vector(self.a_vec, "a_vec", copy=True))
        object.__setattr__(self, "target", _require_scalar(self.target, "target"))
        for field in ("sigma", "sig_eps"):
            object.__setattr__(self, field, _require_scalar(getattr(self, field), field, 0.0, strict=True))
        object.__setattr__(self, "weight_mult", _require_scalar(self.weight_mult, "weight_mult", 0.0))


@dataclass(frozen=True, slots=True)
class ConicRiskConstraint:
    """Ellipsoidal second-order cone risk bound ``||L_factor @ (w - w_center)||_2 <= sigma_cap [+ s]``."""

    L_factor: FloatArray
    sigma_cap: float
    w_center: FloatArray | None = None
    soft_slack_penalty: float | None = None
    name: str = "socp_risk"

    def __post_init__(self) -> None:
        _require_text(self.name, "name")
        l_mat = _require_matrix(self.L_factor, "L_factor", copy=True)
        object.__setattr__(self, "L_factor", l_mat)
        object.__setattr__(self, "sigma_cap", _require_scalar(self.sigma_cap, "sigma_cap", 0.0, strict=True))
        if self.w_center is not None:
            object.__setattr__(self, "w_center", _require_vector(self.w_center, "w_center", l_mat.shape[1], copy=True))
        if self.soft_slack_penalty is not None:
            sp = _require_scalar(self.soft_slack_penalty, "soft_slack_penalty", 0.0, strict=True)
            object.__setattr__(self, "soft_slack_penalty", sp)

    def risk_value(self, w: FloatArray) -> float:
        """Compute ellipsoidal volatility norm ``||L_factor @ (w - w_center)||_2``."""
        wv = _require_vector(w, "w", int(self.L_factor.shape[1]))
        return float(np.linalg.norm(self.L_factor @ (wv if self.w_center is None else wv - self.w_center), ord=2))

    def violation(self, w: FloatArray) -> float:
        """Return ``max(0.0, risk_value(w) - sigma_cap)``."""
        return float(max(0.0, self.risk_value(w) - self.sigma_cap))


@dataclass(frozen=True, slots=True)
class ConicDiagnostics:
    """Solver diagnostics for second-order cone risk-constrained solves."""

    status: str
    solve_ms: float
    max_cone_violation: float
    max_slack_pct: float
    binding_count: int
    dual_z_norm: float = 0.0
    complementarity_residual: float = 0.0

    def __post_init__(self) -> None:
        _require_text(self.status, "status")
        for field in ("solve_ms", "max_cone_violation", "max_slack_pct", "dual_z_norm", "complementarity_residual"):
            object.__setattr__(self, field, _require_scalar(getattr(self, field), field, 0.0))
        object.__setattr__(self, "binding_count", _require_int(self.binding_count, "binding_count", 0))

    def to_dict(self) -> dict[str, float | int | str]:
        """Serialize diagnostics into a plain dictionary."""
        return {k: getattr(self, k) for k in ConicDiagnostics.__slots__}


@dataclass(frozen=True, slots=True)
class WindowResult:
    """Single-window convex weight inversion result and diagnostics."""

    weights: FloatArray
    status: str
    solve_ms: float
    primal_violation: float
    effective_sample_size: float
    prior_tensions: dict[str, float]
    resolved_huber_delta_pct: float | None = None
    conic_diagnostics: ConicDiagnostics | None = None

    def __post_init__(self) -> None:
        _require_text(self.status, "status")
        object.__setattr__(self, "weights", _require_vector(self.weights, "weights", copy=True))
        for field in ("solve_ms", "primal_violation"):
            object.__setattr__(self, field, _require_scalar(getattr(self, field), field, 0.0))
        n_eff = _require_scalar(self.effective_sample_size, "effective_sample_size", 0.0, strict=True)
        object.__setattr__(self, "effective_sample_size", n_eff)
        tensions = {
            _require_text(k, "k"): _require_scalar(v, f"prior_tensions[{k!r}]") for k, v in self.prior_tensions.items()
        }
        object.__setattr__(self, "prior_tensions", tensions)
        if self.resolved_huber_delta_pct is not None:
            hd = _require_scalar(self.resolved_huber_delta_pct, "resolved_huber_delta_pct", 0.0, strict=True)
            object.__setattr__(self, "resolved_huber_delta_pct", hd)
