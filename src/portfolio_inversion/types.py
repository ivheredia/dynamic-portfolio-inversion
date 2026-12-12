"""Immutable mathematical data structures for convex portfolio weight inversion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray

PenaltyMetric = Literal["isotropic", "diag_var", "diag_vol", "cov_blend"]
QpSolverName = Literal["clarabel", "scipy_slsqp", "osqp", "cvxopt"]
WindowLossName = Literal["l2", "huber"]

VALID_PENALTY_METRICS: Final[tuple[PenaltyMetric, ...]] = (
    "isotropic",
    "diag_var",
    "diag_vol",
    "cov_blend",
)
VALID_QP_SOLVERS: Final[tuple[QpSolverName, ...]] = (
    "clarabel",
    "scipy_slsqp",
    "osqp",
    "cvxopt",
)

_VECTOR_NDIM: Final[int] = 1
_MATRIX_NDIM: Final[int] = 2


def _require_non_empty_text(value: str, *, field_name: str) -> str:
    if not value or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    return value


def _require_finite_positive(value: float, *, field_name: str) -> float:
    scalar = float(value)
    if not np.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{field_name} must be finite and strictly positive.")
    return scalar


def _require_finite_non_negative(value: float, *, field_name: str) -> float:
    scalar = float(value)
    if not np.isfinite(scalar) or scalar < 0.0:
        raise ValueError(f"{field_name} must be finite and non-negative.")
    return scalar


def _require_finite_vector(
    arr: NDArray[np.float64],
    *,
    field_name: str,
    expected_len: int | None = None,
) -> NDArray[np.float64]:
    vec = np.array(arr, dtype=np.float64, copy=True)
    if vec.ndim != _VECTOR_NDIM or vec.shape[0] == 0:
        raise ValueError(f"{field_name} must be a non-empty 1D array.")
    if expected_len is not None and vec.shape[0] != expected_len:
        raise ValueError(f"{field_name} length ({vec.shape[0]}) must equal {expected_len}.")
    if not np.all(np.isfinite(vec)):
        raise ValueError(f"{field_name} entries must be finite.")
    return vec


@dataclass(frozen=True, slots=True)
class LinearConstraints:
    """Linear equality ``A_eq @ w == b_eq`` and inequality ``G_ineq @ w <= h_ineq`` constraints."""

    A_eq: NDArray[np.float64]
    b_eq: NDArray[np.float64]
    G_ineq: NDArray[np.float64]
    h_ineq: NDArray[np.float64]

    def __post_init__(self) -> None:
        a_eq = np.array(self.A_eq, dtype=np.float64, copy=True)
        b_eq = np.array(self.b_eq, dtype=np.float64, copy=True)
        g_ineq = np.array(self.G_ineq, dtype=np.float64, copy=True)
        h_ineq = np.array(self.h_ineq, dtype=np.float64, copy=True)

        if a_eq.ndim != _MATRIX_NDIM or g_ineq.ndim != _MATRIX_NDIM:
            raise ValueError("A_eq and G_ineq must be 2D matrices.")
        if b_eq.ndim != _VECTOR_NDIM or h_ineq.ndim != _VECTOR_NDIM:
            raise ValueError("b_eq and h_ineq must be 1D vectors.")
        if a_eq.shape[0] != b_eq.shape[0]:
            raise ValueError(f"A_eq row count ({a_eq.shape[0]}) must match b_eq length ({b_eq.shape[0]}).")
        if g_ineq.shape[0] != h_ineq.shape[0]:
            raise ValueError(f"G_ineq row count ({g_ineq.shape[0]}) must match h_ineq length ({h_ineq.shape[0]}).")
        if a_eq.shape[1] != g_ineq.shape[1] or a_eq.shape[1] <= 0:
            raise ValueError(
                f"A_eq and G_ineq must share a positive column count K >= 1, got {a_eq.shape[1]} and {g_ineq.shape[1]}."
            )
        if not (
            np.all(np.isfinite(a_eq))
            and np.all(np.isfinite(b_eq))
            and np.all(np.isfinite(g_ineq))
            and np.all(np.isfinite(h_ineq))
        ):
            raise ValueError("All LinearConstraints arrays must contain finite entries.")

        object.__setattr__(self, "A_eq", a_eq)
        object.__setattr__(self, "b_eq", b_eq)
        object.__setattr__(self, "G_ineq", g_ineq)
        object.__setattr__(self, "h_ineq", h_ineq)

    @property
    def n_assets(self) -> int:
        """Number of decision weight variables ``K``."""
        return int(self.A_eq.shape[1])

    def max_violation(self, w: NDArray[np.float64]) -> float:
        """Return worst-case primal violation across equalities and inequalities."""
        w_vec = _require_finite_vector(w, field_name="w", expected_len=self.n_assets)
        eq_err = float(np.max(np.abs(self.A_eq @ w_vec - self.b_eq))) if self.b_eq.shape[0] > 0 else 0.0
        ineq_err = float(np.max(np.maximum(0.0, self.G_ineq @ w_vec - self.h_ineq))) if self.h_ineq.shape[0] > 0 else 0.0
        return max(eq_err, ineq_err)


@dataclass(frozen=True, slots=True)
class GaussianLinearPrior:
    """Soft Bayesian Gaussian linear prior ``a_vec @ w ~ N(target, sigma^2)``.

    ``sig_eps`` denotes the return residual scale in decimal units so that
    ``(sig_eps * return_scale) ** 2 / (w_eff * sigma ** 2)`` places the quadratic
    prior penalty on the same sample-normalized objective scale as tracking loss.
    """

    name: str
    a_vec: NDArray[np.float64]
    target: float
    sigma: float
    sig_eps: float
    weight_mult: float = 1.0

    def __post_init__(self) -> None:
        _require_non_empty_text(self.name, field_name="name")
        a_arr = _require_finite_vector(self.a_vec, field_name="a_vec")
        target_val = float(self.target)
        if not np.isfinite(target_val):
            raise ValueError("target must be finite.")
        sigma_val = _require_finite_positive(self.sigma, field_name="sigma")
        sig_eps_val = _require_finite_positive(self.sig_eps, field_name="sig_eps")
        mult_val = _require_finite_non_negative(self.weight_mult, field_name="weight_mult")

        object.__setattr__(self, "a_vec", a_arr)
        object.__setattr__(self, "target", target_val)
        object.__setattr__(self, "sigma", sigma_val)
        object.__setattr__(self, "sig_eps", sig_eps_val)
        object.__setattr__(self, "weight_mult", mult_val)


@dataclass(frozen=True, slots=True)
class ConicRiskConstraint:
    """Ellipsoidal second-order cone risk bound ``||L_factor @ (w - w_center)||_2 <= sigma_cap [+ s]``."""

    L_factor: NDArray[np.float64]
    sigma_cap: float
    w_center: NDArray[np.float64] | None = None
    soft_slack_penalty: float | None = None
    name: str = "socp_risk"

    def __post_init__(self) -> None:
        _require_non_empty_text(self.name, field_name="name")
        l_mat = np.array(self.L_factor, dtype=np.float64, copy=True)
        if l_mat.ndim != _MATRIX_NDIM or l_mat.shape[0] == 0 or l_mat.shape[1] == 0:
            raise ValueError("L_factor must be a non-empty 2D matrix.")
        if not np.all(np.isfinite(l_mat)):
            raise ValueError("L_factor entries must be finite.")
        cap_val = _require_finite_positive(self.sigma_cap, field_name="sigma_cap")

        if self.w_center is not None:
            wc = _require_finite_vector(self.w_center, field_name="w_center", expected_len=l_mat.shape[1])
            object.__setattr__(self, "w_center", wc)

        if self.soft_slack_penalty is not None:
            slack_pen = _require_finite_positive(self.soft_slack_penalty, field_name="soft_slack_penalty")
            object.__setattr__(self, "soft_slack_penalty", slack_pen)

        object.__setattr__(self, "L_factor", l_mat)
        object.__setattr__(self, "sigma_cap", cap_val)

    def risk_value(self, w: NDArray[np.float64]) -> float:
        """Compute ellipsoidal volatility norm ``||L_factor @ (w - w_center)||_2``."""
        wv = _require_finite_vector(w, field_name="w", expected_len=int(self.L_factor.shape[1]))
        diff = wv if self.w_center is None else (wv - self.w_center)
        return float(np.linalg.norm(self.L_factor @ diff, ord=2))

    def violation(self, w: NDArray[np.float64]) -> float:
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
        _require_non_empty_text(self.status, field_name="status")
        solve_ms_val = _require_finite_non_negative(self.solve_ms, field_name="solve_ms")
        cone_viol_val = _require_finite_non_negative(self.max_cone_violation, field_name="max_cone_violation")
        slack_val = _require_finite_non_negative(self.max_slack_pct, field_name="max_slack_pct")
        if int(self.binding_count) < 0:
            raise ValueError("binding_count must be non-negative.")
        dual_val = _require_finite_non_negative(self.dual_z_norm, field_name="dual_z_norm")
        comp_val = _require_finite_non_negative(
            self.complementarity_residual,
            field_name="complementarity_residual",
        )

        object.__setattr__(self, "solve_ms", solve_ms_val)
        object.__setattr__(self, "max_cone_violation", cone_viol_val)
        object.__setattr__(self, "max_slack_pct", slack_val)
        object.__setattr__(self, "binding_count", int(self.binding_count))
        object.__setattr__(self, "dual_z_norm", dual_val)
        object.__setattr__(self, "complementarity_residual", comp_val)

    def to_dict(self) -> dict[str, float | int | str]:
        """Serialize diagnostics into a plain dictionary."""
        return {
            "status": self.status,
            "solve_ms": self.solve_ms,
            "max_cone_violation": self.max_cone_violation,
            "max_slack_pct": self.max_slack_pct,
            "binding_count": self.binding_count,
            "dual_z_norm": self.dual_z_norm,
            "complementarity_residual": self.complementarity_residual,
        }


@dataclass(frozen=True, slots=True)
class WindowResult:
    """Single-window convex weight inversion result and diagnostics."""

    weights: NDArray[np.float64]
    status: str
    solve_ms: float
    primal_violation: float
    effective_sample_size: float
    prior_tensions: dict[str, float]
    resolved_huber_delta_pct: float | None = None
    conic_diagnostics: ConicDiagnostics | None = None

    def __post_init__(self) -> None:
        w_vec = _require_finite_vector(self.weights, field_name="weights")
        _require_non_empty_text(self.status, field_name="status")
        solve_ms_val = _require_finite_non_negative(self.solve_ms, field_name="solve_ms")
        viol_val = _require_finite_non_negative(self.primal_violation, field_name="primal_violation")
        eff_n_val = _require_finite_positive(self.effective_sample_size, field_name="effective_sample_size")

        cleaned_tensions: dict[str, float] = {}
        for key, val in self.prior_tensions.items():
            scalar = float(val)
            if not np.isfinite(scalar):
                raise ValueError(f"prior_tensions[{key!r}] must be finite.")
            cleaned_tensions[str(key)] = scalar

        if self.resolved_huber_delta_pct is not None:
            delta_val = _require_finite_positive(
                self.resolved_huber_delta_pct,
                field_name="resolved_huber_delta_pct",
            )
            object.__setattr__(self, "resolved_huber_delta_pct", delta_val)

        object.__setattr__(self, "weights", w_vec)
        object.__setattr__(self, "solve_ms", solve_ms_val)
        object.__setattr__(self, "primal_violation", viol_val)
        object.__setattr__(self, "effective_sample_size", eff_n_val)
        object.__setattr__(self, "prior_tensions", cleaned_tensions)
