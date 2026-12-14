"""Immutable mathematical data structures and boundary validators for convex weight inversion."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
PenaltyMetric = Literal["isotropic", "diag_var", "diag_vol", "cov_blend"]
QpSolverName = Literal["clarabel", "scipy_slsqp", "osqp", "cvxopt"]
WindowLossName = Literal["l2", "huber"]
InfeasiblePolicy = Literal["raise", "carry_forward"]
TurnoverPenaltySpec = float | Literal["auto"]
VALID_PENALTY_METRICS: Final[tuple[PenaltyMetric, ...]] = ("isotropic", "diag_var", "diag_vol", "cov_blend")
VALID_QP_SOLVERS: Final[tuple[QpSolverName, ...]] = ("clarabel", "scipy_slsqp", "osqp", "cvxopt")
VALID_INFEASIBLE_POLICIES: Final[tuple[InfeasiblePolicy, ...]] = ("raise", "carry_forward")
_REAL_KINDS: Final[tuple[str, ...]] = ("f", "i", "u")
_INT_KINDS: Final[tuple[str, ...]] = ("i", "u")
_BOUND_SUM_TOL: Final[float] = 1e-12


def _require_bool(value: bool, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a boolean.")
    return bool(value)


def _require_seq[T](items: Sequence[T], name: str) -> Sequence[T]:
    if isinstance(items, (str, bytes)) or not isinstance(items, Sequence):
        raise ValueError(f"{name} must be a sequence.")
    return items


def _as_readonly(arr: FloatArray) -> FloatArray:
    view = arr.view()
    view.setflags(write=False)
    return view


def _opt_scalar(
    val: float | None, name: str, low: float = 0.0, high: float | None = None, *, strict: bool = False
) -> float | None:
    return None if val is None else _require_scalar(val, name, low, high, strict=strict)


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
        raise ValueError(f"{name} must be finite ({'2D matrices' if ndim == 2 else '1D vectors'}).")
    return out


def _require_vector(
    arr: FloatArray,
    name: str,
    length: int | None = None,
    *,
    pos: bool = False,
    copy: bool = False,
    allow_empty: bool = False,
) -> FloatArray:
    vec = _to_f64(arr, name, ndim=1, copy=copy)
    bad_len = (not allow_empty and vec.shape[0] == 0) or (length is not None and vec.shape[0] != length)
    if bad_len or (pos and np.any(vec <= 0.0)):
        raise ValueError(f"{name} must be a non-empty positive 1D array of length {length}.")
    return vec


def _require_int_vector(
    arr: IntArray, name: str, length: int | None = None, *, allow_empty: bool = False, min_value: int = 0
) -> IntArray:
    raw = np.asarray(arr)
    if raw.dtype.kind not in _INT_KINDS or raw.ndim != 1:
        raise ValueError(f"{name} must be a 1D integer array, got {raw.dtype}.")
    out = np.array(raw, dtype=np.int64, copy=True)
    bad_len = (not allow_empty and out.shape[0] == 0) or (length is not None and out.shape[0] != length)
    if bad_len or np.any(out < min_value):
        raise ValueError(f"{name} must be a 1D integer array of length {length} with entries >= {min_value}.")
    out.setflags(write=False)
    return out


def _require_tensions(mapping: Mapping[str, float], name: str = "prior_tensions") -> dict[str, float]:
    if not isinstance(mapping, Mapping):
        raise ValueError(f"{name} must be a mapping of string keys to finite floats.")
    return {_require_text(k, "k"): _require_scalar(v, f"{name}[{k!r}]") for k, v in mapping.items()}


def _opt_ro_vec(
    val: FloatArray | None, name: str, length: int | None = None, *, pos: bool = False
) -> FloatArray | None:
    return None if val is None else _as_readonly(_require_vector(val, name, length, pos=pos, copy=True))


def _require_matrix(
    arr: FloatArray, name: str, *, square: bool = False, cols: int | None = None, copy: bool = False
) -> FloatArray:
    mat = _to_f64(arr, name, ndim=2, copy=copy)
    if 0 in mat.shape or (square and mat.shape[0] != mat.shape[1]) or (cols is not None and mat.shape[1] != cols):
        raise ValueError(f"{name} must be a non-empty valid square or {cols}-column 2D matrix.")
    return mat


def _resolve_bound_vector(
    bound: float | Sequence[float] | FloatArray,
    name: str,
    n_assets: int,
) -> FloatArray:
    if isinstance(bound, (bool, np.bool_)):
        raise ValueError(f"{name} must be a real finite scalar or 1D sequence/array, not bool.")
    if isinstance(bound, (int, float, np.integer, np.floating)):
        return np.full(n_assets, _require_scalar(float(bound), name), dtype=np.float64)
    if isinstance(bound, np.ndarray):
        return _require_vector(bound, name, n_assets)
    seq = _require_seq(bound, name)
    if len(seq) != n_assets:
        raise ValueError(f"{name} must have length {n_assets}, got {len(seq)}.")
    return np.array([_require_scalar(v, f"{name}[{i}]") for i, v in enumerate(seq)], dtype=np.float64)


def _resolve_funded_mask(
    funded_mask: Sequence[bool] | NDArray[np.bool_] | None,
    n_assets: int,
) -> NDArray[np.bool_]:
    if funded_mask is None:
        return np.ones(n_assets, dtype=np.bool_)
    if isinstance(funded_mask, np.ndarray):
        if funded_mask.dtype != np.bool_ or funded_mask.ndim != 1 or funded_mask.shape[0] != n_assets:
            raise ValueError(f"funded_mask must be a 1D boolean array of length {n_assets}.")
        mask = funded_mask
    else:
        seq = _require_seq(funded_mask, "funded_mask")
        if len(seq) != n_assets:
            raise ValueError(f"funded_mask must have length {n_assets}, got {len(seq)}.")
        mask = np.array([_require_bool(v, f"funded_mask[{i}]") for i, v in enumerate(seq)], dtype=np.bool_)
    if not np.any(mask):
        raise ValueError("funded_mask must select at least one True entry.")
    return mask


@dataclass(frozen=True, slots=True)
class LinearConstraints:
    """Linear equality ``A_eq @ w == b_eq`` and inequality ``G_ineq @ w <= h_ineq`` constraints."""

    A_eq: FloatArray
    b_eq: FloatArray
    G_ineq: FloatArray
    h_ineq: FloatArray

    def __post_init__(self) -> None:
        a_eq = _to_f64(self.A_eq, "A_eq", ndim=2, copy=True)
        g_in = _to_f64(self.G_ineq, "G_ineq", ndim=2, copy=True)
        b_eq = _to_f64(self.b_eq, "b_eq", ndim=1, copy=True)
        h_in = _to_f64(self.h_ineq, "h_ineq", ndim=1, copy=True)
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

    @classmethod
    def from_bounds(
        cls,
        n_assets: int,
        *,
        lower: float | Sequence[float] | FloatArray = 0.0,
        upper: float | Sequence[float] | FloatArray = 1.0,
        funded_mask: Sequence[bool] | NDArray[np.bool_] | None = None,
        funded_sum: float | None = 1.0,
    ) -> LinearConstraints:
        """Construct linear box bounds and an optional funded-sleeve sum equality constraint."""
        k = _require_int(n_assets, "n_assets", 1)
        low_vec = _resolve_bound_vector(lower, "lower", k)
        up_vec = _resolve_bound_vector(upper, "upper", k)
        if np.any(low_vec > up_vec):
            raise ValueError("lower must be <= upper elementwise.")
        if funded_sum is None:
            if funded_mask is not None:
                raise ValueError("funded_mask must be None when funded_sum is None.")
            a_eq = np.zeros((0, k), dtype=np.float64)
            b_eq = np.zeros(0, dtype=np.float64)
        else:
            f_sum = _require_scalar(funded_sum, "funded_sum")
            mask = _resolve_funded_mask(funded_mask, k)
            min_sum = float(np.sum(low_vec[mask]))
            max_sum = float(np.sum(up_vec[mask]))
            if f_sum < min_sum - _BOUND_SUM_TOL or f_sum > max_sum + _BOUND_SUM_TOL:
                raise ValueError(f"funded_sum ({f_sum}) is infeasible for funded bounds [{min_sum}, {max_sum}].")
            a_eq = mask.astype(np.float64)[None, :]
            b_eq = np.array([f_sum], dtype=np.float64)
        eye_k = np.eye(k, dtype=np.float64)
        g_ineq = np.vstack([-eye_k, eye_k])
        h_ineq = np.concatenate([-low_vec + 0.0, up_vec])
        return cls(A_eq=a_eq, b_eq=b_eq, G_ineq=g_ineq, h_ineq=h_ineq)


@dataclass(frozen=True, slots=True)
class GaussianLinearPrior:
    """Soft Bayesian Gaussian linear prior ``a_vec @ w ~ N(target, sigma^2)``."""

    name: str
    a_vec: FloatArray
    target: float
    sigma: float
    sig_eps: float | None = None
    weight_mult: float = 1.0

    def __post_init__(self) -> None:
        _require_text(self.name, "name")
        object.__setattr__(self, "a_vec", _require_vector(self.a_vec, "a_vec", copy=True))
        object.__setattr__(self, "target", _require_scalar(self.target, "target"))
        object.__setattr__(self, "sigma", _require_scalar(self.sigma, "sigma", 0.0, strict=True))
        object.__setattr__(self, "sig_eps", _opt_scalar(self.sig_eps, "sig_eps", 0.0, strict=True))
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
        for field in ("solve_ms", "primal_violation"):
            object.__setattr__(self, field, _require_scalar(getattr(self, field), field, 0.0))
        n_eff = _require_scalar(self.effective_sample_size, "effective_sample_size", 0.0, strict=True)
        hd = _opt_scalar(self.resolved_huber_delta_pct, "resolved_huber_delta_pct", strict=True)
        object.__setattr__(self, "weights", _require_vector(self.weights, "weights", copy=True))
        object.__setattr__(self, "effective_sample_size", n_eff)
        object.__setattr__(self, "prior_tensions", _require_tensions(self.prior_tensions))
        object.__setattr__(self, "resolved_huber_delta_pct", hd)


@dataclass(frozen=True, slots=True)
class ResidualDiagnostics:
    """In-sample or out-of-sample return tracking residual diagnostics."""

    r2: float
    r2_adj: float
    tracking_error_bps: float
    excess_kurtosis: float
    acf: tuple[float, ...]

    def __post_init__(self) -> None:
        for field in ("r2", "r2_adj", "excess_kurtosis"):
            object.__setattr__(self, field, _require_scalar(getattr(self, field), field))
        object.__setattr__(
            self, "tracking_error_bps", _require_scalar(self.tracking_error_bps, "tracking_error_bps", 0.0)
        )
        object.__setattr__(
            self, "acf", tuple(_require_scalar(v, f"acf[{i}]") for i, v in enumerate(_require_seq(self.acf, "acf")))
        )


@dataclass(frozen=True, slots=True)
class LmHacResult:
    """Heteroskedasticity- and autocorrelation-robust Lagrange Multiplier structural-break test result."""

    detected: bool
    p_value: float
    lm_stat: float
    effective_df: float
    estimated_shift: FloatArray

    def __post_init__(self) -> None:
        object.__setattr__(self, "detected", _require_bool(self.detected, "detected"))
        object.__setattr__(self, "p_value", _require_scalar(self.p_value, "p_value", 0.0, 1.0))
        object.__setattr__(self, "lm_stat", _require_scalar(self.lm_stat, "lm_stat", 0.0))
        object.__setattr__(self, "effective_df", _require_scalar(self.effective_df, "effective_df", 1.0))
        object.__setattr__(
            self, "estimated_shift", _as_readonly(_require_vector(self.estimated_shift, "estimated_shift", copy=True))
        )


@dataclass(frozen=True, slots=True)
class RollingStepContext:
    """Causal read-only history snapshot passed to ``StepAdapter`` at rolling step ``step_index``."""

    step_index: int
    period_start: int
    period_end: int
    X_history: FloatArray
    y_history: FloatArray
    w_prev: FloatArray | None
    weights_history: tuple[FloatArray, ...]
    resolved_huber_delta_pct: float | None = None

    def __post_init__(self) -> None:
        p_start = _require_int(self.period_start, "period_start", 0)
        p_end = _require_int(self.period_end, "period_end", 1)
        if p_start >= p_end:
            raise ValueError(f"period_start ({p_start}) must be strictly less than period_end ({p_end}).")
        x_hist = _require_matrix(self.X_history, "X_history")
        if x_hist.shape[0] != p_end:
            raise ValueError(f"X_history row count ({x_hist.shape[0]}) must equal period_end ({p_end}).")
        k = int(x_hist.shape[1])
        w_seq = _require_seq(self.weights_history, "weights_history")
        w_tup = tuple(
            _as_readonly(_require_vector(w, f"weights_history[{i}]", k, copy=True)) for i, w in enumerate(w_seq)
        )
        hd = _opt_scalar(self.resolved_huber_delta_pct, "resolved_huber_delta_pct", strict=True)
        object.__setattr__(self, "step_index", _require_int(self.step_index, "step_index", 0))
        object.__setattr__(self, "period_start", p_start)
        object.__setattr__(self, "period_end", p_end)
        object.__setattr__(self, "X_history", _as_readonly(x_hist))
        object.__setattr__(self, "y_history", _as_readonly(_require_vector(self.y_history, "y_history", p_end)))
        object.__setattr__(self, "w_prev", _opt_ro_vec(self.w_prev, "w_prev", k))
        object.__setattr__(self, "weights_history", w_tup)
        object.__setattr__(self, "resolved_huber_delta_pct", hd)


def _require_typed_seq[T](
    items: Sequence[T], cls: type[T], name: str, dim_fn: Callable[[T], int], n_cols: int | None
) -> tuple[T, ...]:
    seq = tuple(_require_seq(items, name))
    for item in seq:
        if not isinstance(item, cls) or (n_cols is not None and dim_fn(item) != n_cols):
            raise ValueError(f"{name} must contain {cls.__name__} instances matching asset dimension.")
    return seq


def _validate_step_fit_data(spec: RollingStepSpec) -> tuple[int | None, int | None]:
    n_rows: int | None = None
    n_cols: int | None = None
    if spec.X_fit is not None:
        x_mat = _as_readonly(_require_matrix(spec.X_fit, "X_fit", copy=True))
        object.__setattr__(spec, "X_fit", x_mat)
        n_rows, n_cols = int(x_mat.shape[0]), int(x_mat.shape[1])
    if spec.y_fit is not None:
        y_vec = _as_readonly(_require_vector(spec.y_fit, "y_fit", n_rows, copy=True))
        object.__setattr__(spec, "y_fit", y_vec)
        n_rows = int(y_vec.shape[0])
    if spec.sample_w is not None:
        sw = _require_vector(spec.sample_w, "sample_w", n_rows, copy=True)
        with np.errstate(over="ignore"):
            total = float(np.sum(sw))
        if np.any(sw < 0.0) or not np.isfinite(total) or total <= 0.0:
            raise ValueError("sample_w must be non-negative with finite strictly positive sum.")
        object.__setattr__(spec, "sample_w", _as_readonly(sw))
        n_rows = int(sw.shape[0])
    if spec.constraints is not None:
        if not isinstance(spec.constraints, LinearConstraints) or (
            n_cols is not None and spec.constraints.n_assets != n_cols
        ):
            raise ValueError("constraints must be a LinearConstraints instance matching X_fit column count.")
        n_cols = spec.constraints.n_assets
    return n_rows, n_cols


def _validate_step_priors_and_delta(spec: RollingStepSpec, n_rows: int | None, n_cols: int | None) -> None:
    object.__setattr__(spec, "w_prior", _opt_ro_vec(spec.w_prior, "w_prior", n_cols))
    object.__setattr__(
        spec, "turn_diag_weights", _opt_ro_vec(spec.turn_diag_weights, "turn_diag_weights", n_cols, pos=True)
    )
    if spec.gaussian_priors is not None:
        gp = _require_typed_seq(
            spec.gaussian_priors, GaussianLinearPrior, "gaussian_priors", lambda p: len(p.a_vec), n_cols
        )
        object.__setattr__(spec, "gaussian_priors", gp)
    if spec.conic_constraints is not None:
        cc = _require_typed_seq(
            spec.conic_constraints, ConicRiskConstraint, "conic_constraints", lambda c: int(c.L_factor.shape[1]), n_cols
        )
        object.__setattr__(spec, "conic_constraints", cc)
    if spec.delta_pct is not None:
        if isinstance(spec.delta_pct, (bool, np.bool_)):
            raise ValueError("delta_pct must be a positive real scalar or 1D array, not bool.")
        dp: float | FloatArray = (
            _require_scalar(spec.delta_pct, "delta_pct", 0.0, strict=True)
            if isinstance(spec.delta_pct, (int, float, np.integer, np.floating))
            else _as_readonly(_require_vector(spec.delta_pct, "delta_pct", n_rows, pos=True, copy=True))
        )
        object.__setattr__(spec, "delta_pct", dp)


@dataclass(frozen=True, slots=True)
class RollingStepSpec:
    """Optional per-period overrides returned by ``StepAdapter`` during ``invert_rolling``."""

    X_fit: FloatArray | None = None
    y_fit: FloatArray | None = None
    sample_w: FloatArray | None = None
    constraints: LinearConstraints | None = None
    lam_turn: float | None = None
    penalty_blend_eta: float | None = None
    w_prior: FloatArray | None = None
    gamma_prior: float | None = None
    turn_diag_weights: FloatArray | None = None
    gaussian_priors: Sequence[GaussianLinearPrior] | None = None
    conic_constraints: Sequence[ConicRiskConstraint] | None = None
    delta_pct: float | FloatArray | None = None
    recompute_auto_huber_delta: bool = False
    effective_sample_size: float | None = None

    def __post_init__(self) -> None:
        n_rows, n_cols = _validate_step_fit_data(self)
        eff_n = _opt_scalar(self.effective_sample_size, "effective_sample_size", strict=True)
        recomp = _require_bool(self.recompute_auto_huber_delta, "recompute_auto_huber_delta")
        object.__setattr__(self, "lam_turn", _opt_scalar(self.lam_turn, "lam_turn"))
        object.__setattr__(
            self, "penalty_blend_eta", _opt_scalar(self.penalty_blend_eta, "penalty_blend_eta", 0.0, 1.0)
        )
        object.__setattr__(self, "gamma_prior", _opt_scalar(self.gamma_prior, "gamma_prior"))
        object.__setattr__(self, "effective_sample_size", eff_n)
        object.__setattr__(self, "recompute_auto_huber_delta", recomp)
        _validate_step_priors_and_delta(self, n_rows, n_cols)


StepAdapter = Callable[[RollingStepContext], RollingStepSpec]


def _require_period_bounds(
    starts: IntArray, ends: IntArray, length: int, prefix: str = ""
) -> tuple[IntArray, IntArray]:
    ps = _require_int_vector(starts, f"{prefix}period_starts", length, min_value=0)
    pe = _require_int_vector(ends, f"{prefix}period_ends", length, min_value=1)
    if np.any(ps >= pe):
        raise ValueError(f"{prefix}period_starts must be strictly less than {prefix}period_ends.")
    return ps, pe


def _validate_rolling_fit_and_oos(res: RollingResult) -> None:
    in_y = _as_readonly(_require_vector(res.in_sample_y, "in_sample_y", copy=True))
    in_yh = _as_readonly(_require_vector(res.in_sample_y_hat, "in_sample_y_hat", len(in_y), copy=True))
    if not isinstance(res.in_sample_diagnostics, ResidualDiagnostics):
        raise ValueError("in_sample_diagnostics must be a ResidualDiagnostics instance.")
    oos_idx = _require_int_vector(res.oos_indices, "oos_indices", allow_empty=True, min_value=0)
    oos_y = _as_readonly(_require_vector(res.oos_y, "oos_y", len(oos_idx), copy=True, allow_empty=True))
    oos_yh = _as_readonly(_require_vector(res.oos_y_hat, "oos_y_hat", len(oos_idx), copy=True, allow_empty=True))
    if res.oos_diagnostics is not None and not isinstance(res.oos_diagnostics, ResidualDiagnostics):
        raise ValueError("oos_diagnostics must be a ResidualDiagnostics instance or None.")
    if (len(oos_idx) == 0) != (res.oos_diagnostics is None):
        raise ValueError("oos_diagnostics must be None if and only if oos_indices is empty.")
    object.__setattr__(res, "in_sample_y", in_y)
    object.__setattr__(res, "in_sample_y_hat", in_yh)
    object.__setattr__(res, "oos_indices", oos_idx)
    object.__setattr__(res, "oos_y", oos_y)
    object.__setattr__(res, "oos_y_hat", oos_yh)


@dataclass(frozen=True, slots=True)
class RollingResult:
    """Multi-period causal rolling portfolio weight inversion result and diagnostics."""

    period_starts: IntArray
    period_ends: IntArray
    weights: FloatArray
    all_period_starts: IntArray
    all_period_ends: IntArray
    all_weights: FloatArray
    mean_l1_turnover_pp: float
    in_sample_y: FloatArray
    in_sample_y_hat: FloatArray
    in_sample_diagnostics: ResidualDiagnostics
    oos_indices: IntArray
    oos_y: FloatArray
    oos_y_hat: FloatArray
    oos_diagnostics: ResidualDiagnostics | None
    solve_ms_per_period: FloatArray
    median_solve_ms: float
    p95_solve_ms: float
    max_primal_violation: float
    infeasible_periods: int
    prior_tensions_per_period: tuple[dict[str, float], ...]

    def __post_init__(self) -> None:
        w_mat = _as_readonly(_require_matrix(self.weights, "weights", copy=True))
        m_eval, k_assets = int(w_mat.shape[0]), int(w_mat.shape[1])
        p_starts, p_ends = _require_period_bounds(self.period_starts, self.period_ends, m_eval)
        all_w = _as_readonly(_require_matrix(self.all_weights, "all_weights", cols=k_assets, copy=True))
        m_tracked = int(all_w.shape[0])
        if m_tracked < m_eval:
            raise ValueError("all_weights row count must be >= weights row count.")
        all_ps, all_pe = _require_period_bounds(self.all_period_starts, self.all_period_ends, m_tracked, "all_")
        _validate_rolling_fit_and_oos(self)
        s_ms = _require_vector(self.solve_ms_per_period, "solve_ms_per_period", m_eval, copy=True)
        inf_cnt = _require_int(self.infeasible_periods, "infeasible_periods", 0)
        if np.any(s_ms < 0.0) or inf_cnt > m_tracked:
            raise ValueError("solve_ms_per_period must be >= 0 and infeasible_periods <= tracked periods.")
        pt_seq = _require_seq(self.prior_tensions_per_period, "prior_tensions_per_period")
        if len(pt_seq) != m_eval:
            raise ValueError("prior_tensions_per_period length must equal weights row count.")
        for field in ("mean_l1_turnover_pp", "median_solve_ms", "p95_solve_ms", "max_primal_violation"):
            object.__setattr__(self, field, _require_scalar(getattr(self, field), field, 0.0))
        pt_tup = tuple(_require_tensions(d, f"prior_tensions_per_period[{i}]") for i, d in enumerate(pt_seq))
        object.__setattr__(self, "weights", w_mat)
        object.__setattr__(self, "period_starts", p_starts)
        object.__setattr__(self, "period_ends", p_ends)
        object.__setattr__(self, "all_weights", all_w)
        object.__setattr__(self, "all_period_starts", all_ps)
        object.__setattr__(self, "all_period_ends", all_pe)
        object.__setattr__(self, "solve_ms_per_period", _as_readonly(s_ms))
        object.__setattr__(self, "infeasible_periods", inf_cnt)
        object.__setattr__(self, "prior_tensions_per_period", pt_tup)
