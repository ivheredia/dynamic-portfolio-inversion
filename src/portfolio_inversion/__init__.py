"""Dynamic convex portfolio weight inversion from aggregate return series."""

from __future__ import annotations

from portfolio_inversion import diagnostics as _diag
from portfolio_inversion import huber_socp as _hs
from portfolio_inversion import qp_solvers as _qp
from portfolio_inversion import regularization as _reg
from portfolio_inversion.rolling import invert_rolling
from portfolio_inversion.synthetic import (
    SyntheticFundDataset,
    SyntheticMarketConfig,
    WeightRecoveryMetrics,
    evaluate_weight_recovery,
    generate_synthetic_fund,
)
from portfolio_inversion.tuning import (
    DynamicAdaptationConfig,
    DynamicPriorBuilder,
    RegularizationTuningResult,
    build_dynamic_step_adapter,
    estimate_rolling_residual_scale,
    select_regularization_oos_cv,
)
from portfolio_inversion.types import (
    VALID_INFEASIBLE_POLICIES,
    VALID_PENALTY_METRICS,
    VALID_QP_SOLVERS,
    ConicDiagnostics,
    ConicRiskConstraint,
    FloatArray,
    GaussianLinearPrior,
    InfeasiblePolicy,
    IntArray,
    LinearConstraints,
    LmHacResult,
    PenaltyMetric,
    QpSolverName,
    ResidualDiagnostics,
    RollingResult,
    RollingStepContext,
    RollingStepSpec,
    StepAdapter,
    TurnoverPenaltySpec,
    WindowLossName,
    WindowResult,
)
from portfolio_inversion.window import invert_window

HUBER_GAUSSIAN_95_EFFICIENCY_K, NORMAL_CONSISTENT_MAD_FACTOR = (
    _hs.HUBER_GAUSSIAN_95_EFFICIENCY_K,
    _hs.NORMAL_CONSISTENT_MAD_FACTOR,
)
resolve_huber_delta, solve_huber_clarabel = _hs.resolve_huber_delta, _hs.solve_huber_clarabel
solve_huber_socp_clarabel, solve_socp_clarabel = _hs.solve_huber_socp_clarabel, _hs.solve_socp_clarabel
solve_socp_cvxopt, solve_socp_scipy_reference = _hs.solve_socp_cvxopt, _hs.solve_socp_scipy_reference
solve_qp, solve_qp_clarabel = _qp.solve_qp, _qp.solve_qp_clarabel
solve_qp_scipy, solve_qp_osqp = _qp.solve_qp_scipy, _qp.solve_qp_osqp
solve_qp_cvxopt, solve_l1_turnover_clarabel = _qp.solve_qp_cvxopt, _qp.solve_l1_turnover_clarabel
compute_sample_weights, psd_sqrt_factor = _reg.compute_sample_weights, _reg.psd_sqrt_factor
compute_kish_effective_sample_size = _reg.compute_kish_effective_sample_size
build_gaussian_prior_matrices = _reg.build_gaussian_prior_matrices
compute_gaussian_prior_tensions = _reg.compute_gaussian_prior_tensions
build_turnover_penalty_matrix, build_qp_matrices = _reg.build_turnover_penalty_matrix, _reg.build_qp_matrices
build_multiday_block_samples, compute_r2_scores = _diag.build_multiday_block_samples, _diag.compute_r2_scores
compute_residual_diagnostics = _diag.compute_residual_diagnostics
test_lm_hac_structural_break = _diag.test_lm_hac_structural_break
__version__: str = "0.1.0"
__all__ = [
    "HUBER_GAUSSIAN_95_EFFICIENCY_K",
    "NORMAL_CONSISTENT_MAD_FACTOR",
    "VALID_INFEASIBLE_POLICIES",
    "VALID_PENALTY_METRICS",
    "VALID_QP_SOLVERS",
    "ConicDiagnostics",
    "ConicRiskConstraint",
    "DynamicAdaptationConfig",
    "DynamicPriorBuilder",
    "FloatArray",
    "GaussianLinearPrior",
    "InfeasiblePolicy",
    "IntArray",
    "LinearConstraints",
    "LmHacResult",
    "PenaltyMetric",
    "QpSolverName",
    "RegularizationTuningResult",
    "ResidualDiagnostics",
    "RollingResult",
    "RollingStepContext",
    "RollingStepSpec",
    "StepAdapter",
    "SyntheticFundDataset",
    "SyntheticMarketConfig",
    "TurnoverPenaltySpec",
    "WeightRecoveryMetrics",
    "WindowLossName",
    "WindowResult",
    "__version__",
    "build_dynamic_step_adapter",
    "build_gaussian_prior_matrices",
    "build_multiday_block_samples",
    "build_qp_matrices",
    "build_turnover_penalty_matrix",
    "compute_gaussian_prior_tensions",
    "compute_kish_effective_sample_size",
    "compute_r2_scores",
    "compute_residual_diagnostics",
    "compute_sample_weights",
    "estimate_rolling_residual_scale",
    "evaluate_weight_recovery",
    "generate_synthetic_fund",
    "invert_rolling",
    "invert_window",
    "psd_sqrt_factor",
    "resolve_huber_delta",
    "select_regularization_oos_cv",
    "solve_huber_clarabel",
    "solve_huber_socp_clarabel",
    "solve_l1_turnover_clarabel",
    "solve_qp",
    "solve_qp_clarabel",
    "solve_qp_cvxopt",
    "solve_qp_osqp",
    "solve_qp_scipy",
    "solve_socp_clarabel",
    "solve_socp_cvxopt",
    "solve_socp_scipy_reference",
    "test_lm_hac_structural_break",
]
