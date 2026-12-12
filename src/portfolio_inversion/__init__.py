"""Dynamic convex portfolio weight inversion from aggregate return series."""

from __future__ import annotations

from portfolio_inversion.regularization import (
    build_gaussian_prior_matrices,
    build_qp_matrices,
    build_turnover_penalty_matrix,
    compute_gaussian_prior_tensions,
    compute_kish_effective_sample_size,
    compute_sample_weights,
    psd_sqrt_factor,
)
from portfolio_inversion.types import (
    VALID_PENALTY_METRICS,
    VALID_QP_SOLVERS,
    ConicDiagnostics,
    ConicRiskConstraint,
    GaussianLinearPrior,
    LinearConstraints,
    PenaltyMetric,
    QpSolverName,
    WindowLossName,
    WindowResult,
)

__version__: str = "0.1.0"

__all__ = [
    "VALID_PENALTY_METRICS",
    "VALID_QP_SOLVERS",
    "ConicDiagnostics",
    "ConicRiskConstraint",
    "GaussianLinearPrior",
    "LinearConstraints",
    "PenaltyMetric",
    "QpSolverName",
    "WindowLossName",
    "WindowResult",
    "__version__",
    "build_gaussian_prior_matrices",
    "build_qp_matrices",
    "build_turnover_penalty_matrix",
    "compute_gaussian_prior_tensions",
    "compute_kish_effective_sample_size",
    "compute_sample_weights",
    "psd_sqrt_factor",
]
