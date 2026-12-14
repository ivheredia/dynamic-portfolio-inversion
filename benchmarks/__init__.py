"""Monte Carlo benchmark studies, visual overlap auditing, and SVG showcase suite."""

from __future__ import annotations

from benchmarks.studies_ablation_and_collinearity import (
    DURATION_PROXY_YEARS,
    DURATION_TRUE_YEARS,
    AblationRow,
    AblationStudyResult,
    CollinearityStudyResult,
    KappaSweepRow,
    ZeroOverlayClampResult,
    ZeroOverlayClampRow,
    build_lagged_duration_prior_adapter,
    calibrate_causal_warm_start_sig_eps,
    generate_collinearity_scaled_fund,
    invert_with_lagged_duration_prior,
    run_ablation_study,
    run_collinearity_and_overlay_study,
)

__all__ = [
    "DURATION_PROXY_YEARS",
    "DURATION_TRUE_YEARS",
    "AblationRow",
    "AblationStudyResult",
    "CollinearityStudyResult",
    "KappaSweepRow",
    "ZeroOverlayClampResult",
    "ZeroOverlayClampRow",
    "build_lagged_duration_prior_adapter",
    "calibrate_causal_warm_start_sig_eps",
    "generate_collinearity_scaled_fund",
    "invert_with_lagged_duration_prior",
    "run_ablation_study",
    "run_collinearity_and_overlay_study",
]
