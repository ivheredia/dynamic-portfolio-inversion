# dynamic-portfolio-inversion

Domain-agnostic convex optimization library in Python for inferring time-varying portfolio weights from aggregate return series and factor benchmarks under simplex, box, linear, turnover, and Gaussian prior regularizers.

## Core Capabilities

- **Convex Window Inversion:** Quadratic Programming (QP), Huber robust regression, and Second-Order Cone Programming (SOCP) solved primarily via `Clarabel`, with optional cross-solver parity checks against `OSQP`, `CVXOPT`, and `SciPy`.
- **Effective Sample Size & Covariance Shrinkage:** Exponentially weighted rolling windows using Kish effective sample size ($W_{\text{eff}}$) and Ledoit-Wolf covariance shrinkage.
- **Strict Numerical & Type Discipline:** Fail-closed IEEE-754 validation (`NaN` / `±Inf` rejection), `mypy --strict` typing (`py.typed`), branch coverage `>= 90%`, and property-based invariants with `Hypothesis`.

## Installation

```bash
uv sync --extra verification --extra dev
```

Or install the core runtime package via `pip`:

```bash
pip install .
```

## Quality Assurance

```bash
.venv/bin/ruff check --no-cache .
.venv/bin/mypy --strict src tests
.venv/bin/pytest --cov=portfolio_inversion --cov-branch -v
```

## Author & Links

- **Ivan Heredia de la Cruz**
- GitHub Repository: https://github.com/ivheredia/dynamic-portfolio-inversion
- GitHub Profile: https://github.com/ivheredia
- LinkedIn: https://www.linkedin.com/in/ivheredia/

## License

Licensed under the Apache License, Version 2.0 (`Apache-2.0`).
Copyright 2026 Ivan Heredia de la Cruz. See [LICENSE](LICENSE) for the full text.
