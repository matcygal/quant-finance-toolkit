# Portfolio Optimizer

Linear and mixed-integer programming for portfolio optimization.

## What It Does

Solves portfolio optimization problems using convex optimization. Handles constraints like position limits, sector exposure, and transaction costs.

## Run It

```bash
python portfolio_optimizer.py
```

Uses scipy.optimize for convex problems. Shows the framework for integrating commercial solvers (Gurobi, CPLEX, MOSEK).

## Usage

```python
from portfolio_optimizer import PortfolioOptimizer
import numpy as np

returns = np.array([0.12, 0.18, 0.14, 0.10])
cov_matrix = np.array([...])  # 4x4 covariance

optimizer = PortfolioOptimizer(returns, cov_matrix)

# Mean-variance optimization
weights = optimizer.mean_variance(target_return=0.15)

# With constraints
weights = optimizer.optimize_with_constraints(
    target_return=0.15,
    max_position=0.30,
    sector_limits={'Tech': 0.40, 'Finance': 0.40}
)
```

## Features

- Mean-variance optimization (Markowitz)
- Risk parity
- Maximum Sharpe ratio
- Position and sector constraints
- Transaction cost modeling
- Efficient frontier generation

Built on scipy.optimize. Production would use Gurobi/CPLEX for large-scale problems with integer constraints.