# Margin Optimizer

Initial Margin optimization using linear programming.

## What It Does

Optimizes derivative portfolios to minimize initial margin requirements. Models netting benefits and compression opportunities across clearing houses.

## Run It

```bash
python margin_optimizer.py
```

Demonstrates LP formulation for margin reduction through portfolio rebalancing.

## Usage

```python
from margin_optimizer import MarginOptimizer

positions = [
    {'type': 'IRS', 'notional': 100_000_000, 'tenor': 5, 'direction': 'pay'},
    {'type': 'IRS', 'notional': 80_000_000, 'tenor': 5, 'direction': 'receive'},
    # More positions...
]

optimizer = MarginOptimizer(positions)

# Optimize for minimum margin
result = optimizer.optimize_margin()
print(f"Margin reduction: ${result['savings']:,.0f}")
print(f"Trades to execute: {len(result['trades'])}")
```

## Features

- ISDA SIMM margin calculation (simplified)
- Netting set optimization
- Trade compression identification
- Multi-CCF optimization
- Risk factor sensitivity analysis

Uses scipy for LP. Production systems use commercial solvers (Gurobi/CPLEX) for large-scale problems with thousands of positions.

## Notes

Built to understand margin optimization mechanics. Real systems integrate with CCPs (LCH, CME), handle cross-margin benefits, and run on event-driven architectures.