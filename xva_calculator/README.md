# XVA Calculator

CVA, DVA, and FVA for multi-asset portfolios.

## Run It

```bash
python xva_calculator.py
```

Simulates correlated assets and calculates X-Value Adjustments for counterparty risk.

## Usage

```python
from xva_calculator import XVACalculator

calc = XVACalculator(num_simulations=10000)
asset_paths = calc.simulate_portfolio_with_correlation(num_assets=3, correlation=0.6)
portfolio_values = np.sum(asset_paths, axis=2) - 300.0

results = calc.calculate_cva_dva_fva(portfolio_values)
print(f"CVA: ${results['cva']:,.2f}")
print(f"DVA: ${results['dva']:,.2f}")
print(f"FVA: ${results['fva']:,.2f}")
```

Uses Cholesky decomposition for correlation. Simplified framework - production systems would add netting, collateral, and CSA terms.