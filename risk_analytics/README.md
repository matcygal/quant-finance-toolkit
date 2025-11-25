# Risk Analytics

Monte Carlo VaR, ES, and CVA calculator.

## Run It

```bash
python var_cva_calculator.py
```

Simulates portfolio returns and calculates risk metrics. Supports multiple asset models.

## Usage

```python
from var_cva_calculator import MonteCarloEngine, PortfolioRiskAnalyzer

engine = MonteCarloEngine(num_simulations=100000)

portfolio = {
    'positions': [
        {'asset': 'EQUITY', 'quantity': 10000, 'spot': 100.0, 'volatility': 0.25}
    ]
}

analyzer = PortfolioRiskAnalyzer(engine, portfolio)
var_95 = analyzer.calculate_var(confidence=0.95)
es_95 = analyzer.calculate_expected_shortfall(confidence=0.95)
cva = analyzer.calculate_cva(lgd=0.6, hazard_rate=0.02)
```

Uses GBM, Heston, or Jump-Diffusion models. Includes antithetic variance reduction and backtesting.

Generates plots showing P&L distribution, Q-Q plots, and tail analysis.