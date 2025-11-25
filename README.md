# Quant Finance Toolkit

Python implementations for derivatives pricing, risk management, and structured credit analytics.

Built these while learning quantitative finance and applying for quant roles. Started with basic Black-Scholes, gradually worked up to more complex stuff like XVA and securitization models.

## What's Inside

### Derivatives & Risk
**black_scholes/** - European option pricer with Greeks and implied vol
**yield_curve/** - Bootstrap zero curves from market rates
**risk_analytics/** - Monte Carlo VaR, ES, and CVA calculations
**xva_calculator/** - Multi-asset XVA framework (CVA/DVA/FVA)
**libor_market_model/** - BGM model with Bermudan swaption pricing
**vol_surface/** - SVI volatility surface calibration

### Structured Credit
**rmbs_pricer/** - RMBS cash flow engine with prepayments and defaults
**clo_analyzer/** - CLO modeling with coverage tests and waterfall mechanics

### Optimization & Production Systems
**portfolio_optimizer/** - Mean-variance optimization with scipy
**margin_optimizer/** - Initial margin optimization using LP

### ML & Data Engineering
**bond_spread_predictor/** - LSTM time-series forecasting for fixed income spreads

## Quick Start

```bash
pip install -r requirements.txt
cd task1
python3 black_scholes/black_scholes.py
```

Each module is standalone - just navigate and run the main script.

## Tests

All modules include comprehensive unit tests:

```bash
cd task1
python3 -m pytest black_scholes/test_black_scholes.py -v
python3 -m pytest yield_curve/test_curve_builder.py -v

# Run all tests
python3 -m pytest . -v
```

## Tech Stack

Python 3.8+, NumPy/SciPy for numerical work, Matplotlib for plots.

Some modules use Cholesky decomposition for correlation, LSM for American exercise, and scipy.optimize for calibration. Pretty standard quant toolkit.

## Notes

These are learning projects - production code would need way more error handling, logging, and performance tuning. The vol surface one could use neural nets but I stuck with pure optimization to make the math clearer.

Tests included where they're useful. Tried to keep code readable over being too clever.