# RMBS Cash Flow Engine

Residential Mortgage-Backed Securities pricing and analysis.

## What It Does

Models cash flows for RMBS deals - handles prepayments (CPR/PSA curves), defaults, loss severities, and waterfall distributions across tranches.

## Run It

```bash
python rmbs_engine.py
```

Prices a sample agency RMBS deal with different prepayment scenarios.

## Usage

```python
from rmbs_engine import RMBSEngine, MortgagePool

pool = MortgagePool(
    balance=100_000_000,
    wac=0.045,  # 4.5% WAC
    wam=360,    # 360 months WAM
    seasoning=12
)

engine = RMBSEngine(pool)
engine.add_tranche('Senior', notional=95_000_000, coupon=0.03)
engine.add_tranche('Mezzanine', notional=3_000_000, coupon=0.05)
engine.add_tranche('Equity', notional=2_000_000, coupon=0.0)

# Run scenarios
base_case = engine.run_scenario(cpr=0.15, cdr=0.02, severity=0.30)
stress = engine.run_scenario(cpr=0.30, cdr=0.05, severity=0.50)
```

Outputs cash flow vectors, tranche metrics (WAL, DM, yield), and loss projections.

## Features

- CPR/PSA prepayment curves
- CDR default modeling  
- Waterfall distribution logic
- OAS spread calculation
- Sensitivity analysis (prepay, default, rates)

Written to match Intex-style analytics. Production systems would integrate actual Intex API for market data and benchmarking.