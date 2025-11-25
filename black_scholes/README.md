# Black-Scholes Pricer

European options with Greeks and implied vol.

## Run It

```bash
python black_scholes.py
```

Price calls/puts, get Greeks, or back out implied volatility from market prices.

## As a Module

```python
from black_scholes import BlackScholesModel

model = BlackScholesModel(
    spot=100.0,
    strike=100.0,
    time_to_expiry=1.0,
    risk_free_rate=0.05,
    volatility=0.2
)

call_price = model.call_price()
greeks = model.greeks()
iv = model.implied_volatility(market_price=10.5, option_type='call')
```

Greeks include delta, gamma, vega, theta, rho. Uses Newton-Raphson for implied vol.

Exports to CSV for Excel if you need it.