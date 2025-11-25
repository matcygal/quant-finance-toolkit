# Bond Spread Predictor

ML model for predicting corporate bond spreads using time-series data.

## What It Does

Uses LSTM neural networks to forecast credit spreads based on market data, macro indicators, and issuer fundamentals.

## Run It

```bash
python bond_spread_predictor.py
```

Trains an LSTM model on synthetic spread data and generates forecasts.

## Usage

```python
from bond_spread_predictor import BondSpreadModel
import pandas as pd

# Historical data
data = pd.DataFrame({
    'date': [...],
    'spread': [...],
    'treasury_yield': [...],
    'vix': [...],
    'rating': [...]
})

model = BondSpreadModel(lookback=30)
model.train(data)

# Forecast
forecast = model.predict(horizon=10)
```

## Features

- LSTM time-series forecasting
- Feature engineering (technical indicators, macro factors)
- Model evaluation (RMSE, MAE, directional accuracy)
- Backtesting framework
- Integration ready for PySpark/Databricks

Built with numpy/pandas. Production would use PySpark for distributed training on large datasets and MLflow for experiment tracking.

## Notes

Shows understanding of fixed income data, time-series modeling, and ML workflows. Ready to scale to Databricks/Spark for production deployment.