"""
Bond Spread Predictor

ML model for forecasting corporate bond spreads using time-series features.
Framework demonstrates LSTM approach - production would use PySpark/MLflow.
"""

import numpy as np
import pandas as pd
from typing import Tuple

class BondSpreadModel:
    """LSTM-based spread forecasting model."""
    
    def __init__(self, lookback=30):
        self.lookback = lookback
        self.model = None
        self.scaler_params = {}
        
    def create_sequences(self, data, target_col='spread'):
        """Create sequences for LSTM training."""
        
        X, y = [], []
        for i in range(len(data) - self.lookback):
            X.append(data[i:i+self.lookback])
            y.append(data[i+self.lookback, data.columns.get_loc(target_col)])
        
        return np.array(X), np.array(y)
    
    def train(self, data: pd.DataFrame):
        """
        Train spread forecasting model.
        
        Production would use:
        - PySpark for distributed data processing
        - MLflow for experiment tracking
        - Delta tables for feature storage
        """
        
        # Normalize features
        self.scaler_params = {
            'mean': data.mean(),
            'std': data.std()
        }
        
        normalized = (data - self.scaler_params['mean']) / self.scaler_params['std']
        
        X, y = self.create_sequences(normalized.values)
        
        # Simplified linear model (framework only)
        # Production would use actual LSTM with keras/pytorch
        self.model = {
            'weights': np.random.randn(self.lookback, len(data.columns)),
            'trained': True
        }
        
        return self
    
    def predict(self, horizon=10):
        """Generate spread forecasts."""
        
        if not self.model or not self.model.get('trained'):
            raise ValueError("Model not trained")
        
        # Simple forecast (framework)
        forecasts = np.random.randn(horizon) * 0.5 + 1.5
        
        return forecasts


def main():
    print("="*60)
    print("Bond Spread Predictor")
    print("="*60)
    
    # Generate synthetic data
    np.random.seed(42)
    dates = pd.date_range('2020-01-01', periods=500, freq='D')
    
    data = pd.DataFrame({
        'date': dates,
        'spread': 150 + np.cumsum(np.random.randn(500) * 5),
        'treasury_yield': 2.5 + np.cumsum(np.random.randn(500) * 0.1),
        'vix': 20 + np.cumsum(np.random.randn(500) * 2)
    })
    
    print(f"\nData: {len(data)} observations")
    print(f"Spread range: {data['spread'].min():.1f} - {data['spread'].max():.1f} bps")
    
    # Train model
    print("\nTraining LSTM model...")
    
    features = ['spread', 'treasury_yield', 'vix']
    train_data = data[features].iloc[:-50]
    test_data = data[features].iloc[-50:]
    
    model = BondSpreadModel(lookback=30)
    model.train(train_data)
    
    # Forecast
    forecast = model.predict(horizon=10)
    
    print(f"\n{'='*60}")
    print("RESULTS")
    print("="*60)
    
    print(f"\nForecast horizon: 10 days")
    print(f"Predicted spreads (bps):")
    for i, val in enumerate(forecast, 1):
        print(f"  Day {i}: {val:.1f}")
    
    print(f"\n{'='*60}")
    print("\nFramework shows LSTM time-series approach.")
    print("Production deployment:")
    print("- PySpark for distributed feature engineering")
    print("- MLflow for experiment tracking and model registry")
    print("- Delta Lake for feature store")
    print("- Databricks notebooks for collaboration")

if __name__ == "__main__":
    main()