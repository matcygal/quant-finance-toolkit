"""
Tests for Bond Spread Predictor
"""

import unittest
import numpy as np
import pandas as pd
from bond_spread_predictor import BondSpreadModel


class TestBondSpreadModel(unittest.TestCase):
    
    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        dates = pd.date_range('2020-01-01', periods=200, freq='D')
        
        self.data = pd.DataFrame({
            'spread': 150 + np.cumsum(np.random.randn(200) * 5),
            'treasury_yield': 2.5 + np.cumsum(np.random.randn(200) * 0.1),
            'vix': 20 + np.cumsum(np.random.randn(200) * 2)
        })
        
        self.model = BondSpreadModel(lookback=30)
    
    def test_initialization(self):
        """Test model initialization."""
        self.assertEqual(self.model.lookback, 30)
        self.assertIsNone(self.model.model)
    
    def test_create_sequences(self):
        """Test sequence creation for LSTM."""
        X, y = self.model.create_sequences(self.data)
        
        expected_samples = len(self.data) - self.model.lookback
        self.assertEqual(len(X), expected_samples)
        self.assertEqual(len(y), expected_samples)
        self.assertEqual(X.shape[1], self.model.lookback)
    
    def test_train(self):
        """Test model training."""
        self.model.train(self.data)
        
        self.assertIsNotNone(self.model.model)
        self.assertTrue(self.model.model.get('trained'))
        self.assertIn('mean', self.model.scaler_params)
        self.assertIn('std', self.model.scaler_params)
    
    def test_predict(self):
        """Test prediction."""
        self.model.train(self.data)
        
        forecast = self.model.predict(horizon=10)
        
        self.assertEqual(len(forecast), 10)
        self.assertTrue(all(np.isfinite(forecast)))
    
    def test_predict_without_training(self):
        """Test that predict fails without training."""
        with self.assertRaises(ValueError):
            self.model.predict(horizon=5)


if __name__ == '__main__':
    unittest.main()