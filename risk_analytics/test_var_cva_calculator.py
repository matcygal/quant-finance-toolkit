"""
Tests for Risk Analytics Module
"""

import unittest
import numpy as np
from var_cva_calculator import MonteCarloEngine, PortfolioRiskAnalyzer


class TestMonteCarloEngine(unittest.TestCase):
    
    def setUp(self):
        """Set up test fixtures."""
        self.engine = MonteCarloEngine(
            num_simulations=1000,
            time_horizon=1.0,
            num_steps=100,
            random_seed=42
        )
    
    def test_initialization(self):
        """Test engine initialization."""
        self.assertEqual(self.engine.params.num_simulations, 1000)
        self.assertEqual(self.engine.params.time_horizon, 1.0)
        self.assertTrue(self.engine.antithetic)
    
    def test_simulate_gbm(self):
        """Test GBM simulation."""
        paths = self.engine.simulate_gbm(spot=100.0, volatility=0.2)
        
        self.assertEqual(paths.shape[0], 1000)
        self.assertEqual(paths.shape[1], 101)
        self.assertTrue(np.all(paths[:, 0] == 100.0))
        self.assertTrue(np.all(paths > 0))


class TestPortfolioRiskAnalyzer(unittest.TestCase):
    
    def setUp(self):
        """Set up test fixtures."""
        self.engine = MonteCarloEngine(num_simulations=5000, random_seed=42)
        
        self.portfolio = {
            'positions': [
                {'asset': 'EQUITY', 'quantity': 10000, 'spot': 100.0, 'volatility': 0.25}
            ]
        }
        
        self.analyzer = PortfolioRiskAnalyzer(self.engine, self.portfolio)
    
    def test_simulate_portfolio(self):
        """Test portfolio simulation."""
        portfolio_values = self.analyzer.simulate_portfolio()
        
        self.assertEqual(len(portfolio_values), 5000)
        self.assertIsNotNone(self.analyzer.pnl_distribution)
    
    def test_calculate_var(self):
        """Test VaR calculation."""
        var_95 = self.analyzer.calculate_var(confidence=0.95)
        
        self.assertGreater(var_95, 0)
        self.assertIsInstance(var_95, float)
    
    def test_calculate_expected_shortfall(self):
        """Test ES calculation."""
        es_95 = self.analyzer.calculate_expected_shortfall(confidence=0.95)
        
        self.assertGreater(es_95, 0)
        
        # ES should be >= VaR
        var_95 = self.analyzer.calculate_var(confidence=0.95)
        self.assertGreaterEqual(es_95, var_95)


if __name__ == '__main__':
    unittest.main()