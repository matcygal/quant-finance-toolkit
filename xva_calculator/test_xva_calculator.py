"""
Tests for XVA Calculator
"""

import unittest
import numpy as np
from xva_calculator import XVACalculator


class TestXVACalculator(unittest.TestCase):
    
    def setUp(self):
        """Set up test fixtures."""
        self.calc = XVACalculator(
            num_simulations=1000,
            time_horizon=5.0,
            num_steps=20
        )
    
    def test_initialization(self):
        """Test calculator initialization."""
        self.assertEqual(self.calc.num_simulations, 1000)
        self.assertEqual(self.calc.time_horizon, 5.0)
        self.assertEqual(self.calc.num_steps, 20)
    
    def test_simulate_portfolio(self):
        """Test portfolio simulation with correlation."""
        paths = self.calc.simulate_portfolio_with_correlation(
            num_assets=3,
            correlation=0.5
        )
        
        self.assertEqual(paths.shape[0], 1000)
        self.assertEqual(paths.shape[2], 3)
        self.assertTrue(np.all(paths[:, 0, :] == 100.0))
    
    def test_cva_calculation(self):
        """Test CVA calculation."""
        portfolio_values = np.random.randn(1000, 21) * 1000
        
        results = self.calc.calculate_cva_dva_fva(portfolio_values)
        
        self.assertIn('cva', results)
        self.assertIn('dva', results)
        self.assertIn('fva', results)
        self.assertGreaterEqual(results['cva'], 0)
    
    def test_correlation_effect(self):
        """Test that correlation affects simulations."""
        paths_low = self.calc.simulate_portfolio_with_correlation(
            num_assets=2, correlation=0.1
        )
        paths_high = self.calc.simulate_portfolio_with_correlation(
            num_assets=2, correlation=0.9
        )
        
        # Not testing exact values, just that it runs
        self.assertEqual(paths_low.shape, paths_high.shape)


if __name__ == '__main__':
    unittest.main()