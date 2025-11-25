"""
Tests for Portfolio Optimizer
"""

import unittest
import numpy as np
from portfolio_optimizer import PortfolioOptimizer


class TestPortfolioOptimizer(unittest.TestCase):
    
    def setUp(self):
        """Set up test fixtures."""
        self.returns = np.array([0.12, 0.18, 0.14, 0.10])
        
        corr = np.array([
            [1.00, 0.60, 0.55, 0.50],
            [0.60, 1.00, 0.65, 0.55],
            [0.55, 0.65, 1.00, 0.60],
            [0.50, 0.55, 0.60, 1.00]
        ])
        vols = np.array([0.25, 0.30, 0.28, 0.35])
        self.cov = np.outer(vols, vols) * corr
        
        self.optimizer = PortfolioOptimizer(self.returns, self.cov)
    
    def test_initialization(self):
        """Test optimizer initialization."""
        self.assertEqual(self.optimizer.n_assets, 4)
        self.assertEqual(len(self.optimizer.returns), 4)
    
    def test_mean_variance(self):
        """Test mean-variance optimization."""
        weights = self.optimizer.mean_variance(target_return=0.13)
        
        self.assertEqual(len(weights), 4)
        self.assertAlmostEqual(np.sum(weights), 1.0, places=5)
        self.assertTrue(all(w >= -0.01 for w in weights))
    
    def test_max_sharpe(self):
        """Test maximum Sharpe ratio optimization."""
        weights = self.optimizer.max_sharpe()
        
        self.assertEqual(len(weights), 4)
        self.assertAlmostEqual(np.sum(weights), 1.0, places=5)
        
        ret = weights @ self.returns
        vol = np.sqrt(weights @ self.cov @ weights)
        self.assertGreater(ret, self.optimizer.risk_free_rate)
    
    def test_efficient_frontier(self):
        """Test efficient frontier generation."""
        frontier = self.optimizer.efficient_frontier(n_points=10)
        
        self.assertGreater(len(frontier), 0)
        self.assertIn('return', frontier.columns)
        self.assertIn('volatility', frontier.columns)


if __name__ == '__main__':
    unittest.main()