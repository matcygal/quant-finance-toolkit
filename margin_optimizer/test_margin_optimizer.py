"""
Tests for Margin Optimizer
"""

import unittest
import numpy as np
import pandas as pd
from margin_optimizer import MarginOptimizer


class TestMarginOptimizer(unittest.TestCase):
    
    def setUp(self):
        """Set up test fixtures."""
        self.positions = [
            {'type': 'IRS', 'notional': 100_000_000, 'tenor': 5, 'direction': 'pay'},
            {'type': 'IRS', 'notional': 80_000_000, 'tenor': 5, 'direction': 'receive'},
            {'type': 'IRS', 'notional': 50_000_000, 'tenor': 10, 'direction': 'pay'},
        ]
        
        self.optimizer = MarginOptimizer(self.positions)
    
    def test_initialization(self):
        """Test optimizer initialization."""
        self.assertEqual(len(self.optimizer.positions), 3)
        self.assertIsInstance(self.optimizer.positions, pd.DataFrame)
    
    def test_calculate_margin(self):
        """Test margin calculation."""
        margin, netted = self.optimizer.calculate_margin(self.optimizer.positions)
        
        self.assertGreater(margin, 0)
        self.assertIsInstance(netted, dict)
    
    def test_optimize_margin(self):
        """Test margin optimization."""
        result = self.optimizer.optimize_margin()
        
        self.assertIn('margin_before', result)
        self.assertIn('margin_after', result)
        self.assertIn('savings', result)
        
        # Margin after should be <= margin before
        self.assertLessEqual(result['margin_after'], result['margin_before'])
    
    def test_netting_benefit(self):
        """Test that netting reduces margin."""
        # Offsetting positions should reduce margin
        positions_offsetting = [
            {'type': 'IRS', 'notional': 100_000_000, 'tenor': 5, 'direction': 'pay'},
            {'type': 'IRS', 'notional': 100_000_000, 'tenor': 5, 'direction': 'receive'},
        ]
        
        optimizer_offset = MarginOptimizer(positions_offsetting)
        margin, _ = optimizer_offset.calculate_margin(optimizer_offset.positions)
        
        # Should be close to zero due to netting
        self.assertLess(margin, 500_000)


if __name__ == '__main__':
    unittest.main()