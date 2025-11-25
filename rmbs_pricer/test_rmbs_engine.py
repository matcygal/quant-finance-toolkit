"""
Tests for RMBS Cash Flow Engine
"""

import unittest
import numpy as np
from rmbs_engine import RMBSEngine, MortgagePool, RMBSTranche


class TestMortgagePool(unittest.TestCase):
    
    def test_initialization(self):
        """Test pool initialization."""
        pool = MortgagePool(
            balance=100_000_000,
            wac=0.045,
            wam=360
        )
        
        self.assertEqual(pool.initial_balance, 100_000_000)
        self.assertEqual(pool.wac, 0.045)
        self.assertEqual(pool.wam, 360)


class TestRMBSEngine(unittest.TestCase):
    
    def setUp(self):
        """Set up test fixtures."""
        pool = MortgagePool(
            balance=100_000_000,
            wac=0.045,
            wam=360
        )
        
        self.engine = RMBSEngine(pool)
        self.engine.add_tranche('Senior', 95_000_000, 0.03)
        self.engine.add_tranche('Equity', 5_000_000, 0.0)
    
    def test_add_tranche(self):
        """Test tranche addition."""
        self.assertEqual(len(self.engine.tranches), 2)
        self.assertEqual(self.engine.tranches[0].name, 'Senior')
    
    def test_run_scenario(self):
        """Test scenario execution."""
        result = self.engine.run_scenario(
            cpr=0.15,
            cdr=0.02,
            severity=0.30,
            months=120
        )
        
        self.assertIn('cash_flows', result)
        self.assertIn('total_losses', result)
        self.assertIn('avg_life', result)
        self.assertGreater(result['avg_life'], 0)
    
    def test_losses_calculation(self):
        """Test that losses are positive."""
        result = self.engine.run_scenario(
            cpr=0.10,
            cdr=0.03,
            severity=0.40
        )
        
        self.assertGreaterEqual(result['total_losses'], 0)


if __name__ == '__main__':
    unittest.main()