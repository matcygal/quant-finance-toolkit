"""
Tests for CLO Analyzer
"""

import unittest
import numpy as np
from clo_analyzer import CLOAnalyzer, LoanPortfolio


class TestLoanPortfolio(unittest.TestCase):
    
    def test_initialization(self):
        """Test portfolio initialization."""
        loans = [
            {'balance': 10_000_000, 'spread': 0.045, 'rating': 'B'},
            {'balance': 15_000_000, 'spread': 0.050, 'rating': 'B-'}
        ]
        
        portfolio = LoanPortfolio(loans)
        
        self.assertEqual(portfolio.total_balance, 25_000_000)
        self.assertGreater(portfolio.weighted_spread, 0)


class TestCLOAnalyzer(unittest.TestCase):
    
    def setUp(self):
        """Set up test fixtures."""
        loans = [
            {'balance': 10_000_000, 'spread': 0.045, 'rating': 'B'},
            {'balance': 15_000_000, 'spread': 0.050, 'rating': 'B-'},
            {'balance': 20_000_000, 'spread': 0.042, 'rating': 'BB'}
        ] * 3
        
        self.portfolio = LoanPortfolio(loans)
        self.clo = CLOAnalyzer(self.portfolio)
        self.clo.add_tranche('AAA', 120_000_000, 0.015)
        self.clo.add_tranche('BBB', 10_000_000, 0.045)
        self.clo.add_tranche('Equity', 5_000_000, 0.0)
    
    def test_add_tranche(self):
        """Test tranche addition."""
        self.assertEqual(len(self.clo.tranches), 3)
        self.assertEqual(self.clo.tranches[0].rating, 'AAA')
    
    def test_run_scenario(self):
        """Test scenario execution."""
        result = self.clo.run_scenario(
            default_rate=0.03,
            recovery_rate=0.70,
            periods=12
        )
        
        self.assertIn('par_coverage', result)
        self.assertIn('interest_coverage', result)
        self.assertIn('total_defaults', result)
        self.assertGreater(result['par_coverage'], 0)
    
    def test_coverage_tests(self):
        """Test coverage ratio calculations."""
        result = self.clo.run_scenario(default_rate=0.01, recovery_rate=0.80)
        
        self.assertIsInstance(result['par_test_pass'], bool)
        self.assertIsInstance(result['ic_test_pass'], bool)


if __name__ == '__main__':
    unittest.main()