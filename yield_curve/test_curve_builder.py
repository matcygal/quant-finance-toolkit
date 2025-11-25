"""
Tests for Yield Curve Bootstrapper
"""

import unittest
import numpy as np
from curve_builder import CurveBootstrapper, Instrument


class TestCurveBootstrapper(unittest.TestCase):
    
    def setUp(self):
        """Set up test fixtures."""
        self.instruments = [
            Instrument('DEPOSIT', 0.25, 0.0450),
            Instrument('DEPOSIT', 0.5, 0.0475),
            Instrument('DEPOSIT', 1.0, 0.0495),
            Instrument('SWAP', 2.0, 0.0510),
            Instrument('SWAP', 5.0, 0.0535),
        ]
        
        self.bootstrapper = CurveBootstrapper(self.instruments)
    
    def test_initialization(self):
        """Test bootstrapper initialization."""
        self.assertEqual(len(self.bootstrapper.instruments), 5)
        self.assertEqual(self.bootstrapper.maturities, [])
    
    def test_bootstrap(self):
        """Test curve bootstrapping."""
        zero_rates = self.bootstrapper.bootstrap()
        
        self.assertEqual(len(zero_rates), 5)
        self.assertTrue(all(rate > 0 for rate in zero_rates))
        self.assertEqual(len(self.bootstrapper.maturities), 5)
    
    def test_discount_factor(self):
        """Test discount factor calculation."""
        self.bootstrapper.bootstrap()
        
        df_1y = self.bootstrapper.discount_factor(1.0)
        self.assertGreater(df_1y, 0)
        self.assertLess(df_1y, 1)
    
    def test_forward_rate(self):
        """Test forward rate calculation."""
        self.bootstrapper.bootstrap()
        
        fwd = self.bootstrapper.forward_rate(1.0, 2.0)
        self.assertGreater(fwd, 0)
    
    def test_par_rate(self):
        """Test par rate calculation."""
        self.bootstrapper.bootstrap()
        
        par = self.bootstrapper.par_rate(2.0)
        self.assertGreater(par, 0)
        self.assertLess(par, 0.10)


if __name__ == '__main__':
    unittest.main()