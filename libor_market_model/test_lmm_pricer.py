"""
Tests for LIBOR Market Model
"""

import unittest
import numpy as np
from lmm_pricer import LIBORMarketModel


class TestLIBORMarketModel(unittest.TestCase):
    
    def setUp(self):
        """Set up test fixtures."""
        self.tenors = np.arange(0.5, 5.5, 0.5)
        self.lmm = LIBORMarketModel(
            self.tenors,
            initial_forwards=0.03,
            volatility=0.15,
            num_simulations=1000
        )
    
    def test_initialization(self):
        """Test LMM initialization."""
        self.assertEqual(self.lmm.num_rates, len(self.tenors) - 1)
        self.assertTrue(all(self.lmm.initial_forwards == 0.03))
    
    def test_correlation_matrix(self):
        """Test correlation matrix is valid."""
        corr = self.lmm.correlation_matrix
        
        # Symmetric
        self.assertTrue(np.allclose(corr, corr.T))
        
        # Diagonal is 1
        self.assertTrue(np.allclose(np.diag(corr), 1.0))
        
        # Positive semi-definite
        eigenvalues = np.linalg.eigvalsh(corr)
        self.assertTrue(all(eigenvalues >= -1e-10))
    
    def test_simulate(self):
        """Test forward rate simulation."""
        paths = self.lmm.simulate()
        
        self.assertEqual(paths.shape[0], 1000)
        self.assertEqual(paths.shape[2], self.lmm.num_rates)
        
        # All forwards should be positive
        self.assertTrue(np.all(paths > 0))
    
    def test_bermudan_pricing(self):
        """Test Bermudan swaption pricing."""
        self.lmm.simulate()
        
        price = self.lmm.price_bermudan_swaption_lsm(
            exercise_dates=[1.0, 2.0, 3.0],
            swap_maturity=5.0,
            strike=0.035,
            notional=1_000_000
        )
        
        self.assertGreater(price, 0)
        self.assertLess(price, 100_000)


if __name__ == '__main__':
    unittest.main()