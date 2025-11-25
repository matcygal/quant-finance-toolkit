"""
Tests for Volatility Surface Calibrator
"""

import unittest
import numpy as np
from vol_surface_calibrator import SVIModel, DeepVolSurfaceCalibrator


class TestSVIModel(unittest.TestCase):
    
    def test_svi_variance(self):
        """Test SVI variance formula."""
        k = np.array([0.0, 0.1, -0.1])
        
        variance = SVIModel.svi_variance(
            k, a=0.04, b=0.1, rho=-0.3, m=0.0, sigma=0.1
        )
        
        self.assertEqual(len(variance), 3)
        self.assertTrue(all(v > 0 for v in variance))
    
    def test_arbitrage_free_check(self):
        """Test no-arbitrage condition checking."""
        # Valid parameters
        valid = SVIModel.check_arbitrage_free(
            a=0.04, b=0.1, rho=-0.3, m=0.0, sigma=0.1
        )
        self.assertTrue(valid)
        
        # Invalid: negative total variance
        invalid = SVIModel.check_arbitrage_free(
            a=-0.1, b=0.01, rho=0.0, m=0.0, sigma=0.1
        )
        self.assertFalse(invalid)


class TestDeepVolSurfaceCalibrator(unittest.TestCase):
    
    def setUp(self):
        """Set up test fixtures."""
        self.calibrator = DeepVolSurfaceCalibrator(spot=100.0, rate=0.03)
    
    def test_initialization(self):
        """Test calibrator initialization."""
        self.assertEqual(self.calibrator.spot, 100.0)
        self.assertEqual(self.calibrator.rate, 0.03)
    
    def test_calibrate_svi_slice(self):
        """Test SVI calibration."""
        strikes = np.array([80, 90, 100, 110, 120])
        
        # Create synthetic smile
        atm_vol = 0.20
        moneyness = np.log(strikes / 100)
        implied_vols = atm_vol - 0.15 * moneyness + 0.05 * moneyness**2
        
        params = self.calibrator.calibrate_svi_slice(
            strikes, implied_vols, maturity=1.0
        )
        
        self.assertIn('a', params)
        self.assertIn('b', params)
        self.assertIn('rho', params)
        
        # Check arbitrage-free
        is_valid = SVIModel.check_arbitrage_free(**params)
        self.assertTrue(is_valid)
    
    def test_predict_iv(self):
        """Test implied volatility prediction."""
        # First calibrate
        strikes = np.array([90, 100, 110])
        ivs = np.array([0.22, 0.20, 0.21])
        
        self.calibrator.calibrate_svi_slice(strikes, ivs, maturity=1.0)
        
        # Predict
        iv = self.calibrator.predict_iv(strike=105, maturity=1.0)
        
        self.assertGreater(iv, 0.15)
        self.assertLess(iv, 0.30)


if __name__ == '__main__':
    unittest.main()