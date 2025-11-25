"""
Unit Tests for Black-Scholes Option Pricing Model
=================================================

Author: Quantitative Analyst Candidate
Date: January 2025
"""

import unittest
import numpy as np
from black_scholes import BlackScholesModel


class TestBlackScholesModel(unittest.TestCase):
    """Test cases for Black-Scholes option pricing model."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Standard test parameters
        self.spot = 100.0
        self.strike = 100.0
        self.time_to_expiry = 1.0
        self.risk_free_rate = 0.05
        self.volatility = 0.2
        
        self.model = BlackScholesModel(
            self.spot,
            self.strike,
            self.time_to_expiry,
            self.risk_free_rate,
            self.volatility
        )
    
    def test_initialization(self):
        """Test model initialization."""
        self.assertEqual(self.model.spot, 100.0)
        self.assertEqual(self.model.strike, 100.0)
        self.assertEqual(self.model.time_to_expiry, 1.0)
        self.assertEqual(self.model.risk_free_rate, 0.05)
        self.assertEqual(self.model.volatility, 0.2)
    
    def test_invalid_parameters(self):
        """Test that invalid parameters raise ValueError."""
        with self.assertRaises(ValueError):
            BlackScholesModel(-100, 100, 1.0, 0.05, 0.2)  # Negative spot
        
        with self.assertRaises(ValueError):
            BlackScholesModel(100, -100, 1.0, 0.05, 0.2)  # Negative strike
        
        with self.assertRaises(ValueError):
            BlackScholesModel(100, 100, -1.0, 0.05, 0.2)  # Negative time
        
        with self.assertRaises(ValueError):
            BlackScholesModel(100, 100, 1.0, 0.05, -0.2)  # Negative volatility
    
    def test_call_price_atm(self):
        """Test call option price for at-the-money option."""
        call_price = self.model.call_price()
        # ATM call should be worth approximately S * N(0.5) - K * e^(-rT) * N(0.5)
        # for small volatility and rate
        self.assertGreater(call_price, 0)
        self.assertLess(call_price, self.spot)
    
    def test_put_price_atm(self):
        """Test put option price for at-the-money option."""
        put_price = self.model.put_price()
        self.assertGreater(put_price, 0)
        self.assertLess(put_price, self.strike)
    
    def test_put_call_parity(self):
        """Test put-call parity: C - P = S - K*e^(-rT)."""
        call_price = self.model.call_price()
        put_price = self.model.put_price()
        
        lhs = call_price - put_price
        rhs = self.spot - self.strike * np.exp(-self.risk_free_rate * self.time_to_expiry)
        
        self.assertAlmostEqual(lhs, rhs, places=10)
    
    def test_greeks_delta_range(self):
        """Test that delta is between 0 and 1 for call options."""
        greeks = self.model.greeks()
        self.assertGreaterEqual(greeks['delta'], 0)
        self.assertLessEqual(greeks['delta'], 1)
    
    def test_greeks_gamma_positive(self):
        """Test that gamma is positive."""
        greeks = self.model.greeks()
        self.assertGreater(greeks['gamma'], 0)
    
    def test_greeks_vega_positive(self):
        """Test that vega is positive."""
        greeks = self.model.greeks()
        self.assertGreater(greeks['vega'], 0)
    
    def test_deep_itm_call(self):
        """Test deep in-the-money call option."""
        # Spot much higher than strike
        model_itm = BlackScholesModel(150, 100, 1.0, 0.05, 0.2)
        call_price = model_itm.call_price()
        
        # Deep ITM call should be worth approximately S - K*e^(-rT)
        intrinsic_value = 150 - 100 * np.exp(-0.05 * 1.0)
        self.assertGreater(call_price, intrinsic_value)
    
    def test_deep_otm_call(self):
        """Test deep out-of-the-money call option."""
        # Spot much lower than strike
        model_otm = BlackScholesModel(50, 100, 1.0, 0.05, 0.2)
        call_price = model_otm.call_price()
        
        # Deep OTM call should be worth very little
        self.assertLess(call_price, 5.0)
    
    def test_implied_volatility_recovery(self):
        """Test that implied volatility recovers input volatility."""
        call_price = self.model.call_price()
        
        # Calculate implied volatility from the call price
        implied_vol = self.model.implied_volatility(call_price, 'call')
        
        self.assertAlmostEqual(implied_vol, self.volatility, places=4)
    
    def test_zero_time_call(self):
        """Test call option at expiry."""
        # Very short time to expiry
        model_expiry = BlackScholesModel(105, 100, 0.001, 0.05, 0.2)
        call_price = model_expiry.call_price()
        
        # Should be close to max(S - K, 0)
        intrinsic = max(105 - 100, 0)
        self.assertAlmostEqual(call_price, intrinsic, places=0)
    
    def test_increasing_volatility_increases_price(self):
        """Test that higher volatility increases option prices."""
        model_low_vol = BlackScholesModel(100, 100, 1.0, 0.05, 0.1)
        model_high_vol = BlackScholesModel(100, 100, 1.0, 0.05, 0.3)
        
        self.assertLess(model_low_vol.call_price(), model_high_vol.call_price())
        self.assertLess(model_low_vol.put_price(), model_high_vol.put_price())


if __name__ == '__main__':
    unittest.main()