"""
Deep Learning Volatility Surface Calibration with SVI
====================================================

Framework demonstrating ML-based volatility surface calibration.
Requires TensorFlow/PyTorch for production use.

Author: Quantitative Analyst Candidate
Date: January 2025
"""

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from typing import Dict, Tuple
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


class SVIModel:
    """Stochastic Volatility Inspired (SVI) parametric model."""
    
    @staticmethod
    def svi_variance(k, a, b, rho, m, sigma):
        """
        SVI total variance formula.
        
        w(k) = a + b[ρ(k-m) + sqrt((k-m)² + σ²)]
        """
        return a + b * (rho * (k - m) + np.sqrt((k - m)**2 + sigma**2))
    
    @staticmethod
    def check_arbitrage_free(a, b, rho, m, sigma):
        """Check SVI no-arbitrage conditions."""
        # Condition 1: a + b*sigma*sqrt(1-rho²) >= 0
        cond1 = a + b * sigma * np.sqrt(1 - rho**2) >= 0
        
        # Condition 2: b(1 + |rho|) < 4
        cond2 = b * (1 + abs(rho)) < 4
        
        return cond1 and cond2


class DeepVolSurfaceCalibrator:
    """
    Simplified volatility surface calibrator using SVI.
    
    Note: Production version would use TensorFlow/PyTorch for neural networks.
    This demonstrates the mathematical framework.
    """
    
    def __init__(self, spot=100.0, rate=0.03):
        self.spot = spot
        self.rate = rate
        self.svi_params = {}
        
    def black_scholes_iv(self, price, strike, maturity, option_type='call'):
        """Calculate implied volatility using Newton-Raphson."""
        sigma = 0.2  # Initial guess
        
        for _ in range(100):
            d1 = (np.log(self.spot/strike) + (self.rate + 0.5*sigma**2)*maturity) / (sigma*np.sqrt(maturity))
            d2 = d1 - sigma*np.sqrt(maturity)
            
            if option_type == 'call':
                bs_price = self.spot*norm.cdf(d1) - strike*np.exp(-self.rate*maturity)*norm.cdf(d2)
                vega = self.spot * norm.pdf(d1) * np.sqrt(maturity)
            
            diff = bs_price - price
            
            if abs(diff) < 1e-6:
                return sigma
            
            if vega > 1e-10:
                sigma = sigma - diff / vega
            
            if sigma <= 0:
                sigma = 0.01
        
        return sigma
    
    def calibrate_svi_slice(self, strikes, implied_vols, maturity):
        """
        Calibrate SVI parameters for a single maturity slice.
        
        Uses optimization to fit SVI model to market implied volatilities.
        """
        # Log-moneyness
        forward = self.spot * np.exp(self.rate * maturity)
        k = np.log(strikes / forward)
        
        # Total variance
        w_market = implied_vols**2 * maturity
        
        def objective(params):
            a, b, rho, m, sigma = params
            
            # SVI variance
            w_svi = SVIModel.svi_variance(k, a, b, rho, m, sigma)
            
            # MSE loss
            mse = np.mean((w_market - w_svi)**2)
            
            # Arbitrage penalty
            if not SVIModel.check_arbitrage_free(a, b, rho, m, sigma):
                mse += 1000  # Large penalty
            
            return mse
        
        # Initial guess
        x0 = [0.04, 0.1, -0.3, 0.0, 0.1]
        
        # Bounds for parameters
        bounds = [
            (0.001, 0.5),    # a > 0
            (0.001, 1.0),    # b > 0
            (-0.999, 0.999), # |rho| < 1
            (-0.5, 0.5),     # m
            (0.01, 1.0)      # sigma > 0
        ]
        
        # Optimize
        result = minimize(objective, x0, method='L-BFGS-B', bounds=bounds)
        
        svi_params = {
            'a': result.x[0],
            'b': result.x[1],
            'rho': result.x[2],
            'm': result.x[3],
            'sigma': result.x[4]
        }
        
        self.svi_params[maturity] = svi_params
        return svi_params
    
    def predict_iv(self, strike, maturity):
        """Predict implied volatility for given strike and maturity."""
        if maturity not in self.svi_params:
            # Use nearest calibrated maturity
            nearest_mat = min(self.svi_params.keys(), key=lambda x: abs(x - maturity))
            params = self.svi_params[nearest_mat]
        else:
            params = self.svi_params[maturity]
        
        forward = self.spot * np.exp(self.rate * maturity)
        k = np.log(strike / forward)
        
        w = SVIModel.svi_variance(k, **params)
        iv = np.sqrt(w / maturity)
        
        return iv
    
    def plot_surface(self, strikes, maturities):
        """Plot 3D volatility surface."""
        K, T = np.meshgrid(strikes, maturities)
        IV = np.zeros_like(K)
        
        for i, mat in enumerate(maturities):
            for j, strike in enumerate(strikes):
                IV[i, j] = self.predict_iv(strike, mat)
        
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        surf = ax.plot_surface(K, T, IV*100, cmap='viridis', alpha=0.8)
        
        ax.set_xlabel('Strike', fontsize=12)
        ax.set_ylabel('Maturity (years)', fontsize=12)
        ax.set_zlabel('Implied Volatility (%)', fontsize=12)
        ax.set_title('Volatility Surface (SVI Calibration)', fontsize=14, fontweight='bold')
        
        plt.colorbar(surf, shrink=0.5)
        plt.tight_layout()
        plt.savefig('vol_surface.png', dpi=300)
        print("Volatility surface saved to vol_surface.png")


def main():
    print("="*80)
    print("Deep Learning Volatility Surface Calibration (Hardest Level)")
    print("="*80)
    print("\nThis demonstrates cutting-edge concepts:")
    print("- SVI parametric model for volatility surfaces")
    print("- No-arbitrage constraint enforcement")
    print("- Multi-dimensional optimization")
    print("- Surface interpolation and extrapolation")
    print("\nNote: Production systems would use neural networks (TensorFlow/PyTorch)")
    print("="*80)
    
    # Initialize calibrator
    calibrator = DeepVolSurfaceCalibrator(spot=100.0, rate=0.03)
    
    # Synthetic market data (simulating volatility smile)
    print("\nCalibrating SVI model to market data...")
    
    maturities = [0.25, 0.5, 1.0, 2.0]
    
    for T in maturities:
        strikes = np.array([80, 90, 95, 100, 105, 110, 120])
        
        # Synthetic volatility smile (realistic shape)
        atm_vol = 0.20
        skew = 0.15
        moneyness = np.log(strikes / 100)
        
        implied_vols = atm_vol - skew * moneyness + 0.05 * moneyness**2
        
        # Calibrate SVI
        params = calibrator.calibrate_svi_slice(strikes, implied_vols, T)
        
        print(f"\nMaturity {T}Y:")
        print(f"  a={params['a']:.4f}, b={params['b']:.4f}, ρ={params['rho']:.4f}")
        print(f"  m={params['m']:.4f}, σ={params['sigma']:.4f}")
        print(f"  Arbitrage-free: {SVIModel.check_arbitrage_free(**params)}")
    
    # Generate volatility surface
    print("\nGenerating full volatility surface...")
    strikes_grid = np.linspace(70, 130, 30)
    maturities_grid = np.linspace(0.1, 2.5, 20)
    
    calibrator.plot_surface(strikes_grid, maturities_grid)
    
    print("\n" + "="*80)
    print("ADVANCED FEATURES (Framework Only)")
    print("="*80)
    print("Production implementation would include:")
    print("- Neural network architecture for real-time calibration")
    print("- Automatic differentiation for Greeks")
    print("- Physics-informed neural networks (PINN)")
    print("- Transfer learning across underlyings")
    print("- Model validation and backtesting")
    print("- GPU acceleration")
    print("="*80)


if __name__ == "__main__":
    main()