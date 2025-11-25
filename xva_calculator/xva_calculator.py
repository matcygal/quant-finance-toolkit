"""
Multi-Asset XVA Calculator with Dynamic Hedging
==============================================

This is a simplified framework demonstrating XVA calculations.
A full production implementation would be significantly more complex.

Author: Quantitative Analyst Candidate
Date: January 2025
"""

import numpy as np
from scipy.stats import norm
from scipy.linalg import cholesky
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt

class XVACalculator:
    """
    Simplified XVA calculator demonstrating key concepts.
    
    In production, this would integrate with:
    - Market data feeds
    - Risk systems
    - Collateral management
    - Regulatory reporting
    """
    
    def __init__(self, num_simulations=10000, time_horizon=10.0, num_steps=40):
        self.num_simulations = num_simulations
        self.time_horizon = time_horizon
        self.num_steps = num_steps
        self.dt = time_horizon / num_steps
        
    def simulate_portfolio_with_correlation(
        self, 
        num_assets=3, 
        correlation=0.5
    ) -> np.ndarray:
        """Simulate correlated asset paths using Cholesky decomposition."""
        # Correlation matrix
        corr_matrix = np.full((num_assets, num_assets), correlation)
        np.fill_diagonal(corr_matrix, 1.0)
        
        # Cholesky decomposition
        L = cholesky(corr_matrix, lower=True)
        
        # Simulate paths
        paths = np.zeros((self.num_simulations, self.num_steps + 1, num_assets))
        paths[:, 0, :] = 100.0  # Initial value
        
        for t in range(1, self.num_steps + 1):
            Z = np.random.standard_normal((self.num_simulations, num_assets))
            Z_corr = Z @ L.T
            
            for asset in range(num_assets):
                drift = 0.05
                vol = 0.25
                paths[:, t, asset] = paths[:, t-1, asset] * np.exp(
                    (drift - 0.5*vol**2)*self.dt + vol*np.sqrt(self.dt)*Z_corr[:, asset]
                )
        
        return paths
    
    def calculate_cva_dva_fva(
        self, 
        portfolio_values: np.ndarray,
        counterparty_hazard=0.02,
        own_hazard=0.005,
        lgd=0.6,
        funding_spread=0.005
    ) -> Dict[str, float]:
        """
        Calculate CVA, DVA, and FVA.
        
        This is a simplified calculation. Production systems would include:
        - Netting set calculations
        - Collateral simulation
        - Wrong-way risk
        - CSA terms
        - Multiple netting sets
        """
        results = {}
        risk_free_rate = 0.03
        
        # Calculate exposures
        positive_exposure = np.maximum(portfolio_values, 0)
        negative_exposure = np.maximum(-portfolio_values, 0)
        
        # CVA calculation
        cva = 0.0
        for t in range(1, self.num_steps + 1):
            time = t * self.dt
            time_prev = (t-1) * self.dt
            
            ee = np.mean(positive_exposure[:, t])
            df = np.exp(-risk_free_rate * time)
            
            surv = np.exp(-counterparty_hazard * time)
            surv_prev = np.exp(-counterparty_hazard * time_prev)
            pd = surv_prev - surv
            
            cva += lgd * ee * df * pd
        
        results['cva'] = cva
        
        # DVA calculation
        dva = 0.0
        for t in range(1, self.num_steps + 1):
            time = t * self.dt
            time_prev = (t-1) * self.dt
            
            nee = np.mean(negative_exposure[:, t])
            df = np.exp(-risk_free_rate * time)
            
            surv = np.exp(-own_hazard * time)
            surv_prev = np.exp(-own_hazard * time_prev)
            pd = surv_prev - surv
            
            dva += lgd * nee * df * pd
        
        results['dva'] = dva
        
        # FVA calculation (simplified)
        fva = 0.0
        for t in range(1, self.num_steps + 1):
            time = t * self.dt
            ee = np.mean(positive_exposure[:, t])
            nee = np.mean(negative_exposure[:, t])
            df = np.exp(-risk_free_rate * time)
            
            fva += (ee * funding_spread - nee * funding_spread * 0.5) * df * self.dt
        
        results['fva'] = fva
        results['total_xva'] = cva - dva + fva
        
        return results

def main():
    print("="*80)
    print("Multi-Asset XVA Calculator (Very Hard Level)")
    print("="*80)
    print("\nThis demonstrates advanced concepts:")
    print("- Correlated multi-asset simulation")
    print("- CVA/DVA/FVA calculations")
    print("- Exposure aggregation")
    print("\nNote: Production systems would be significantly more complex")
    print("="*80)
    
    calc = XVACalculator(num_simulations=50000)
    
    # Simulate portfolio
    print("\nSimulating correlated 3-asset portfolio...")
    asset_paths = calc.simulate_portfolio_with_correlation(num_assets=3, correlation=0.6)
    
    # Portfolio values (sum of all positions)
    portfolio_values = np.sum(asset_paths, axis=2) - 300.0  # Net of initial value
    
    # Calculate XVA
    print("Calculating XVA metrics...")
    xva_results = calc.calculate_cva_dva_fva(portfolio_values)
    
    print("\n" + "="*80)
    print("XVA RESULTS")
    print("="*80)
    print(f"CVA (Credit Valuation Adjustment): ${xva_results['cva']:,.2f}")
    print(f"DVA (Debit Valuation Adjustment):  ${xva_results['dva']:,.2f}")
    print(f"FVA (Funding Valuation Adjustment): ${xva_results['fva']:,.2f}")
    print(f"Total XVA Impact: ${xva_results['total_xva']:,.2f}")
    print("="*80)

if __name__ == "__main__":
    main()