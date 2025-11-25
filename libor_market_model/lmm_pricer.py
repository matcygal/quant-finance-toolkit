"""
LIBOR Market Model with Bermudan Swaption Pricing
================================================

Simplified framework demonstrating LMM and LSM concepts.

Author: Quantitative Analyst Candidate
Date: January 2025
"""

import numpy as np
from typing import List
import matplotlib.pyplot as plt


class LIBORMarketModel:
    """Simplified LIBOR Market Model implementation."""
    
    def __init__(self, tenors, initial_forwards=0.03, volatility=0.15, 
                 correlation_decay=0.1, num_simulations=10000):
        self.tenors = tenors
        self.num_rates = len(tenors) - 1
        self.initial_forwards = np.full(self.num_rates, initial_forwards)
        self.volatility = volatility
        self.correlation_decay = correlation_decay
        self.num_simulations = num_simulations
        self.num_steps = 100
        self.forward_paths = None
        
    def simulate(self):
        """Simulate correlated forward LIBOR rates."""
        dt = self.tenors[-1] / self.num_steps
        
        # Correlation matrix (exponential decay)
        corr = np.exp(-self.correlation_decay * 
                     np.abs(self.tenors[:-1, None] - self.tenors[None, :-1]))
        L_chol = np.linalg.cholesky(corr)
        
        # Initialize paths
        self.forward_paths = np.zeros((self.num_simulations, self.num_steps + 1, self.num_rates))
        self.forward_paths[:, 0, :] = self.initial_forwards
        
        # Simulate
        for t in range(1, self.num_steps + 1):
            Z = np.random.standard_normal((self.num_simulations, self.num_rates))
            Z_corr = Z @ L_chol.T
            
            self.forward_paths[:, t, :] = self.forward_paths[:, t-1, :] * np.exp(
                -0.5 * self.volatility**2 * dt + self.volatility * np.sqrt(dt) * Z_corr
            )
        
        return self.forward_paths
    
    def price_bermudan_swaption(self, exercise_dates, swap_maturity, strike, notional=1e6):
        """Price Bermudan swaption using Longstaff-Schwartz LSM."""
        if self.forward_paths is None:
            self.simulate()
        
        # Map to steps
        exercise_steps = [int(d / self.tenors[-1] * self.num_steps) for d in exercise_dates]
        
        # Calculate payoffs
        num_ex = len(exercise_dates)
        payoffs = np.zeros((self.num_simulations, num_ex))
        
        for i, step in enumerate(exercise_steps):
            forwards = np.mean(self.forward_paths[:, step, :], axis=1)
            years_left = swap_maturity - exercise_dates[i]
            swap_val = notional * (strike - forwards) * years_left
            payoffs[:, i] = np.maximum(swap_val, 0)
        
        # LSM backward induction
        continuation = payoffs[:, -1]
        
        for i in range(num_ex - 2, -1, -1):
            itm = payoffs[:, i] > 0
            if np.sum(itm) > 10:
                X = self.forward_paths[itm, exercise_steps[i], 0]
                Y = continuation[itm]
                
                # Regression basis
                basis = np.column_stack([np.ones_like(X), X, X**2])
                coeffs = np.linalg.lstsq(basis, Y, rcond=None)[0]
                cont_pred = basis @ coeffs
                
                # Exercise decision
                exercise = payoffs[itm, i] > cont_pred
                continuation[itm] = np.where(exercise, payoffs[itm, i], cont_pred)
        
        # Discounted expectation
        price = np.mean(continuation) * np.exp(-0.03 * exercise_dates[0])
        return price


def main():
    print("="*80)
    print("LIBOR Market Model - Bermudan Swaption Pricer (Extremely Hard)")
    print("="*80)
    
    tenors = np.arange(0.5, 10.5, 0.5)
    
    print(f"\nSimulating {len(tenors)-1} forward rates...")
    lmm = LIBORMarketModel(tenors, num_simulations=20000)
    lmm.simulate()
    
    print("Pricing Bermudan swaption with LSM algorithm...")
    price = lmm.price_bermudan_swaption(
        exercise_dates=[1.0, 2.0, 3.0, 4.0, 5.0],
        swap_maturity=10.0,
        strike=0.035,
        notional=1e6
    )
    
    print(f"\n{'='*80}")
    print("RESULTS")
    print("="*80)
    print(f"Bermudan Swaption Price: ${price:,.2f}")
    print(f"Price as % of Notional: {price/1e6*100:.3f}%")
    print("="*80)
    print("\nThis demonstrates:")
    print("- Multi-dimensional stochastic simulation")
    print("- Correlated forward rate modeling")
    print("- Longstaff-Schwartz LSM algorithm")
    print("- Complex derivative pricing")


if __name__ == "__main__":
    main()