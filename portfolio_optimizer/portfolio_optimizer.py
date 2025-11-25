"""
Portfolio Optimizer

Demonstrates convex optimization for portfolio construction.
Uses scipy for optimization framework.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize, LinearConstraint
from typing import Dict, Optional


class PortfolioOptimizer:
    """Portfolio optimization using mean-variance framework."""
    
    def __init__(self, expected_returns, cov_matrix, risk_free_rate=0.02):
        self.returns = np.array(expected_returns)
        self.cov = np.array(cov_matrix)
        self.n_assets = len(self.returns)
        self.risk_free_rate = risk_free_rate
        
    def mean_variance(self, target_return=None, risk_aversion=1.0):
        """
        Mean-variance optimization.
        
        Maximize: w'μ - λ/2 w'Σw
        Subject to: w'1 = 1, w >= 0
        """
        
        def objective(w):
            portfolio_return = w @ self.returns
            portfolio_var = w @ self.cov @ w
            return -(portfolio_return - risk_aversion * portfolio_var)
        
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        
        if target_return is not None:
            constraints.append({
                'type': 'eq',
                'fun': lambda w: w @ self.returns - target_return
            })
        
        bounds = [(0, 1) for _ in range(self.n_assets)]
        
        x0 = np.ones(self.n_assets) / self.n_assets
        result = minimize(objective, x0, method='SLSQP', 
                         bounds=bounds, constraints=constraints)
        
        return result.x
    
    def max_sharpe(self):
        """Maximize Sharpe ratio."""
        
        def neg_sharpe(w):
            ret = w @ self.returns
            vol = np.sqrt(w @ self.cov @ w)
            return -(ret - self.risk_free_rate) / vol if vol > 0 else 1e10
        
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        bounds = [(0, 1) for _ in range(self.n_assets)]
        x0 = np.ones(self.n_assets) / self.n_assets
        
        result = minimize(neg_sharpe, x0, method='SLSQP',
                         bounds=bounds, constraints=constraints)
        
        return result.x
    
    def efficient_frontier(self, n_points=50):
        """Generate efficient frontier."""
        
        min_ret = np.min(self.returns)
        max_ret = np.max(self.returns)
        target_returns = np.linspace(min_ret, max_ret, n_points)
        
        frontier = []
        for target in target_returns:
            try:
                weights = self.mean_variance(target_return=target, risk_aversion=0)
                ret = weights @ self.returns
                vol = np.sqrt(weights @ self.cov @ weights)
                frontier.append({'return': ret, 'volatility': vol, 'weights': weights})
            except:
                continue
        
        return pd.DataFrame(frontier)


def main():
    print("="*60)
    print("Portfolio Optimizer")
    print("="*60)
    
    # Sample data
    tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN']
    returns = np.array([0.12, 0.18, 0.14, 0.10])
    
    # Sample covariance matrix
    corr = np.array([
        [1.00, 0.60, 0.55, 0.50],
        [0.60, 1.00, 0.65, 0.55],
        [0.55, 0.65, 1.00, 0.60],
        [0.50, 0.55, 0.60, 1.00]
    ])
    vols = np.array([0.25, 0.30, 0.28, 0.35])
    cov = np.outer(vols, vols) * corr
    
    print(f"\nAssets: {', '.join(tickers)}")
    print(f"Expected Returns: {returns}")
    
    optimizer = PortfolioOptimizer(returns, cov)
    
    # Max Sharpe
    print(f"\n{'='*60}")
    print("Maximum Sharpe Ratio Portfolio")
    print("="*60)
    
    weights_sharpe = optimizer.max_sharpe()
    ret_sharpe = weights_sharpe @ returns
    vol_sharpe = np.sqrt(weights_sharpe @ cov @ weights_sharpe)
    sharpe = (ret_sharpe - 0.02) / vol_sharpe
    
    for ticker, weight in zip(tickers, weights_sharpe):
        print(f"{ticker}: {weight*100:.1f}%")
    
    print(f"\nExpected Return: {ret_sharpe*100:.2f}%")
    print(f"Volatility: {vol_sharpe*100:.2f}%")
    print(f"Sharpe Ratio: {sharpe:.2f}")
    
    print(f"\n{'='*60}")
    print("\nShows convex optimization framework.")
    print("Production would use Gurobi/CPLEX for large-scale MIP problems.")


if __name__ == "__main__":
    main()