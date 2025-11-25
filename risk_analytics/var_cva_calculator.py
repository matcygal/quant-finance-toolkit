"""
Monte Carlo Value at Risk and CVA Calculator
============================================

Advanced risk analytics implementation featuring:
- Monte Carlo simulation with multiple stochastic models
- VaR and Expected Shortfall calculation
- Credit Valuation Adjustment (CVA)
- Variance reduction techniques
- Parallel processing optimization

Author: Quantitative Analyst Candidate
Date: January 2025
"""

import numpy as np
from scipy.stats import norm
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import matplotlib.pyplot as plt
from multiprocessing import Pool, cpu_count
import pandas as pd


class StochasticModel(Enum):
    """Stochastic process models for asset simulation."""
    GBM = "GBM"  # Geometric Brownian Motion
    HESTON = "HESTON"  # Heston Stochastic Volatility
    JUMP_DIFFUSION = "JUMP_DIFFUSION"  # Merton Jump-Diffusion


@dataclass
class SimulationParameters:
    """
    Parameters for Monte Carlo simulation.
    
    Attributes:
        num_simulations: Number of Monte Carlo paths
        time_horizon: Time horizon in years
        num_steps: Number of time steps
        risk_free_rate: Risk-free interest rate
    """
    num_simulations: int
    time_horizon: float
    num_steps: int
    risk_free_rate: float = 0.05


class MonteCarloEngine:
    """
    Monte Carlo simulation engine for risk calculations.
    
    Supports multiple stochastic models and variance reduction techniques.
    """
    
    def __init__(
        self,
        num_simulations: int = 100000,
        time_horizon: float = 1.0,
        num_steps: int = 252,
        risk_free_rate: float = 0.05,
        random_seed: Optional[int] = None,
        antithetic: bool = True,
        parallel: bool = False
    ):
        """Initialize Monte Carlo engine."""
        self.params = SimulationParameters(
            num_simulations=num_simulations,
            time_horizon=time_horizon,
            num_steps=num_steps,
            risk_free_rate=risk_free_rate
        )
        self.random_seed = random_seed
        self.antithetic = antithetic
        self.parallel = parallel
        
        if random_seed:
            np.random.seed(random_seed)
    
    def simulate_gbm(
        self,
        spot: float,
        volatility: float,
        drift: Optional[float] = None
    ) -> np.ndarray:
        """
        Simulate Geometric Brownian Motion.
        
        dS = μS dt + σS dW
        
        Args:
            spot: Initial asset price
            volatility: Volatility (σ)
            drift: Drift rate (μ), defaults to risk_free_rate
            
        Returns:
            np.ndarray: Simulated paths (num_simulations x num_steps)
        """
        if drift is None:
            drift = self.params.risk_free_rate
        
        dt = self.params.time_horizon / self.params.num_steps
        
        # Generate random numbers
        if self.antithetic:
            half_sims = self.params.num_simulations // 2
            Z = np.random.standard_normal((half_sims, self.params.num_steps))
            Z = np.vstack([Z, -Z])  # Antithetic variates
        else:
            Z = np.random.standard_normal((self.params.num_simulations, self.params.num_steps))
        
        # Simulate paths
        paths = np.zeros((self.params.num_simulations, self.params.num_steps + 1))
        paths[:, 0] = spot
        
        for t in range(1, self.params.num_steps + 1):
            paths[:, t] = paths[:, t-1] * np.exp(
                (drift - 0.5 * volatility**2) * dt + 
                volatility * np.sqrt(dt) * Z[:, t-1]
            )
        
        return paths
    
    def simulate_heston(
        self,
        spot: float,
        v0: float,
        kappa: float,
        theta: float,
        sigma_v: float,
        rho: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simulate Heston Stochastic Volatility model.
        
        dS = μS dt + √v S dW₁
        dv = κ(θ - v)dt + σᵥ √v dW₂
        
        Args:
            spot: Initial asset price
            v0: Initial variance
            kappa: Mean reversion speed
            theta: Long-term variance
            sigma_v: Volatility of variance
            rho: Correlation between asset and variance
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: (price paths, variance paths)
        """
        dt = self.params.time_horizon / self.params.num_steps
        
        # Correlated random numbers
        Z1 = np.random.standard_normal((self.params.num_simulations, self.params.num_steps))
        Z2_indep = np.random.standard_normal((self.params.num_simulations, self.params.num_steps))
        Z2 = rho * Z1 + np.sqrt(1 - rho**2) * Z2_indep
        
        # Initialize paths
        S = np.zeros((self.params.num_simulations, self.params.num_steps + 1))
        v = np.zeros((self.params.num_simulations, self.params.num_steps + 1))
        S[:, 0] = spot
        v[:, 0] = v0
        
        # Euler-Maruyama discretization with full truncation
        for t in range(1, self.params.num_steps + 1):
            v[:, t] = np.maximum(
                v[:, t-1] + kappa * (theta - v[:, t-1]) * dt + 
                sigma_v * np.sqrt(np.maximum(v[:, t-1], 0)) * np.sqrt(dt) * Z2[:, t-1],
                0
            )
            
            S[:, t] = S[:, t-1] * np.exp(
                (self.params.risk_free_rate - 0.5 * v[:, t-1]) * dt +
                np.sqrt(np.maximum(v[:, t-1], 0)) * np.sqrt(dt) * Z1[:, t-1]
            )
        
        return S, v
    
    def simulate_jump_diffusion(
        self,
        spot: float,
        volatility: float,
        jump_intensity: float,
        jump_mean: float,
        jump_std: float
    ) -> np.ndarray:
        """
        Simulate Jump-Diffusion (Merton) model.
        
        dS = μS dt + σS dW + S(J-1)dN
        
        Args:
            spot: Initial asset price
            volatility: Diffusion volatility (σ)
            jump_intensity: Jump arrival rate (λ)
            jump_mean: Mean of jump size (log-normal)
            jump_std: Std of jump size (log-normal)
            
        Returns:
            np.ndarray: Simulated paths
        """
        dt = self.params.time_horizon / self.params.num_steps
        
        # Diffusion component
        Z = np.random.standard_normal((self.params.num_simulations, self.params.num_steps))
        
        # Jump component (Poisson process)
        jumps = np.random.poisson(jump_intensity * dt, 
                                  (self.params.num_simulations, self.params.num_steps))
        jump_sizes = np.random.normal(jump_mean, jump_std, 
                                      (self.params.num_simulations, self.params.num_steps))
        
        # Simulate paths
        paths = np.zeros((self.params.num_simulations, self.params.num_steps + 1))
        paths[:, 0] = spot
        
        for t in range(1, self.params.num_steps + 1):
            # Diffusion part
            diffusion = (self.params.risk_free_rate - 0.5 * volatility**2) * dt + \
                       volatility * np.sqrt(dt) * Z[:, t-1]
            
            # Jump part
            jump = jumps[:, t-1] * jump_sizes[:, t-1]
            
            paths[:, t] = paths[:, t-1] * np.exp(diffusion + jump)
        
        return paths


class PortfolioRiskAnalyzer:
    """
    Comprehensive risk analyzer for portfolios.
    
    Calculates VaR, ES, and CVA using Monte Carlo simulation.
    """
    
    def __init__(
        self,
        engine: MonteCarloEngine,
        portfolio: Dict
    ):
        """
        Initialize risk analyzer.
        
        Args:
            engine: Monte Carlo simulation engine
            portfolio: Portfolio configuration
        """
        self.engine = engine
        self.portfolio = portfolio
        self.simulated_values = None
        self.pnl_distribution = None
    
    def simulate_portfolio(self) -> np.ndarray:
        """
        Simulate portfolio value paths.
        
        Returns:
            np.ndarray: Portfolio values at time horizon
        """
        portfolio_values = np.zeros(self.engine.params.num_simulations)
        
        for position in self.portfolio['positions']:
            asset_type = position.get('asset', 'EQUITY')
            quantity = position['quantity']
            spot = position['spot']
            volatility = position['volatility']
            
            # Simulate asset paths
            if asset_type == 'EQUITY' or position.get('model', 'GBM') == 'GBM':
                paths = self.engine.simulate_gbm(spot, volatility)
            elif position.get('model') == 'HESTON':
                heston_params = position.get('heston_params', {})
                paths, _ = self.engine.simulate_heston(
                    spot,
                    v0=heston_params.get('v0', volatility**2),
                    kappa=heston_params.get('kappa', 2.0),
                    theta=heston_params.get('theta', volatility**2),
                    sigma_v=heston_params.get('sigma_v', 0.3),
                    rho=heston_params.get('rho', -0.7)
                )
            elif position.get('model') == 'JUMP_DIFFUSION':
                jump_params = position.get('jump_params', {})
                paths = self.engine.simulate_jump_diffusion(
                    spot,
                    volatility,
                    jump_intensity=jump_params.get('intensity', 0.1),
                    jump_mean=jump_params.get('mean', -0.05),
                    jump_std=jump_params.get('std', 0.1)
                )
            
            # Add to portfolio value (terminal values)
            portfolio_values += quantity * paths[:, -1]
        
        self.simulated_values = portfolio_values
        
        # Calculate P&L
        initial_value = sum(pos['quantity'] * pos['spot'] 
                           for pos in self.portfolio['positions'])
        self.pnl_distribution = portfolio_values - initial_value
        
        return portfolio_values
    
    def calculate_var(self, confidence: float = 0.95) -> float:
        """
        Calculate Value at Risk at specified confidence level.
        
        Args:
            confidence: Confidence level (e.g., 0.95 for 95%)
            
        Returns:
            float: VaR (positive value represents loss)
        """
        if self.pnl_distribution is None:
            self.simulate_portfolio()
        
        # VaR is the loss at the (1-α) percentile
        var = -np.percentile(self.pnl_distribution, (1 - confidence) * 100)
        
        return var
    
    def calculate_expected_shortfall(self, confidence: float = 0.95) -> float:
        """
        Calculate Expected Shortfall (Conditional VaR).
        
        ES is the average loss beyond the VaR threshold.
        
        Args:
            confidence: Confidence level (e.g., 0.95 for 95%)
            
        Returns:
            float: Expected Shortfall
        """
        if self.pnl_distribution is None:
            self.simulate_portfolio()
        
        var = self.calculate_var(confidence)
        
        # ES is the average of losses exceeding VaR
        losses = -self.pnl_distribution
        es = np.mean(losses[losses >= var])
        
        return es
    
    def calculate_cva(
        self,
        lgd: float = 0.6,
        hazard_rate: float = 0.02,
        recovery_rate: float = 0.4,
        num_exposure_points: int = 10
    ) -> float:
        """
        Calculate Credit Valuation Adjustment.
        
        CVA = LGD × Σ(EE(ti) × DF(ti) × PD(ti-1, ti))
        
        Args:
            lgd: Loss Given Default (1 - recovery_rate)
            hazard_rate: Constant hazard rate (intensity of default)
            recovery_rate: Recovery rate on default
            num_exposure_points: Number of time points for exposure calculation
            
        Returns:
            float: CVA value
        """
        if self.simulated_values is None:
            self.simulate_portfolio()
        
        # Generate paths with intermediate points for exposure
        engine_full = MonteCarloEngine(
            num_simulations=self.engine.params.num_simulations,
            time_horizon=self.engine.params.time_horizon,
            num_steps=num_exposure_points,
            risk_free_rate=self.engine.params.risk_free_rate,
            antithetic=self.engine.antithetic
        )
        
        # Simulate portfolio over time
        portfolio_paths = np.zeros((self.engine.params.num_simulations, num_exposure_points + 1))
        
        for position in self.portfolio['positions']:
            quantity = position['quantity']
            spot = position['spot']
            volatility = position['volatility']
            
            paths = engine_full.simulate_gbm(spot, volatility)
            portfolio_paths += quantity * paths
        
        # Calculate Expected Exposure (EE) at each time point
        initial_value = sum(pos['quantity'] * pos['spot'] 
                           for pos in self.portfolio['positions'])
        
        exposures = np.maximum(portfolio_paths - initial_value, 0)
        expected_exposures = np.mean(exposures, axis=0)
        
        # Calculate CVA
        dt = self.engine.params.time_horizon / num_exposure_points
        cva = 0.0
        
        for i in range(1, num_exposure_points + 1):
            t = i * dt
            t_prev = (i - 1) * dt
            
            # Discount factor
            df = np.exp(-self.engine.params.risk_free_rate * t)
            
            # Survival probability
            survival_prob = np.exp(-hazard_rate * t)
            survival_prob_prev = np.exp(-hazard_rate * t_prev)
            
            # Default probability in interval
            pd = survival_prob_prev - survival_prob
            
            # CVA contribution
            cva += expected_exposures[i] * df * pd * lgd
        
        return cva
    
    def calculate_marginal_var(
        self,
        position_index: int,
        confidence: float = 0.95,
        bump_size: float = 0.01
    ) -> float:
        """
        Calculate marginal VaR for a specific position.
        
        Args:
            position_index: Index of position in portfolio
            confidence: Confidence level
            bump_size: Size of position bump (as fraction)
            
        Returns:
            float: Marginal VaR
        """
        # Original VaR
        var_original = self.calculate_var(confidence)
        
        # Bump position
        original_quantity = self.portfolio['positions'][position_index]['quantity']
        self.portfolio['positions'][position_index]['quantity'] *= (1 + bump_size)
        
        # Reset simulation
        self.simulated_values = None
        self.pnl_distribution = None
        
        # Calculate new VaR
        var_bumped = self.calculate_var(confidence)
        
        # Restore original quantity
        self.portfolio['positions'][position_index]['quantity'] = original_quantity
        
        # Reset simulation
        self.simulated_values = None
        self.pnl_distribution = None
        
        # Marginal VaR
        marginal_var = (var_bumped - var_original) / (original_quantity * bump_size)
        
        return marginal_var
    
    def backtest_var(
        self,
        historical_returns: np.ndarray,
        confidence: float = 0.95
    ) -> Dict[str, float]:
        """
        Backtest VaR model against historical data.
        
        Args:
            historical_returns: Historical portfolio returns
            confidence: Confidence level
            
        Returns:
            Dict: Backtest statistics
        """
        var = self.calculate_var(confidence)
        
        # Count violations
        losses = -historical_returns
        violations = np.sum(losses > var)
        total_obs = len(historical_returns)
        
        # Violation rate
        violation_rate = violations / total_obs
        expected_rate = 1 - confidence
        
        # Kupiec test statistic
        if violations > 0:
            lr_stat = -2 * np.log(
                ((1 - expected_rate)**(total_obs - violations) * expected_rate**violations) /
                ((1 - violation_rate)**(total_obs - violations) * violation_rate**violations)
            )
        else:
            lr_stat = 0
        
        return {
            'var': var,
            'violations': violations,
            'violation_rate': violation_rate,
            'expected_rate': expected_rate,
            'kupiec_lr_stat': lr_stat,
            'total_observations': total_obs
        }
    
    def plot_risk_metrics(self, save_path: str = None):
        """
        Visualize risk metrics and P&L distribution.
        
        Args:
            save_path: Optional path to save the plot
        """
        if self.pnl_distribution is None:
            self.simulate_portfolio()
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # P&L Distribution
        ax1 = axes[0, 0]
        ax1.hist(self.pnl_distribution, bins=100, alpha=0.7, edgecolor='black')
        
        var_95 = self.calculate_var(0.95)
        var_99 = self.calculate_var(0.99)
        es_95 = self.calculate_expected_shortfall(0.95)
        
        ax1.axvline(-var_95, color='orange', linestyle='--', linewidth=2, label=f'95% VaR: ${var_95:,.0f}')
        ax1.axvline(-var_99, color='red', linestyle='--', linewidth=2, label=f'99% VaR: ${var_99:,.0f}')
        ax1.axvline(-es_95, color='darkred', linestyle=':', linewidth=2, label=f'95% ES: ${es_95:,.0f}')
        
        ax1.set_xlabel('P&L ($)', fontsize=12)
        ax1.set_ylabel('Frequency', fontsize=12)
        ax1.set_title('Portfolio P&L Distribution', fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Q-Q Plot
        ax2 = axes[0, 1]
        sorted_pnl = np.sort(self.pnl_distribution)
        theoretical_quantiles = norm.ppf(np.linspace(0.01, 0.99, len(sorted_pnl)))
        
        ax2.scatter(theoretical_quantiles, sorted_pnl, alpha=0.5, s=1)
        ax2.plot(theoretical_quantiles, theoretical_quantiles * np.std(sorted_pnl) + np.mean(sorted_pnl),
                'r--', linewidth=2, label='Normal Distribution')
        ax2.set_xlabel('Theoretical Quantiles', fontsize=12)
        ax2.set_ylabel('Sample Quantiles', fontsize=12)
        ax2.set_title('Q-Q Plot (Normality Check)', fontsize=14, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # VaR by Confidence Level
        ax3 = axes[1, 0]
        confidence_levels = np.linspace(0.90, 0.99, 50)
        vars = [self.calculate_var(c) for c in confidence_levels]
        
        ax3.plot(confidence_levels * 100, vars, linewidth=2, color='blue')
        ax3.set_xlabel('Confidence Level (%)', fontsize=12)
        ax3.set_ylabel('VaR ($)', fontsize=12)
        ax3.set_title('VaR by Confidence Level', fontsize=14, fontweight='bold')
        ax3.grid(True, alpha=0.3)
        
        # Loss Tail Analysis
        ax4 = axes[1, 1]
        losses = -self.pnl_distribution
        losses_sorted = np.sort(losses)[::-1]
        
        ax4.plot(range(len(losses_sorted[:1000])), losses_sorted[:1000], linewidth=1)
        ax4.axhline(var_95, color='orange', linestyle='--', linewidth=2, label=f'95% VaR')
        ax4.axhline(es_95, color='darkred', linestyle=':', linewidth=2, label=f'95% ES')
        
        ax4.set_xlabel('Scenario Rank', fontsize=12)
        ax4.set_ylabel('Loss ($)', fontsize=12)
        ax4.set_title('Loss Tail Distribution (Worst 1000 Scenarios)', fontsize=14, fontweight='bold')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Risk metrics plot saved to {save_path}")
        else:
            plt.show()


def main():
    """Interactive demonstration of risk analytics."""
    print("=" * 80)
    print("Monte Carlo VaR and CVA Calculator")
    print("=" * 80)
    print()
    
    # Initialize Monte Carlo engine
    print("Initializing Monte Carlo engine...")
    engine = MonteCarloEngine(
        num_simulations=50000,
        time_horizon=1.0,
        num_steps=252,
        risk_free_rate=0.05,
        random_seed=42,
        antithetic=True
    )
    
    # Define example portfolio
    portfolio = {
        'positions': [
            {
                'asset': 'EQUITY',
                'quantity': 10000,
                'spot': 100.0,
                'volatility': 0.25,
                'name': 'Equity Position'
            },
            {
                'asset': 'EQUITY',
                'quantity': -5000,
                'spot': 95.0,
                'volatility': 0.30,
                'name': 'Short Equity Position'
            },
            {
                'asset': 'BOND',
                'quantity': 5000,
                'spot': 98.0,
                'volatility': 0.10,
                'name': 'Bond Position'
            }
        ]
    }
    
    print("Portfolio Configuration:")
    for i, pos in enumerate(portfolio['positions']):
        print(f"  {i+1}. {pos['name']}: {pos['quantity']:,} units @ ${pos['spot']:.2f}")
    
    initial_value = sum(pos['quantity'] * pos['spot'] for pos in portfolio['positions'])
    print(f"\nInitial Portfolio Value: ${initial_value:,.2f}")
    print()
    
    # Create risk analyzer
    print("Running Monte Carlo simulations...")
    analyzer = PortfolioRiskAnalyzer(engine, portfolio)
    analyzer.simulate_portfolio()
    
    print(f"Completed {engine.params.num_simulations:,} simulations")
    print()
    
    # Calculate risk metrics
    print("=" * 80)
    print("RISK METRICS")
    print("=" * 80)
    
    var_95 = analyzer.calculate_var(0.95)
    var_99 = analyzer.calculate_var(0.99)
    es_95 = analyzer.calculate_expected_shortfall(0.95)
    es_99 = analyzer.calculate_expected_shortfall(0.99)
    
    print(f"\nValue at Risk (VaR):")
    print(f"  95% VaR: ${var_95:,.2f}")
    print(f"  99% VaR: ${var_99:,.2f}")
    
    print(f"\nExpected Shortfall (ES):")
    print(f"  95% ES: ${es_95:,.2f}")
    print(f"  99% ES: ${es_99:,.2f}")
    
    # Calculate CVA
    print(f"\nCalculating Credit Valuation Adjustment...")
    cva = analyzer.calculate_cva(
        lgd=0.6,
        hazard_rate=0.02,
        recovery_rate=0.4
    )
    print(f"CVA: ${cva:,.2f}")
    
    # Portfolio statistics
    mean_pnl = np.mean(analyzer.pnl_distribution)
    std_pnl = np.std(analyzer.pnl_distribution)
    
    print(f"\nPortfolio Statistics:")
    print(f"  Expected P&L: ${mean_pnl:,.2f}")
    print(f"  P&L Std Dev: ${std_pnl:,.2f}")
    print(f"  VaR as % of Portfolio: {var_95/initial_value*100:.2f}%")
    
    # Generate visualization
    print(f"\nGenerating risk visualization...")
    analyzer.plot_risk_metrics('risk_metrics.png')
    
    # Export results
    print(f"\nExporting results to CSV...")
    results_df = pd.DataFrame({
        'Metric': ['95% VaR', '99% VaR', '95% ES', '99% ES', 'CVA', 'Expected P&L', 'P&L Std Dev'],
        'Value': [var_95, var_99, es_95, es_99, cva, mean_pnl, std_pnl]
    })
    results_df.to_csv('risk_results.csv', index=False)
    print("Results saved to risk_results.csv")
    
    print()
    print("=" * 80)


if __name__ == "__main__":
    main()