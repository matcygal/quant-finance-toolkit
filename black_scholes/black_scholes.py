"""
Black-Scholes option pricer with Greeks and implied vol.
European calls/puts only.
"""

import numpy as np
from scipy.stats import norm
from typing import Dict, Tuple
import csv


class BlackScholesModel:
    """Black-Scholes pricer for European options."""
    
    def __init__(
        self,
        spot: float,
        strike: float,
        time_to_expiry: float,
        risk_free_rate: float,
        volatility: float
    ):
        """Initialize the Black-Scholes model with market parameters."""
        if spot <= 0:
            raise ValueError("Spot price must be positive")
        if strike <= 0:
            raise ValueError("Strike price must be positive")
        if time_to_expiry <= 0:
            raise ValueError("Time to expiry must be positive")
        if volatility <= 0:
            raise ValueError("Volatility must be positive")
        
        self.spot = spot
        self.strike = strike
        self.time_to_expiry = time_to_expiry
        self.risk_free_rate = risk_free_rate
        self.volatility = volatility
        
    def _d1(self) -> float:
        """Calculate d₁ parameter in Black-Scholes formula."""
        numerator = (
            np.log(self.spot / self.strike) +
            (self.risk_free_rate + 0.5 * self.volatility ** 2) * self.time_to_expiry
        )
        denominator = self.volatility * np.sqrt(self.time_to_expiry)
        return numerator / denominator
    
    def _d2(self) -> float:
        """Calculate d₂ parameter in Black-Scholes formula."""
        return self._d1() - self.volatility * np.sqrt(self.time_to_expiry)
    
    def call_price(self) -> float:
        """
        Calculate European call option price.
        
        Returns:
            float: Call option price
        """
        d1 = self._d1()
        d2 = self._d2()
        
        call = (
            self.spot * norm.cdf(d1) -
            self.strike * np.exp(-self.risk_free_rate * self.time_to_expiry) * norm.cdf(d2)
        )
        return call
    
    def put_price(self) -> float:
        """
        Calculate European put option price.
        
        Returns:
            float: Put option price
        """
        d1 = self._d1()
        d2 = self._d2()
        
        put = (
            self.strike * np.exp(-self.risk_free_rate * self.time_to_expiry) * norm.cdf(-d2) -
            self.spot * norm.cdf(-d1)
        )
        return put
    
    def greeks(self) -> Dict[str, float]:
        """Calculate Delta, Gamma, Vega, Theta, Rho."""
        d1 = self._d1()
        d2 = self._d2()
        sqrt_t = np.sqrt(self.time_to_expiry)
        
        delta = norm.cdf(d1)
        gamma = norm.pdf(d1) / (self.spot * self.volatility * sqrt_t)
        vega = self.spot * norm.pdf(d1) * sqrt_t / 100
        
        theta = (
            -(self.spot * norm.pdf(d1) * self.volatility) / (2 * sqrt_t) -
            self.risk_free_rate * self.strike * np.exp(-self.risk_free_rate * self.time_to_expiry) * norm.cdf(d2)
        ) / 365
        
        rho = (
            self.strike * self.time_to_expiry *
            np.exp(-self.risk_free_rate * self.time_to_expiry) * norm.cdf(d2)
        ) / 100
        
        return {
            'delta': delta,
            'gamma': gamma,
            'vega': vega,
            'theta': theta,
            'rho': rho
        }
    
    def implied_volatility(
        self,
        option_price: float,
        option_type: str = 'call',
        max_iterations: int = 100,
        tolerance: float = 1e-6
    ) -> float:
        """
        Calculate implied volatility using Newton-Raphson method.
        
        Args:
            option_price (float): Observed market price of the option
            option_type (str): 'call' or 'put'
            max_iterations (int): Maximum number of iterations
            tolerance (float): Convergence tolerance
            
        Returns:
            float: Implied volatility
            
        Raises:
            ValueError: If convergence fails
        """
        # Initial guess
        sigma = 0.5
        
        for i in range(max_iterations):
            # Create temporary model with current sigma
            temp_model = BlackScholesModel(
                self.spot, self.strike, self.time_to_expiry,
                self.risk_free_rate, sigma
            )
            
            # Calculate price and vega
            if option_type == 'call':
                price = temp_model.call_price()
            else:
                price = temp_model.put_price()
            
            vega = temp_model.greeks()['vega'] * 100  # Undo the /100 scaling
            
            # Price difference
            diff = price - option_price
            
            # Check convergence
            if abs(diff) < tolerance:
                return sigma
            
            # Newton-Raphson update
            if vega == 0:
                raise ValueError("Vega is zero, cannot continue iteration")
            
            sigma = sigma - diff / vega
            
            # Ensure sigma stays positive
            if sigma <= 0:
                sigma = 0.01
        
        raise ValueError(f"Implied volatility did not converge after {max_iterations} iterations")


def export_to_csv(results: list, filename: str = 'option_results.csv'):
    """
    Export option pricing results to CSV for Excel analysis.
    
    Args:
        results (list): List of dictionaries containing pricing results
        filename (str): Output filename
    """
    if not results:
        return
    
    with open(filename, 'w', newline='') as csvfile:
        fieldnames = results[0].keys()
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        writer.writeheader()
        for row in results:
            writer.writerow(row)
    
    print(f"Results exported to {filename}")


def main():
    """Interactive command-line interface for option pricing."""
    print("=" * 60)
    print("Black-Scholes Option Pricing Calculator")
    print("=" * 60)
    print()
    
    # Get user input
    spot = float(input("Enter spot price (S₀): "))
    strike = float(input("Enter strike price (K): "))
    time_to_expiry = float(input("Enter time to expiry in years (T): "))
    risk_free_rate = float(input("Enter risk-free rate (r, e.g., 0.05 for 5%): "))
    volatility = float(input("Enter volatility (σ, e.g., 0.2 for 20%): "))
    
    # Create model
    model = BlackScholesModel(
        spot=spot,
        strike=strike,
        time_to_expiry=time_to_expiry,
        risk_free_rate=risk_free_rate,
        volatility=volatility
    )
    
    # Calculate prices
    call = model.call_price()
    put = model.put_price()
    greeks = model.greeks()
    
    # Display results
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"\nCall Option Price: ${call:.4f}")
    print(f"Put Option Price:  ${put:.4f}")
    
    print("\nGreeks (Call Option):")
    print(f"  Delta: {greeks['delta']:.4f}")
    print(f"  Gamma: {greeks['gamma']:.4f}")
    print(f"  Vega:  {greeks['vega']:.4f}")
    print(f"  Theta: {greeks['theta']:.4f} (per day)")
    print(f"  Rho:   {greeks['rho']:.4f}")
    
    # Put-Call Parity verification
    parity_check = call - put
    parity_theoretical = spot - strike * np.exp(-risk_free_rate * time_to_expiry)
    print(f"\nPut-Call Parity Check:")
    print(f"  C - P = {parity_check:.4f}")
    print(f"  S - Ke^(-rT) = {parity_theoretical:.4f}")
    print(f"  Difference: {abs(parity_check - parity_theoretical):.6f}")
    
    # Export option
    export = input("\nExport results to CSV? (y/n): ")
    if export.lower() == 'y':
        results = [{
            'Spot': spot,
            'Strike': strike,
            'Time_to_Expiry': time_to_expiry,
            'Risk_Free_Rate': risk_free_rate,
            'Volatility': volatility,
            'Call_Price': call,
            'Put_Price': put,
            'Delta': greeks['delta'],
            'Gamma': greeks['gamma'],
            'Vega': greeks['vega'],
            'Theta': greeks['theta'],
            'Rho': greeks['rho']
        }]
        export_to_csv(results)
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()