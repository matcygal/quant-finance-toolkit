"""
Interest Rate Curve Bootstrapping and Calibration
================================================

This module implements zero curve construction from market instruments using
bootstrapping methodology with multiple interpolation methods.

Author: Quantitative Analyst Candidate
Date: January 2025
"""

import numpy as np
from scipy.interpolate import CubicSpline, interp1d
from scipy.optimize import brentq, minimize
from typing import List, Tuple, Dict
from dataclasses import dataclass
from enum import Enum
import matplotlib.pyplot as plt
import csv


class InstrumentType(Enum):
    """Types of fixed income instruments."""
    DEPOSIT = "DEPOSIT"
    FRA = "FRA"
    SWAP = "SWAP"


class InterpolationMethod(Enum):
    """Interpolation methods for yield curve."""
    LINEAR = "LINEAR"
    CUBIC_SPLINE = "CUBIC_SPLINE"
    NELSON_SIEGEL = "NELSON_SIEGEL"


@dataclass
class Instrument:
    """
    Market instrument for curve construction.
    
    Attributes:
        instrument_type: Type of instrument (DEPOSIT, FRA, SWAP)
        maturity: Time to maturity in years
        rate: Market rate (as decimal, e.g., 0.05 for 5%)
    """
    instrument_type: str
    maturity: float
    rate: float
    
    def __post_init__(self):
        if isinstance(self.instrument_type, str):
            self.instrument_type = InstrumentType[self.instrument_type]


class CurveBootstrapper:
    """
    Bootstrap zero curve from market instruments.
    
    Attributes:
        instruments: List of market instruments
        zero_rates: Bootstrapped zero rates at each maturity
        maturities: Maturity points of the curve
        interpolation_method: Method for interpolating between points
    """
    
    def __init__(
        self,
        instruments: List[Instrument],
        interpolation_method: str = "CUBIC_SPLINE"
    ):
        """Initialize the curve bootstrapper."""
        self.instruments = sorted(instruments, key=lambda x: x.maturity)
        self.interpolation_method = InterpolationMethod[interpolation_method]
        self.zero_rates = []
        self.maturities = []
        self.discount_factors = []
        self._interpolator = None
        
    def bootstrap(self) -> np.ndarray:
        """
        Bootstrap the zero curve from market instruments.
        
        Returns:
            np.ndarray: Array of zero rates
        """
        self.maturities = []
        self.zero_rates = []
        self.discount_factors = []
        
        for instrument in self.instruments:
            if instrument.instrument_type == InstrumentType.DEPOSIT:
                zero_rate = self._bootstrap_deposit(instrument)
            elif instrument.instrument_type == InstrumentType.FRA:
                zero_rate = self._bootstrap_fra(instrument)
            elif instrument.instrument_type == InstrumentType.SWAP:
                zero_rate = self._bootstrap_swap(instrument)
            else:
                raise ValueError(f"Unknown instrument type: {instrument.instrument_type}")
            
            self.maturities.append(instrument.maturity)
            self.zero_rates.append(zero_rate)
            df = np.exp(-zero_rate * instrument.maturity)
            self.discount_factors.append(df)
        
        # Create interpolator
        self._create_interpolator()
        
        return np.array(self.zero_rates)
    
    def _bootstrap_deposit(self, instrument: Instrument) -> float:
        """
        Bootstrap zero rate from deposit.
        
        For a deposit: DF(T) = 1 / (1 + rate * T)
        Therefore: zero_rate = -ln(DF) / T
        """
        df = 1.0 / (1.0 + instrument.rate * instrument.maturity)
        zero_rate = -np.log(df) / instrument.maturity
        return zero_rate
    
    def _bootstrap_fra(self, instrument: Instrument) -> float:
        """
        Bootstrap zero rate from Forward Rate Agreement.
        
        FRA locks in a forward rate between two dates.
        """
        # Simplified: treat as deposit for this implementation
        # In practice, would need start date and end date
        return self._bootstrap_deposit(instrument)
    
    def _bootstrap_swap(self, instrument: Instrument) -> float:
        """
        Bootstrap zero rate from interest rate swap.
        
        A swap exchanges fixed for floating payments.
        PV(fixed leg) = PV(floating leg) at inception
        
        Fixed leg: Σ(fixed_rate * DF(Ti))
        Floating leg: 1 - DF(Tn) (assuming par swap)
        """
        # Payment frequency (assume semi-annual)
        freq = 2
        payment_dates = np.arange(1.0/freq, instrument.maturity + 0.01, 1.0/freq)
        
        def objective(zero_rate):
            """
            Calculate the difference between fixed and floating leg PVs.
            """
            # Discount factor for final maturity
            df_final = np.exp(-zero_rate * instrument.maturity)
            
            # Calculate discount factors for all payment dates
            dfs = []
            for t in payment_dates:
                if t <= instrument.maturity:
                    # Use existing curve for dates before this instrument's maturity
                    if t < instrument.maturity:
                        df = self.discount_factor(t)
                    else:
                        df = df_final
                    dfs.append(df)
            
            # Fixed leg PV
            fixed_leg = instrument.rate * sum(dfs) / freq
            
            # Floating leg PV (for par swap)
            floating_leg = 1.0 - df_final
            
            return fixed_leg - floating_leg
        
        # Solve for zero rate using Brent's method
        try:
            # Initial guess based on swap rate
            lower_bound = instrument.rate * 0.5
            upper_bound = instrument.rate * 2.0
            
            zero_rate = brentq(objective, lower_bound, upper_bound)
        except ValueError:
            # Fallback to simple approximation if bracketing fails
            zero_rate = instrument.rate
        
        return zero_rate
\n    \n    def _create_interpolator(self):\n        \"\"\"Create interpolator based on selected method.\"\"\"\n        if self.interpolation_method == InterpolationMethod.LINEAR:\n            self._interpolator = interp1d(\n                self.maturities,\n                self.zero_rates,\n                kind='linear',\n                fill_value='extrapolate'\n            )\n        elif self.interpolation_method == InterpolationMethod.CUBIC_SPLINE:\n            self._interpolator = CubicSpline(\n                self.maturities,\n                self.zero_rates,\n                extrapolate=True\n            )\n        elif self.interpolation_method == InterpolationMethod.NELSON_SIEGEL:\n            # Fit Nelson-Siegel parameters\n            self._fit_nelson_siegel()\n    \n    def _fit_nelson_siegel(self):\n        \"\"\"\n        Fit Nelson-Siegel parametric model to bootstrapped rates.\n        \n        Model: r(t) = β₀ + β₁·exp(-t/τ) + β₂·(t/τ)·exp(-t/τ)\n        \"\"\"\n        def nelson_siegel(t, beta0, beta1, beta2, tau):\n            factor1 = (1 - np.exp(-t/tau)) / (t/tau)\n            factor2 = factor1 - np.exp(-t/tau)\n            return beta0 + beta1 * factor1 + beta2 * factor2\n        \n        def objective(params):\n            beta0, beta1, beta2, tau = params\n            predicted = nelson_siegel(np.array(self.maturities), beta0, beta1, beta2, tau)\n            return np.sum((predicted - np.array(self.zero_rates))**2)\n        \n        # Initial guess\n        initial_params = [0.05, -0.01, 0.01, 1.0]\n        \n        # Optimize\n        result = minimize(objective, initial_params, method='L-BFGS-B',\n                         bounds=[(0, 0.2), (-0.1, 0.1), (-0.1, 0.1), (0.1, 10)])\n        \n        self.ns_params = result.x\n        \n        # Create interpolator function\n        def ns_interpolator(t):\n            return nelson_siegel(t, *self.ns_params)\n        \n        self._interpolator = np.vectorize(ns_interpolator)\n    \n    def zero_rate(self, maturity: float) -> float:\n        \"\"\"\n        Get zero rate at a given maturity using interpolation.\n        \n        Args:\n            maturity: Time to maturity in years\n            \n        Returns:\n            float: Zero rate at the specified maturity\n        \"\"\"\n        if self._interpolator is None:\n            raise ValueError(\"Curve not bootstrapped yet. Call bootstrap() first.\")\n        \n        return float(self._interpolator(maturity))\n    \n    def discount_factor(self, maturity: float) -> float:\n        \"\"\"\n        Calculate discount factor at a given maturity.\n        \n        Args:\n            maturity: Time to maturity in years\n            \n        Returns:\n            float: Discount factor DF(T) = exp(-r(T) * T)\n        \"\"\"\n        rate = self.zero_rate(maturity)\n        return np.exp(-rate * maturity)\n    \n    def forward_rate(self, start: float, end: float) -> float:\n        \"\"\"\n        Calculate forward rate between two dates.\n        \n        Args:\n            start: Start time in years\n            end: End time in years\n            \n        Returns:\n            float: Forward rate f(start, end)\n        \"\"\"\n        df_start = self.discount_factor(start)\n        df_end = self.discount_factor(end)\n        \n        # Forward rate: (DF(start) / DF(end) - 1) / (end - start)\n        fwd_rate = (df_start / df_end - 1.0) / (end - start)\n        return fwd_rate\n    \n    def par_rate(self, maturity: float, frequency: int = 2) -> float:\n        \"\"\"\n        Calculate par swap rate for a given maturity.\n        \n        Args:\n            maturity: Swap maturity in years\n            frequency: Payment frequency per year\n            \n        Returns:\n            float: Par swap rate\n        \"\"\"\n        payment_dates = np.arange(1.0/frequency, maturity + 0.01, 1.0/frequency)\n        \n        # Sum of discount factors\n        df_sum = sum(self.discount_factor(t) for t in payment_dates if t <= maturity)\n        \n        # Final discount factor\n        df_final = self.discount_factor(maturity)\n        \n        # Par rate = (1 - DF(T)) / Σ DF(Ti)\n        par = (1.0 - df_final) / df_sum * frequency\n        return par\n    \n    def plot_curve(self, save_path: str = None):\n        \"\"\"\n        Visualize the yield curve.\n        \n        Args:\n            save_path: Optional path to save the plot\n        \"\"\"\n        # Generate smooth curve\n        t_smooth = np.linspace(min(self.maturities), max(self.maturities), 100)\n        rates_smooth = [self.zero_rate(t) for t in t_smooth]\n        \n        plt.figure(figsize=(12, 6))\n        \n        # Plot interpolated curve\n        plt.subplot(1, 2, 1)\n        plt.plot(t_smooth, np.array(rates_smooth) * 100, 'b-', linewidth=2, label='Zero Curve')\n        plt.scatter(self.maturities, np.array(self.zero_rates) * 100, \n                   c='red', s=100, zorder=5, label='Market Points')\n        plt.xlabel('Maturity (years)', fontsize=12)\n        plt.ylabel('Zero Rate (%)', fontsize=12)\n        plt.title('Zero Coupon Yield Curve', fontsize=14, fontweight='bold')\n        plt.grid(True, alpha=0.3)\n        plt.legend()\n        \n        # Plot discount factors\n        plt.subplot(1, 2, 2)\n        dfs_smooth = [self.discount_factor(t) for t in t_smooth]\n        plt.plot(t_smooth, dfs_smooth, 'g-', linewidth=2, label='Discount Factors')\n        plt.xlabel('Maturity (years)', fontsize=12)\n        plt.ylabel('Discount Factor', fontsize=12)\n        plt.title('Discount Factor Curve', fontsize=14, fontweight='bold')\n        plt.grid(True, alpha=0.3)\n        plt.legend()\n        \n        plt.tight_layout()\n        \n        if save_path:\n            plt.savefig(save_path, dpi=300, bbox_inches='tight')\n            print(f\"Plot saved to {save_path}\")\n        else:\n            plt.show()\n\n\ndef load_instruments_from_csv(filename: str) -> List[Instrument]:\n    \"\"\"\n    Load market instruments from CSV file.\n    \n    CSV format: instrument_type,maturity,rate\n    \n    Args:\n        filename: Path to CSV file\n        \n    Returns:\n        List[Instrument]: List of instruments\n    \"\"\"\n    instruments = []\n    \n    with open(filename, 'r') as f:\n        reader = csv.DictReader(f)\n        for row in reader:\n            instruments.append(Instrument(\n                instrument_type=row['instrument_type'],\n                maturity=float(row['maturity']),\n                rate=float(row['rate'])\n            ))\n    \n    return instruments\n\n\ndef export_curve_to_csv(bootstrapper: CurveBootstrapper, filename: str = 'yield_curve.csv'):\n    \"\"\"\n    Export curve data to CSV.\n    \n    Args:\n        bootstrapper: Bootstrapped curve\n        filename: Output filename\n    \"\"\"\n    with open(filename, 'w', newline='') as f:\n        writer = csv.writer(f)\n        writer.writerow(['Maturity', 'Zero_Rate', 'Discount_Factor', 'Par_Rate'])\n        \n        for maturity in bootstrapper.maturities:\n            zero = bootstrapper.zero_rate(maturity)\n            df = bootstrapper.discount_factor(maturity)\n            par = bootstrapper.par_rate(maturity)\n            writer.writerow([maturity, zero, df, par])\n    \n    print(f\"Curve exported to {filename}\")\n\n\ndef main():\n    \"\"\"Interactive command-line interface for curve bootstrapping.\"\"\"\n    print(\"=\" * 70)\n    print(\"Interest Rate Curve Bootstrapper\")\n    print(\"=\" * 70)\n    print()\n    \n    # Example market data\n    print(\"Using example market data (GBP rates):\")\n    print()\n    \n    instruments = [\n        Instrument('DEPOSIT', 0.25, 0.0475),   # 3M deposit at 4.75%\n        Instrument('DEPOSIT', 0.5, 0.0485),    # 6M deposit at 4.85%\n        Instrument('DEPOSIT', 1.0, 0.0495),    # 1Y deposit at 4.95%\n        Instrument('SWAP', 2.0, 0.0510),       # 2Y swap at 5.10%\n        Instrument('SWAP', 3.0, 0.0520),       # 3Y swap at 5.20%\n        Instrument('SWAP', 5.0, 0.0535),       # 5Y swap at 5.35%\n        Instrument('SWAP', 7.0, 0.0545),       # 7Y swap at 5.45%\n        Instrument('SWAP', 10.0, 0.0550),      # 10Y swap at 5.50%\n    ]\n    \n    for inst in instruments:\n        print(f\"  {inst.instrument_type.value:8s} {inst.maturity:4.2f}Y @ {inst.rate*100:5.2f}%\")\n    \n    print()\n    print(\"Bootstrapping curve...\")\n    \n    # Bootstrap curve\n    bootstrapper = CurveBootstrapper(instruments, interpolation_method='CUBIC_SPLINE')\n    zero_rates = bootstrapper.bootstrap()\n    \n    print(\"Bootstrap complete!\")\n    print()\n    \n    # Display results\n    print(\"=\" * 70)\n    print(\"ZERO RATES\")\n    print(\"=\" * 70)\n    for mat, rate in zip(bootstrapper.maturities, bootstrapper.zero_rates):\n        print(f\"  {mat:6.2f}Y: {rate*100:6.3f}%\")\n    \n    print()\n    print(\"=\" * 70)\n    print(\"EXAMPLE CALCULATIONS\")\n    print(\"=\" * 70)\n    \n    # Example calculations\n    print(f\"\\nDiscount Factor at 3 years: {bootstrapper.discount_factor(3.0):.6f}\")\n    print(f\"Forward rate (2Y-3Y): {bootstrapper.forward_rate(2.0, 3.0)*100:.3f}%\")\n    print(f\"Par swap rate at 5 years: {bootstrapper.par_rate(5.0)*100:.3f}%\")\n    \n    # Interpolation example\n    print(f\"\\nInterpolated zero rate at 4.5 years: {bootstrapper.zero_rate(4.5)*100:.3f}%\")\n    \n    # Plot curve\n    print(\"\\nGenerating curve visualization...\")\n    bootstrapper.plot_curve(save_path='yield_curve.png')\n    \n    # Export to CSV\n    export_curve_to_csv(bootstrapper, 'yield_curve.csv')\n    \n    print()\n    print(\"=\" * 70)\n\n\nif __name__ == \"__main__\":\n    main()\n</co