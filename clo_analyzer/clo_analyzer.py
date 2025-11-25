"""
CLO Analyzer

Models Collateralized Loan Obligations with coverage tests
and waterfall mechanics.
"""

import numpy as np
from typing import List, Dict


class LoanPortfolio:
    """Corporate loan portfolio backing a CLO."""
    
    def __init__(self, loans: List[Dict]):
        self.loans = loans
        self.total_balance = sum(loan['balance'] for loan in loans)
        self.weighted_spread = sum(
            loan['balance'] * loan['spread'] for loan in loans
        ) / self.total_balance


class CLOTranche:
    """Individual tranche in CLO structure."""
    
    def __init__(self, rating, notional, coupon):
        self.rating = rating
        self.notional = notional
        self.coupon = coupon
        self.balance = notional


class CLOAnalyzer:
    """CLO cash flow and coverage test analyzer."""
    
    def __init__(self, portfolio: LoanPortfolio):
        self.portfolio = portfolio
        self.tranches = []
        
    def add_tranche(self, rating, notional, coupon):
        tranche = CLOTranche(rating, notional, coupon)
        self.tranches.append(tranche)
        
    def run_scenario(self, default_rate=0.03, recovery_rate=0.70, periods=12):
        """
        Run CLO scenario analysis.
        
        Args:
            default_rate: Annual default rate
            recovery_rate: Recovery on defaulted loans
            periods: Projection periods (quarters)
        """
        
        mdr = 1 - (1 - default_rate) ** (1/4)
        
        portfolio_balance = self.portfolio.total_balance
        total_interest = 0
        total_defaults = 0
        
        for period in range(periods):
            interest = portfolio_balance * self.portfolio.weighted_spread / 4
            total_interest += interest
            
            defaults = portfolio_balance * mdr
            recoveries = defaults * recovery_rate
            total_defaults += defaults
            
            portfolio_balance -= defaults
        
        par_coverage = portfolio_balance / sum(t.notional for t in self.tranches[:-1])
        
        interest_required = sum(
            t.notional * t.coupon / 4 * periods 
            for t in self.tranches[:-1]
        )
        interest_coverage = total_interest / interest_required if interest_required > 0 else 0
        
        results = {
            'ending_balance': portfolio_balance,
            'total_defaults': total_defaults,
            'total_interest': total_interest,
            'par_coverage': par_coverage,
            'interest_coverage': interest_coverage,
            'par_test_pass': par_coverage >= 1.0,
            'ic_test_pass': interest_coverage >= 1.0
        }
        
        return results


def main():
    print("="*60)
    print("CLO Analyzer")
    print("="*60)
    
    loans = [
        {'balance': 10_000_000, 'spread': 0.045, 'rating': 'B'},
        {'balance': 15_000_000, 'spread': 0.050, 'rating': 'B-'},
        {'balance': 12_000_000, 'spread': 0.048, 'rating': 'B+'},
        {'balance': 20_000_000, 'spread': 0.042, 'rating': 'BB'},
        {'balance': 8_000_000, 'spread': 0.055, 'rating': 'CCC'},
    ] * 6
    
    portfolio = LoanPortfolio(loans)
    
    print(f"\nLoan Portfolio:")
    print(f"  Total Balance: ${portfolio.total_balance:,.0f}")
    print(f"  Weighted Spread: {portfolio.weighted_spread*100:.2f}%")
    print(f"  Number of Loans: {len(loans)}")
    
    clo = CLOAnalyzer(portfolio)
    clo.add_tranche('AAA', 300_000_000, 0.015)
    clo.add_tranche('AA', 30_000_000, 0.025)
    clo.add_tranche('A', 15_000_000, 0.035)
    clo.add_tranche('BBB', 20_000_000, 0.045)
    clo.add_tranche('Equity', 25_000_000, 0.0)
    
    print(f"\nCLO Structure:")
    for tranche in clo.tranches:
        print(f"  {tranche.rating}: ${tranche.notional:,.0f} @ {tranche.coupon*100:.2f}%")
    
    print(f"\nRunning scenarios...")
    
    base = clo.run_scenario(default_rate=0.03, recovery_rate=0.70)
    stress = clo.run_scenario(default_rate=0.06, recovery_rate=0.60)
    
    print(f"\n{'='*60}")
    print("RESULTS")
    print("="*60)
    
    print(f"\nBase Case (DR=3%, RR=70%):")
    print(f"  Par Coverage: {base['par_coverage']:.2f} ({'PASS' if base['par_test_pass'] else 'FAIL'})")
    print(f"  IC Ratio: {base['interest_coverage']:.2f} ({'PASS' if base['ic_test_pass'] else 'FAIL'})")
    print(f"  Total Defaults: ${base['total_defaults']:,.0f}")
    
    print(f"\nStress Case (DR=6%, RR=60%):")
    print(f"  Par Coverage: {stress['par_coverage']:.2f} ({'PASS' if stress['par_test_pass'] else 'FAIL'})")
    print(f"  IC Ratio: {stress['interest_coverage']:.2f} ({'PASS' if stress['ic_test_pass'] else 'FAIL'})")
    print(f"  Total Defaults: ${stress['total_defaults']:,.0f}")
    
    print(f"\n{'='*60}")
    print("\nShows CLO waterfall mechanics and coverage test logic.")
    print("Production needs loan-level data, market pricing, and compliance reporting.")


if __name__ == "__main__":
    main()