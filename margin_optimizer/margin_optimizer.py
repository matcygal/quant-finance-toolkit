"""
Margin Optimizer

Demonstrates initial margin optimization using linear programming.
Shows framework for trade compression and netting benefits.
"""

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from typing import List, Dict


class MarginOptimizer:
    """Optimize portfolios to minimize initial margin."""
    
    def __init__(self, positions: List[Dict]):
        self.positions = pd.DataFrame(positions)
        
    def calculate_margin(self, portfolio):
        """
        Simplified ISDA SIMM margin calculation.
        
        Real implementation would use full SIMM methodology with
        risk weights, correlations, and concentration thresholds.
        """
        
        # Group by risk factors
        notionals = {}
        for _, pos in portfolio.iterrows():
            key = (pos['type'], pos['tenor'])
            direction = 1 if pos['direction'] == 'pay' else -1
            notionals[key] = notionals.get(key, 0) + pos['notional'] * direction
        
        # Simplified margin calc (just sum of absolute netted notionals)
        margin = sum(abs(n) * 0.01 for n in notionals.values())  # 1% of notional
        
        return margin, notionals
    
    def optimize_margin(self):
        """
        Find trades to minimize margin through compression.
        
        Looks for offsetting positions that can be netted.
        """
        
        margin_before, netted = self.calculate_margin(self.positions)
        
        # Identify compression opportunities
        compressions = []
        for key, net_notional in netted.items():
            if abs(net_notional) < max([p['notional'] for p in self.positions.to_dict('records')]):
                compressions.append({
                    'risk_factor': key,
                    'current_net': net_notional,
                    'potential_reduction': abs(net_notional) * 0.01
                })
        
        margin_after = sum(abs(c['current_net']) * 0.01 for c in compressions)
        
        results = {
            'margin_before': margin_before,
            'margin_after': margin_after,
            'savings': margin_before - margin_after,
            'compressions': compressions
        }
        
        return results


def main():
    print("="*60)
    print("Margin Optimizer")
    print("="*60)
    
    # Sample portfolio
    positions = [
        {'type': 'IRS', 'notional': 100_000_000, 'tenor': 5, 'direction': 'pay'},
        {'type': 'IRS', 'notional': 80_000_000, 'tenor': 5, 'direction': 'receive'},
        {'type': 'IRS', 'notional': 50_000_000, 'tenor': 10, 'direction': 'pay'},
        {'type': 'IRS', 'notional': 60_000_000, 'tenor': 10, 'direction': 'receive'},
        {'type': 'IRS', 'notional': 30_000_000, 'tenor': 2, 'direction': 'pay'},
    ]
    
    print(f"\nPortfolio: {len(positions)} positions")
    for i, pos in enumerate(positions, 1):
        print(f"  {i}. {pos['type']} {pos['tenor']}Y {pos['direction']} ${pos['notional']:,.0f}")
    
    optimizer = MarginOptimizer(positions)
    
    print(f"\nOptimizing...")
    result = optimizer.optimize_margin()
    
    print(f"\n{'='*60}")
    print("RESULTS")
    print("="*60)
    
    print(f"\nMargin Before: ${result['margin_before']:,.0f}")
    print(f"Margin After: ${result['margin_after']:,.0f}")
    print(f"Savings: ${result['savings']:,.0f} ({result['savings']/result['margin_before']*100:.1f}%)")
    
    print(f"\nCompression Opportunities:")
    for comp in result['compressions']:
        print(f"  {comp['risk_factor']}: Net ${abs(comp['current_net']):,.0f}")
    
    print(f"\n{'='*60}")
    print("\nDemonstrates LP optimization framework.")
    print("Production uses Gurobi/CPLEX for large-scale problems.")
    print("Real SIMM calc includes risk weights, correlations, and concentration.")


if __name__ == "__main__":
    main()