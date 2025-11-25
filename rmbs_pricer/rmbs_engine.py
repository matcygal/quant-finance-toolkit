"""
RMBS Cash Flow Engine

Models residential mortgage-backed securities with prepayments,
defaults, and waterfall distributions.
"""

import numpy as np
from typing import Dict, List, Tuple


class MortgagePool:
    """Represents a pool of residential mortgages."""
    
    def __init__(self, balance, wac, wam, seasoning=0):
        self.initial_balance = balance
        self.wac = wac  # Weighted average coupon
        self.wam = wam  # Weighted average maturity (months)
        self.seasoning = seasoning
        
    
class RMBSTranche:
    """Individual tranche in RMBS structure."""
    
    def __init__(self, name, notional, coupon):
        self.name = name
        self.notional = notional
        self.coupon = coupon
        self.balance = notional
        self.losses = 0


class RMBSEngine:
    """Cash flow engine for RMBS analysis."""
    
    def __init__(self, pool: MortgagePool):
        self.pool = pool
        self.tranches = []
        
    def add_tranche(self, name, notional, coupon):
        tranche = RMBSTranche(name, notional, coupon)
        self.tranches.append(tranche)
        
    def run_scenario(self, cpr=0.15, cdr=0.02, severity=0.30, months=360):
        """
        Run cash flow scenario.
        
        Args:
            cpr: Constant Prepayment Rate (annualized)
            cdr: Constant Default Rate (annualized)
            severity: Loss severity on defaults
            months: Projection period
        """
        
        # Convert annual rates to monthly
        smm = 1 - (1 - cpr) ** (1/12)  # Single Monthly Mortality
        mdr = 1 - (1 - cdr) ** (1/12)  # Monthly Default Rate
        
        balance = self.pool.initial_balance
        monthly_rate = self.pool.wac / 12
        
        cash_flows = []
        
        for month in range(1, months + 1):
            if balance < 1:
                break
                
            # Scheduled principal
            scheduled = balance * monthly_rate / (1 - (1 + monthly_rate) ** -(self.pool.wam - month + 1))
            interest = balance * monthly_rate
            scheduled_principal = scheduled - interest
            
            # Prepayments (SMM curve)
            prepay_principal = (balance - scheduled_principal) * smm
            
            # Defaults
            default_amount = balance * mdr
            loss_amount = default_amount * severity
            recovery = default_amount - loss_amount
            
            # Total principal
            total_principal = scheduled_principal + prepay_principal + recovery
            
            # Update balance
            balance = max(0, balance - total_principal - default_amount)
            
            cash_flows.append({
                'month': month,
                'beginning_balance': balance,
                'interest': interest,
                'scheduled_principal': scheduled_principal,
                'prepayments': prepay_principal,
                'defaults': default_amount,
                'losses': loss_amount,
                'total_principal': total_principal,
                'ending_balance': balance
            })
        
        # Calculate metrics
        results = {
            'cash_flows': cash_flows,
            'total_losses': sum(cf['losses'] for cf in cash_flows),
            'avg_life': self._calculate_wal(cash_flows),
            'cpr_used': cpr,
            'cdr_used': cdr
        }
        
        return results
    
    def _calculate_wal(self, cash_flows):
        """Calculate Weighted Average Life."""
        total_principal = sum(cf['total_principal'] for cf in cash_flows)
        if total_principal == 0:
            return 0
        
        weighted_sum = sum(
            cf['month'] / 12 * cf['total_principal'] 
            for cf in cash_flows
        )
        return weighted_sum / total_principal


def main():
    print("="*60)
    print("RMBS Cash Flow Engine")
    print("="*60)
    
    # Create mortgage pool
    pool = MortgagePool(
        balance=100_000_000,
        wac=0.045,
        wam=360,
        seasoning=12
    )
    
    print(f"\nPool Characteristics:")
    print(f"  Balance: ${pool.initial_balance:,.0f}")
    print(f"  WAC: {pool.wac*100:.2f}%")
    print(f"  WAM: {pool.wam} months")
    
    # Create structure
    engine = RMBSEngine(pool)
    engine.add_tranche('Senior', 95_000_000, 0.03)
    engine.add_tranche('Mezzanine', 3_000_000, 0.05)
    engine.add_tranche('Equity', 2_000_000, 0.0)
    
    print(f"\nDeal Structure:")
    for tranche in engine.tranches:
        print(f"  {tranche.name}: ${tranche.notional:,.0f} @ {tranche.coupon*100:.2f}%")
    
    # Run scenarios
    print(f"\nRunning scenarios...")
    
    base = engine.run_scenario(cpr=0.15, cdr=0.02, severity=0.30)
    stress = engine.run_scenario(cpr=0.30, cdr=0.05, severity=0.50)
    
    print(f"\n{'='*60}")
    print("RESULTS")
    print("="*60)
    
    print(f"\nBase Case (CPR={base['cpr_used']*100:.0f}%, CDR={base['cdr_used']*100:.0f}%):")
    print(f"  Weighted Avg Life: {base['avg_life']:.2f} years")
    print(f"  Total Losses: ${base['total_losses']:,.0f}")
    
    print(f"\nStress Case (CPR={stress['cpr_used']*100:.0f}%, CDR={stress['cdr_used']*100:.0f}%):")
    print(f"  Weighted Avg Life: {stress['avg_life']:.2f} years")
    print(f"  Total Losses: ${stress['total_losses']:,.0f}")
    
    print(f"\n{'='*60}")
    print("\nNote: Production systems would integrate Intex API")
    print("for market data, benchmarking, and detailed analytics.")


if __name__ == "__main__":
    main()