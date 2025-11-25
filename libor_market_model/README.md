# LIBOR Market Model

BGM model with Bermudan swaption pricing.

## Run It

```bash
python lmm_pricer.py
```

Simulates correlated forward rates and prices Bermudan swaptions using Longstaff-Schwartz.

## Usage

```python
from lmm_pricer import LIBORMarketModel

tenors = np.arange(0.5, 10.5, 0.5)
lmm = LIBORMarketModel(tenors, num_simulations=20000)
lmm.simulate()

price = lmm.price_bermudan_swaption(
    exercise_dates=[1.0, 2.0, 3.0, 4.0, 5.0],
    swap_maturity=10.0,
    strike=0.035
)
```

Exponential correlation decay between forward rates. LSM algorithm for early exercise.

Framework shows the concepts - production would need predictor-corrector schemes and multiple measures.