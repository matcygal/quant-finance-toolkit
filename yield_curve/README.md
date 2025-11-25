# Yield Curve Builder

Bootstrap zero curves from deposits, FRAs, and swaps.

## Run It

```bash
python curve_builder.py
```

Takes market instrument rates and builds a zero curve. Handles different interpolation methods.

## Usage

```python
from curve_builder import CurveBootstrapper, Instrument

instruments = [
    Instrument('DEPOSIT', 0.25, 0.0450),  # 3M at 4.5%
    Instrument('SWAP', 2.0, 0.0500),       # 2Y at 5.0%
    Instrument('SWAP', 5.0, 0.0525)        # 5Y at 5.25%
]

bootstrapper = CurveBootstrapper(instruments)
bootstrapper.bootstrap()

df = bootstrapper.discount_factor(1.0)
fwd = bootstrapper.forward_rate(1.0, 2.0)
```

Supports linear, cubic spline, and Nelson-Siegel interpolation. Plots curves if you want to visualize.