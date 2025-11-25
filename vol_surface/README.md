# Volatility Surface

SVI model calibration with no-arbitrage constraints.

## Run It

```bash
python vol_surface_calibrator.py
```

Fits SVI parameters to market implied vols. Enforces no-arbitrage conditions during optimization.

## Usage

```python
from vol_surface_calibrator import DeepVolSurfaceCalibrator

calibrator = DeepVolSurfaceCalibrator(spot=100.0, rate=0.03)

strikes = np.array([80, 90, 100, 110, 120])
implied_vols = np.array([0.25, 0.22, 0.20, 0.21, 0.23])

params = calibrator.calibrate_svi_slice(strikes, implied_vols, maturity=1.0)
iv = calibrator.predict_iv(strike=105, maturity=1.0)
```

Generates 3D surface plots. Full production version would use neural networks for real-time calibration, but kept this pure optimization to show the SVI math clearly.