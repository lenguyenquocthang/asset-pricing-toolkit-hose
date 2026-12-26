# Reproducing the results

```bash
pip install -r requirements.txt
python run.py            # reads ../data/daily_prices_2023_2024.csv, writes results/results.json (about 30 seconds)
python make_figures.py   # writes results/figures/
```

| File | Content |
|---|---|
| `pricing.py` | Factor covariance, APT, bond price, yield, duration and convexity, dividend discount, binomial trees, GBM intervals, Black–Scholes, and the worked examples |
| `run.py` | Data checks, descriptive statistics, VaR and ES with block-bootstrap intervals (10,000 draws, seed 2024), rolling VaR backtest, tree calibration, out-of-sample and rolling price forecasts |
| `make_figures.py` | Backtest and NKG forecast figure |

The loader stops if prices are missing, dates are duplicated or out of order, or a close lies outside the 7% HOSE price limits.
