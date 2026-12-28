# Financial Asset Pricing and Market Risk of HOSE Stocks

A pricing toolkit (factor models, bonds, stocks, options) and an empirical study of **Value at Risk and binomial-tree forecasts for PDR, GEX and NKG** on the Ho Chi Minh City Stock Exchange, 306 daily prices from January 2023 to March 2024. Part of my [quant portfolio](https://github.com/lenguyenquocthang/quant-portfolio).

**Pages:** [Landing](https://lenguyenquocthang.github.io/asset-pricing-toolkit-hose/) · [Scroll presentation](https://lenguyenquocthang.github.io/asset-pricing-toolkit-hose/presentation/) · [Research report](https://lenguyenquocthang.github.io/asset-pricing-toolkit-hose/report/)

## Method

$$\mathrm{VaR}_{1-\alpha}=-q_\alpha(r),\qquad \mathrm{ES}_{1-\alpha}=-E[r\mid r\le q_\alpha],\qquad \ln u=\sqrt{s^2+\bar r^2},\quad d=\frac1u,\quad p=\frac12\Big(1+\frac{\bar r}{\ln u}\Big)$$

VaR uses historical simulation, the normal distribution and GARCH(1,1) with Student-t errors. Each forecast is estimated on the previous 150 returns and tested over 155 sessions. The binomial tree reproduces the mean $\bar r$ and variance $s^2$ of log returns and is compared with a random walk.

## Main findings

| Item | Result |
|---|---|
| One-day VaR of the portfolio (25% PDR, 50% GEX, 25% NKG) | 4.38% at 95% and 6.87% at 99%; the 99% VaR is bounded by the 7% price limit |
| Diversification | Portfolio VaR is 19.0% below the sum of stock VaRs at the 90% level, but only 0.7% below at 99%; all three stocks closed at the floor price in 5 sessions |
| 99% VaR backtest | Rejected by the Kupiec test in 10 of 12 cases (3 stocks and the portfolio × 3 models); 5 to 8 portfolio violations against 1.55 expected |
| 95% VaR backtest | Historical simulation is not rejected for any series; for GEX its violations cluster (Christoffersen joint p = 0.010) |
| Tree calibration | Setting u and d to average moves understates volatility by 24%; matching moments removes this bias |
| NKG, 105 sessions out of sample | 90% interval VND 13,835 – 36,430; actual price 26,450 |
| Rolling forecasts | 90% intervals cover 88% – 94% of outcomes; no significant gain over a random walk (RMSE ratios 0.98 – 1.25) |

## Limitations

One sample of 306 sessions with a single sharp decline; low test power at the 99% level; price limits censor the tails; dividends, transaction costs and liquidity risk are not modelled.

## Repository

| Path | Content |
|---|---|
| `presentation/` | Scroll presentation (VI/EN, light/dark) |
| `report/` | Research report (VI/EN) |
| `data/` | How to obtain the data (files not included) |
| `code/` | Python code, results (JSON) and figure |
| `SUMMARY.md` | One-page summary |

Save the data file in `data/` first (see `data/README.md`), then:

```bash
cd code && pip install -r requirements.txt
python run.py
python make_figures.py
```

The MIT licence covers the code and text only. Price data belong to their providers and are not included; see `data/README.md`.

Academic analysis, not investment advice.
