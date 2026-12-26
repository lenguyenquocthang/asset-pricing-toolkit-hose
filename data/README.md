# Data

The price data are **not included** in this repository, because they belong to their providers. To run the code, obtain them yourself from a source whose terms allow it and save them here as `daily_prices_2023_2024.csv`.

| Item | Content |
|---|---|
| Series | Daily closing prices of PDR, GEX and NKG (VND per share, not adjusted), 306 sessions, 2023-01-03 to 2024-03-27 |
| Source used in the study | Investing.com |
| Columns | `date,PDR,GEX,NKG` |
| Format | `date` as YYYY-MM-DD, one row per session, no missing values |

A later download can differ slightly from the data used in the study because providers revise and adjust their series. The published results are in `../reestimation/results/`.
