"""Figure for the HOSE market-risk study (reads the price file and results/results.json)."""
import os
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = json.loads(Path("results/results.json").read_text(encoding="utf-8"))
if not os.path.exists("../data/daily_prices_2023_2024.csv"):
    raise SystemExit("Price data not found: see data/README.md")
p = pd.read_csv("../data/daily_prices_2023_2024.csv", parse_dates=["date"]).set_index("date")
out = Path("results/figures"); out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
q, t = R["series"], R["tree"]
d, r, v = pd.to_datetime(q["date"]), np.array(q["r"]), np.array(q["hist99"])
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
hit = r < -v
ax[0].bar(d, r, width=1.0, color=np.where(hit, "#B4472F", "0.75"))
ax[0].plot(d, -v, color="#2B5FA8", lw=1.8, label="Historical simulation")
ax[0].plot(d, -np.array(q["garch99"]), color="#1F8A70", lw=1.4, label="GARCH-t")
ax[0].set_title(f"Portfolio returns and −VaR 99% ({hit.sum()} violations, 1.55 expected)"); ax[0].set_ylabel("% per session")
ax[0].legend(frameon=False, loc="upper right", ncols=2); ax[0].set_ylim(-11, 10)
y = p["NKG"].iloc[200:]; k = np.arange(len(y)); m, s = t["matched"]["mean"], t["matched"]["sd"]
band = lambda z: y.iloc[0] * np.exp(k * m + z * 1.6449 * s * np.sqrt(k))
ax[1].fill_between(y.index, band(-1), band(1), color="#2B5FA8", alpha=.16, lw=0, label="90% interval")
ax[1].plot(y.index, band(0), color="#B4472F", lw=1.6, label="Median"); ax[1].plot(y.index, y, color="0.1", lw=1.6, label="Actual price")
ax[1].set_title("NKG after 24 Oct 2023: moment-matched binomial tree"); ax[1].set_ylabel("VND"); ax[1].legend(frameon=False, loc="upper left")
ax[1].yaxis.set_major_formatter(lambda x, _: f"{x:,.0f}")
for a in ax:
    a.xaxis.set_major_locator(mdates.MonthLocator(interval=2)); a.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
fig.tight_layout(); fig.savefig(out / "fig1_var_backtest_nkg_forecast.png", dpi=170)
