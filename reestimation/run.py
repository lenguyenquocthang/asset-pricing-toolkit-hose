"""Market risk of PDR, GEX and NKG (HOSE) and binomial-tree price forecasts, January 2023 - March 2024.

Usage: python run.py [--data ../data/daily_prices_2023_2024.csv] [--out results]

Conventions
- VaR and ES use simple daily returns in %, because position P&L is linear in simple returns; losses are positive.
- The portfolio holds PDR 25%, GEX 50%, NKG 25% (VND 50, 100 and 50 million), rebalanced daily.
- Binomial trees use log returns. Every forecast uses only data available at the forecast date.
"""
from __future__ import annotations

import os
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

from pricing import worked_examples

TICKERS = ["PDR", "GEX", "NKG"]
WEIGHTS = np.array([0.25, 0.50, 0.25])
VALUE = 200.0         # portfolio value, VND million
LEVELS = (0.90, 0.95, 0.99)
WINDOW = 150          # sessions in each rolling VaR estimation window
N_EST = 200           # returns used to calibrate the NKG tree
SEED = 2024


# ---------------------------------------------------------------- data
def load(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found. The price data are not distributed: see data/README.md")
    p = pd.read_csv(path, parse_dates=["date"]).set_index("date")[TICKERS]
    if not p.index.is_monotonic_increasing or p.index.has_duplicates:
        raise ValueError("dates must be unique and increasing")
    if p.isna().any().any() or (p <= 0).any().any():
        raise ValueError("prices must be positive and complete")
    if (p.index.weekday > 4).any():
        raise ValueError("weekend dates found")
    lo, hi = price_limits(p)
    if ((p < lo) | (p > hi)).any().any():
        raise ValueError("a close lies outside the 7% HOSE limits: check for unadjusted corporate actions")
    return p


def price_limits(p: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Floor and ceiling prices: previous close -/+ 7%, rounded inwards to the VND 50 tick (prices from 10,000 to 49,950)."""
    q = p.shift()
    return np.ceil(q * 0.93 / 50 - 1e-9) * 50, np.floor(q * 1.07 / 50 + 1e-9) * 50


# ---------------------------------------------------------------- VaR and ES (losses positive, %)
def var_es_normal(r, c):
    m, s, z = r.mean(), r.std(ddof=1), stats.norm.ppf(c)
    return -m + z * s, -m + s * stats.norm.pdf(z) / (1 - c)


def var_es_hist(r, c):
    q = np.quantile(r, 1 - c)
    return -q, -r[r <= q].mean()


def garch_fit(r):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
    return f


def var_es_garch(r, levels):
    f = garch_fit(r)
    s = float(np.sqrt(f.forecast(horizon=1).variance.values[-1, 0])); mu, nu = f.params["mu"], f.params["nu"]
    k, out = np.sqrt((nu - 2) / nu), {}
    for c in levels:
        q = stats.t.ppf(1 - c, nu)
        out[c] = (-mu - s * k * q, -mu + s * k * stats.t.pdf(q, nu) / (1 - c) * (nu + q * q) / (nu - 1))
    return out


def block_bootstrap(r: np.ndarray, block: int = 5, draws: int = 10_000) -> np.ndarray:
    """Circular block bootstrap; returns the resampled row indices (draws x n)."""
    n = len(r); rng = np.random.default_rng(SEED)
    start = rng.integers(0, n, (draws, -(-n // block)))
    return ((start[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]


# ---------------------------------------------------------------- backtests
def _ll(x, n, p):
    return (x * np.log(p) if x else 0.0) + ((n - x) * np.log(1 - p) if n > x else 0.0)


def coverage(hit: np.ndarray, p: float) -> dict:
    """Kupiec (1995) unconditional coverage; Christoffersen (1998) independence and joint tests."""
    n, x = len(hit), int(hit.sum()); a, b = hit[:-1], hit[1:]
    lu = -2 * (_ll(x, n, p) - (_ll(x, n, x / n) if 0 < x < n else 0.0))
    n01, n11 = int(((a == 0) & (b == 1)).sum()), int(((a == 1) & (b == 1)).sum())
    n0, n1 = int((a == 0).sum()), int((a == 1).sum())
    ll1 = (_ll(n01, n0, n01 / n0) if 0 < n01 < n0 else 0.0) + (_ll(n11, n1, n11 / n1) if 0 < n11 < n1 else 0.0)
    s = n01 + n11; ll0 = _ll(s, n - 1, s / (n - 1)) if 0 < s < n - 1 else 0.0
    li = max(-2 * (ll0 - ll1), 0.0)
    return {"x": x, "n": n, "expected": n * p, "pairs": n11, "p_uc": stats.chi2.sf(lu, 1), "p_ind": stats.chi2.sf(li, 1), "p_cc": stats.chi2.sf(lu + li, 2)}


def kupiec_power(n, p, true_p, alpha=0.05):
    rej = [x for x in range(n + 1) if stats.chi2.sf(-2 * (_ll(x, n, p) - (_ll(x, n, x / n) if 0 < x < n else 0.0)), 1) < alpha]
    return stats.binom.pmf(rej, n, true_p).sum()


def tick(r, v, p):
    u = r + v
    return (p - (u < 0)) * u


def dm_test(d: np.ndarray, h: int = 1) -> dict:
    """Diebold-Mariano test with a Bartlett long-run variance (h - 1 lags) and the Harvey-Leybourne-Newbold factor."""
    n, e = len(d), d - d.mean()
    lrv = e @ e / n + 2 * sum((1 - k / h) * (e[k:] @ e[:-k]) / n for k in range(1, h))
    t = d.mean() / np.sqrt(lrv / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return {"t": t, "p": 2 * stats.t.sf(abs(t), n - 1)}


# ---------------------------------------------------------------- binomial tree calibration
def tree_average(r: np.ndarray) -> dict:
    """p = share of up sessions; ln u and ln d = average log return of up and of other sessions."""
    up = r > 0
    return tree_stats(up.mean(), r[up].mean(), r[~up].mean())


def tree_matched(r: np.ndarray) -> dict:
    """Symmetric tree (d = 1/u) that reproduces the sample mean and variance of log returns."""
    m, s = r.mean(), np.sqrt(r.var(ddof=1) + r.mean() ** 2)
    return tree_stats(0.5 * (1 + m / s), s, -s)


def tree_stats(p, lu, ld):
    return {"p": p, "u": np.exp(lu), "d": np.exp(ld), "mean": p * lu + (1 - p) * ld, "sd": np.sqrt(p * (1 - p)) * (lu - ld)}


def tree_quantile(t: dict, n: int, q: float) -> float:
    """Exact q-quantile of the log return over n sessions."""
    i = stats.binom.ppf(q, n, t["p"])
    return i * np.log(t["u"]) + (n - i) * np.log(t["d"])


def rolling_tree(p: pd.Series, h: int, window: int = 100) -> dict:
    lp, r = np.log(p.to_numpy()), np.diff(np.log(p.to_numpy())); z = stats.norm.ppf(0.95); e_t, e_0, ca, cm = [], [], [], []
    for i in range(window, len(lp) - h):                    # r[:i] is known at session i
        w, y = r[i - window:i], lp[i + h] - lp[i]
        a, m = tree_average(w), tree_matched(w)
        e_t.append(y - h * m["mean"]); e_0.append(y)
        ca.append(abs(y - h * a["mean"]) <= z * a["sd"] * np.sqrt(h)); cm.append(abs(y - h * m["mean"]) <= z * m["sd"] * np.sqrt(h))
    e_t, e_0 = np.array(e_t), np.array(e_0)
    return {"h": h, "n": len(e_t), "blocks": len(e_t) // h, "rmse_tree": np.sqrt((e_t ** 2).mean()), "rmse_rw": np.sqrt((e_0 ** 2).mean()),
            "ratio": np.sqrt((e_t ** 2).mean() / (e_0 ** 2).mean()), "dm": dm_test(e_t ** 2 - e_0 ** 2, h),
            "cover_average": np.mean(ca), "cover_matched": np.mean(cm)}


# ---------------------------------------------------------------- main
def main(data: str, out: str) -> None:
    prices = load(data)
    s = 100 * prices.pct_change().dropna(); s["PORT"] = s[TICKERS] @ WEIGHTS
    lr = np.log(prices).diff().dropna(); cols = TICKERS + ["PORT"]
    res: dict = {"data": {"sessions": len(prices), "returns": len(s), "first": str(prices.index[0].date()), "last": str(prices.index[-1].date()),
                          "sessions_2023": int((prices.index.year == 2023).sum())}, "examples": worked_examples()}

    # descriptive statistics and price-limit sessions
    lo, hi = price_limits(prices); low, high = prices == lo, prices == hi; res["desc"] = {}
    for k in cols:
        r = s[k].to_numpy(); jb = stats.jarque_bera(r)
        res["desc"][k] = {"mean": r.mean(), "sd": r.std(ddof=1), "skew": stats.skew(r, bias=False), "exkurt": stats.kurtosis(r, bias=False), "min": r.min(),
                          "min_date": str(s[k].idxmin().date()), "max": r.max(), "max_date": str(s[k].idxmax().date()), "jb": jb.statistic, "jb_p": jb.pvalue,
                          "lb10_p": acorr_ljungbox(r, [10]).lb_pvalue.iloc[0], "arch5_p": het_arch(r - r.mean(), nlags=5, result_object=False)[1]}
        if k in TICKERS:
            res["desc"][k] |= {"start": prices[k].iloc[0], "end": prices[k].iloc[-1], "total": 100 * (prices[k].iloc[-1] / prices[k].iloc[0] - 1),
                               "max_drawdown": 100 * (prices[k] / prices[k].cummax() - 1).min(), "floor": int(low[k].sum()), "ceiling": int(high[k].sum())}
    res["limits"] = {"sessions_any": int(low.any(axis=1).sum()), "sessions_all": int(low.all(axis=1).sum()), "dates_all": [str(d.date()) for d in prices.index[low.all(axis=1)]]}
    res["corr"] = s[TICKERS].corr().to_numpy()

    # full-sample VaR and ES with block-bootstrap intervals
    x = s[cols].to_numpy(); idx = block_bootstrap(x); res["var"] = {}
    pct = lambda v: [float(a) for a in np.percentile(v, [2.5, 97.5])]
    bq = {c: np.quantile(x[idx], 1 - c, axis=1) for c in LEVELS}
    for j, k in enumerate(cols):
        g = var_es_garch(x[:, j], LEVELS); res["var"][k] = {}
        for c in LEVELS:
            hv, he = var_es_hist(x[:, j], c); nv, ne = var_es_normal(x[:, j], c)
            res["var"][k][str(c)] = {"hist": hv, "hist_es": he, "ci": pct(-bq[c][:, j]), "normal": nv, "normal_es": ne, "garch_next": g[c][0], "garch_next_es": g[c][1]}
    res["money"] = {}
    for c in LEVELS:
        v = [res["var"][k][str(c)]["hist"] / 100 * VALUE * w for k, w in zip(TICKERS, WEIGHTS)]; pv = res["var"]["PORT"][str(c)]["hist"] / 100 * VALUE
        gain = -(bq[c][:, :3] @ WEIGHTS) + bq[c][:, 3]
        res["money"][str(c)] = {"stocks": v, "sum": sum(v), "portfolio": pv, "saving": 1 - pv / sum(v), "saving_ci_million": pct(gain / 100 * VALUE)}

    # rolling one-day backtest
    res["backtest"], res["series"] = {}, {}; rng_lv = (0.95, 0.99); T = len(x) - WINDOW
    for j, k in enumerate(cols):
        r, y = x[:, j], x[WINDOW:, j]; f = {m: {c: np.empty(T) for c in rng_lv} for m in ("normal", "hist", "garch")}
        for i in range(T):
            w = r[i:i + WINDOW]; g = var_es_garch(w, rng_lv)
            for c in rng_lv:
                f["normal"][c][i], f["hist"][c][i], f["garch"][c][i] = var_es_normal(w, c)[0], var_es_hist(w, c)[0], g[c][0]
        res["backtest"][k] = {str(c): {m: coverage((y < -f[m][c]).astype(int), 1 - c) | {"mean_var": f[m][c].mean(), "tick": tick(y, f[m][c], 1 - c).mean(),
                                       "dm_vs_hist": dm_test(tick(y, f[m][c], 1 - c) - tick(y, f["hist"][c], 1 - c)) if m != "hist" else None}
                                       for m in f} for c in rng_lv}
        if k == "PORT":
            res["series"] = {"date": [str(d.date()) for d in s.index[WINDOW:]], "r": y, "hist95": f["hist"][.95], "garch95": f["garch"][.95], "hist99": f["hist"][.99], "garch99": f["garch"][.99]}
    res["power"] = {"n": T, "p01_true03": kupiec_power(T, .01, .03), "p05_true10": kupiec_power(T, .05, .10), "size05": kupiec_power(T, .05, .05), "size01": kupiec_power(T, .01, .01)}

    # NKG tree: calibrate on the first 200 returns, forecast the remaining sessions
    r = lr["NKG"].to_numpy(); est = r[:N_EST]; s0, sT, n = float(prices["NKG"].iloc[N_EST]), float(prices["NKG"].iloc[-1]), len(r) - N_EST
    res["tree"] = {"s0": s0, "actual": sT, "n": n, "origin": str(prices.index[N_EST].date()), "target": str(prices.index[-1].date()), "sample_mean": est.mean(), "sample_sd": est.std(ddof=1),
                   "mean_se": est.std(ddof=1) / np.sqrt(N_EST), "log_actual": np.log(sT / s0)}
    z = stats.norm.ppf(0.95)
    for name, t in (("average", tree_average(est)), ("matched", tree_matched(est))):
        m, sd = n * t["mean"], np.sqrt(n) * t["sd"]; full = np.sqrt(sd ** 2 + (n * res["tree"]["mean_se"]) ** 2)
        res["tree"][name] = t | {"log_mean": m, "log_sd": sd, "median": s0 * np.exp(m), "expected": s0 * (t["p"] * t["u"] + (1 - t["p"]) * t["d"]) ** n,
                                 "low": s0 * np.exp(m - z * sd), "high": s0 * np.exp(m + z * sd), "low_exact": s0 * np.exp(tree_quantile(t, n, .05)), "high_exact": s0 * np.exp(tree_quantile(t, n, .95)),
                                 "low_param": s0 * np.exp(m - z * full), "high_param": s0 * np.exp(m + z * full), "z_actual": (np.log(sT / s0) - m) / sd}
    res["tree"]["windows"] = {str(k): {"average": tree_average(est[-k:]), "matched": tree_matched(est[-k:]), "se": est[-k:].std(ddof=1) / np.sqrt(k)} for k in (50, 100, 150, 200)}
    res["rolling"] = {k: {str(h): rolling_tree(prices[k], h) for h in (5, 10, 20)} for k in TICKERS}

    def conv(o):
        if isinstance(o, dict): return {k: conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple, np.ndarray)): return [conv(v) for v in o]
        if isinstance(o, (bool, np.bool_)): return bool(o)
        if isinstance(o, np.integer): return int(o)
        return float(f"{float(o):.8g}") if isinstance(o, (float, np.floating)) else o

    Path(out).mkdir(parents=True, exist_ok=True)
    Path(out, "results.json").write_text(json.dumps(conv(res), indent=1), encoding="utf-8")
    print("written", Path(out, "results.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="../data/daily_prices_2023_2024.csv"); ap.add_argument("--out", default="results")
    a = ap.parse_args(); main(a.data, a.out)
