"""Closed-form and lattice pricing tools: factor models, bonds, dividend discount, binomial trees, GBM, options.

Every function works on plain numbers or NumPy arrays; `worked_examples()` returns the figures quoted in the report.
"""
from __future__ import annotations

from math import comb, exp, log, sqrt

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


# ---------------------------------------------------------------- factor models
def factor_covariance(beta: np.ndarray, var_f: np.ndarray, var_e: np.ndarray) -> np.ndarray:
    """Cov(R) = B Cov(F) B' + Cov(e) with uncorrelated factors and specific risks."""
    return beta @ np.diag(var_f) @ beta.T + np.diag(var_e)


def apt_return(rf: float, beta, premium) -> float:
    return rf + float(np.dot(beta, premium))


# ---------------------------------------------------------------- bonds
def bond_price(y: float, coupon: float, face: float, years: int) -> float:
    t = np.arange(1, years + 1)
    return float((coupon / (1 + y) ** t).sum() + face / (1 + y) ** years)


def bond_ytm(price: float, coupon: float, face: float, years: int) -> float:
    return brentq(lambda y: bond_price(y, coupon, face, years) - price, -0.5, 2.0)


def bond_risk(y: float, coupon: float, face: float, years: int) -> dict:
    """Macaulay duration, modified duration and convexity for annual payments."""
    t = np.arange(1, years + 1)
    pv = np.where(t == years, coupon + face, coupon) / (1 + y) ** t
    p = pv.sum()
    dur = float((t * pv).sum() / p)
    return {"price": float(p), "duration": dur, "modified": dur / (1 + y),
            "convexity": float((t * (t + 1) * pv).sum() / p / (1 + y) ** 2)}


# ---------------------------------------------------------------- stocks
def gordon_required_return(price: float, d0: float, g: float) -> float:
    if price <= 0:
        raise ValueError("price must be positive")
    return g + d0 * (1 + g) / price


def tree_moments(s0: float, u: float, d: float, p: float, n: int) -> dict:
    """Moments of S_n for a multiplicative binomial tree with real-world probability p."""
    m1, m2 = p * u + (1 - p) * d, p * u * u + (1 - p) * d * d
    return {"mean": s0 * m1 ** n, "var": s0 ** 2 * (m2 ** n - m1 ** (2 * n)),
            "log_mean": n * (p * log(u) + (1 - p) * log(d)), "log_sd": sqrt(n * p * (1 - p)) * log(u / d)}


def gbm_interval(s0: float, mu: float, sigma: float, t: float, level: float = 0.95) -> dict:
    z, m, s = norm.ppf(0.5 + level / 2), log(s0) + (mu - sigma ** 2 / 2) * t, sigma * sqrt(t)
    return {"mean": s0 * exp(mu * t), "var": s0 ** 2 * exp(2 * mu * t) * (exp(sigma ** 2 * t) - 1),
            "median": exp(m), "low": exp(m - z * s), "high": exp(m + z * s)}


# ---------------------------------------------------------------- options
def black_scholes(s: float, x: float, t: float, sigma: float, r: float) -> dict:
    if min(s, x, t, sigma) <= 0:
        raise ValueError("s, x, t and sigma must be positive")
    d1 = (log(s / x) + (r + sigma ** 2 / 2) * t) / (sigma * sqrt(t))
    d2 = d1 - sigma * sqrt(t)
    c = s * norm.cdf(d1) - x * exp(-r * t) * norm.cdf(d2)
    return {"d1": d1, "d2": d2, "call": c, "put": c - s + x * exp(-r * t), "delta": norm.cdf(d1)}


def tree_option(s: float, x: float, t: float, r: float, u: float, d: float, n: int, kind: str = "call") -> float:
    """European option on an n-step tree, discounted expectation under the risk-neutral probability."""
    dt = t / n
    q = (exp(r * dt) - d) / (u - d)
    if not 0 < q < 1:
        raise ValueError("d < exp(r dt) < u is required (no arbitrage)")
    sign = 1 if kind == "call" else -1
    return exp(-r * t) * sum(comb(n, i) * q ** i * (1 - q) ** (n - i) * max(sign * (s * u ** i * d ** (n - i) - x), 0.0)
                             for i in range(n + 1))


def crr_option(s: float, x: float, t: float, sigma: float, r: float, n: int, kind: str = "call") -> float:
    u = exp(sigma * sqrt(t / n))
    return tree_option(s, x, t, r, u, 1 / u, n, kind)


# ---------------------------------------------------------------- examples used in the report
def worked_examples() -> dict:
    beta, vf, ve = np.array([[3, -1], [2, 4], [5, 2.0]]), np.array([.015, .021]), np.array([.0013, .0025, .0011])
    w = np.array([.3, .6, .1]); bp = beta.T @ w
    fac, spec = float(bp ** 2 @ vf), float(w ** 2 @ ve)
    out = {"factor": {"cov": factor_covariance(beta, vf, ve).tolist(), "beta_p": bp.tolist(), "factor_var": fac, "specific_var": spec,
                      "total_var": fac + spec, "factor_share": fac / (fac + spec)},
           "capm": {"premium": (.148 - .14) / .1, "rf": .14 - (.148 - .14) / .1},
           "apt": {"replica": apt_return(.05, [1, 1], [.08, -.02]), "portfolio_x": apt_return(.04, [.5, .75], [.06, .08])}}

    out["ytm"] = bond_ytm(104.125, 7.125, 100, 10)
    z = bond_risk(.08, 0, 10_000, 10)
    out["zero"] = z | {"up20": bond_price(.082, 0, 10_000, 10) - z["price"], "down30": bond_price(.077, 0, 10_000, 10) - z["price"],
                       "up20_linear": -z["modified"] * .002 * z["price"], "down30_linear": z["modified"] * .003 * z["price"]}
    b = bond_risk(.07, 70_000, 1_000_000, 6); dy = .02
    lin, quad = -b["modified"] * dy * b["price"], .5 * b["convexity"] * dy ** 2 * b["price"]
    act = bond_price(.09, 70_000, 1_000_000, 6) - b["price"]
    out["coupon"] = b | {"up10_actual": bond_price(.071, 70_000, 1_000_000, 6) - b["price"], "up10_linear": -b["modified"] * .001 * b["price"],
                         "up200_actual": act, "up200_linear": lin, "up200_convex": lin + quad, "err_linear": lin - act, "err_convex": lin + quad - act}

    a = bond_risk(.10, 6_000, 100_000, 3); debt = 100_000_000 / 1.12 ** 2; wa = (2 - 1) / (a["duration"] - 1)
    out["immunisation"] = {"debt_pv": debt, "price_a": a["price"], "duration_a": a["duration"], "w_a": wa, "w_b": 1 - wa,
                           "units_a": debt * wa / a["price"], "units_b": debt * (1 - wa) / 92_000}

    out["gordon_k"] = gordon_required_return(73_000, 1_680, .085)
    out["tree2"] = tree_moments(100, 1.25, .8, .7, 2)
    t10 = tree_moments(100_000, 1.25, .8, .7, 10)
    out["tree10"] = t10 | {"exp_log": 100_000 * exp(t10["log_mean"])}
    out["gbm_c"], out["gbm_b"] = gbm_interval(35_000, .15, .20, 1), gbm_interval(15_000, .20, .30, .5)
    out["bs"], out["parity"] = black_scholes(52, 50, .25, .30, .12), black_scholes(30, 29, 1 / 3, .25, .05)
    out["one_step"] = {"q": (exp(.1 / 12) - .9) / .2, "call": tree_option(50, 39, 1 / 12, .10, 1.1, .9, 1), "put": tree_option(50, 39, 1 / 12, .10, 1.1, .9, 1, "put")}
    out["convergence"] = {str(n): crr_option(52, 50, .25, .30, .12, n) for n in (1, 5, 10, 25, 50, 100, 200, 500)}
    return out
