"""Monte Carlo for path-dependent options under Black-Scholes, with variance reduction, checked
against closed forms.

* Arithmetic Asian call: plain, antithetic, and geometric-Asian control variate (Kemna and Vorst 1990).
* Up-and-out call, monitored discretely: plain MC against the continuous closed form (Reiner and
  Rubinstein 1991) with the Broadie, Glasserman and Kou (1997) shift of the barrier.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

from . import bs


def gbm_paths(S0, T, r, q, sigma, n_paths, n_steps, rng, antithetic=False):
    dt = T / n_steps
    z = rng.standard_normal((n_paths // 2 if antithetic else n_paths, n_steps))
    if antithetic:
        z = np.vstack([z, -z])
    inc = (r - q - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * z
    return S0 * np.exp(np.cumsum(inc, axis=1))       # S at t_1..t_n (excludes t_0)


def geometric_asian_call(S0, K, T, r, q, sigma, n):
    """Closed form for a discretely monitored geometric-average call (fixings at t_1..t_n)."""
    dt = T / n
    mu = np.log(S0) + (r - q - 0.5 * sigma ** 2) * dt * (n + 1) / 2
    var = sigma ** 2 * dt * (n + 1) * (2 * n + 1) / (6 * n)
    sd = np.sqrt(var)
    d1 = (mu - np.log(K) + var) / sd
    d2 = d1 - sd
    return np.exp(-r * T) * (np.exp(mu + 0.5 * var) * ndtr(d1) - K * ndtr(d2))


def asian_call(S0, K, T, r, q, sigma, n_fix, n_paths, method='plain', seed=0):
    """Returns (price, standard error)."""
    rng = np.random.default_rng(seed)
    S = gbm_paths(S0, T, r, q, sigma, n_paths, n_fix, rng, antithetic=(method == 'antithetic'))
    disc = np.exp(-r * T)
    pay = disc * np.maximum(S.mean(axis=1) - K, 0)
    if method == 'antithetic':
        h = n_paths // 2
        pair = 0.5 * (pay[:h] + pay[h:])
        return float(pair.mean()), float(pair.std(ddof=1) / np.sqrt(h))
    if method == 'control':
        geo = disc * np.maximum(np.exp(np.log(S).mean(axis=1)) - K, 0)
        c = np.cov(pay, geo)
        beta = c[0, 1] / c[1, 1]
        adj = pay - beta * (geo - geometric_asian_call(S0, K, T, r, q, sigma, n_fix))
        return float(adj.mean()), float(adj.std(ddof=1) / np.sqrt(n_paths))
    return float(pay.mean()), float(pay.std(ddof=1) / np.sqrt(n_paths))


def up_and_out_call_closed(S, K, H, T, r, q, sigma):
    """Continuously monitored up-and-out call, K < H (Reiner and Rubinstein 1991; Haug 2007)."""
    if S >= H:
        return 0.0
    v = sigma * np.sqrt(T)
    mu = (r - q - 0.5 * sigma ** 2) / sigma ** 2
    x1 = np.log(S / K) / v + (1 + mu) * v
    x2 = np.log(S / H) / v + (1 + mu) * v
    y1 = np.log(H * H / (S * K)) / v + (1 + mu) * v
    y2 = np.log(H / S) / v + (1 + mu) * v
    dq, dr = np.exp(-q * T), np.exp(-r * T)
    A = S * dq * ndtr(x1) - K * dr * ndtr(x1 - v)
    B = S * dq * ndtr(x2) - K * dr * ndtr(x2 - v)
    C = S * dq * (H / S) ** (2 * (mu + 1)) * ndtr(-y1) - K * dr * (H / S) ** (2 * mu) * ndtr(-y1 + v)
    D = S * dq * (H / S) ** (2 * (mu + 1)) * ndtr(-y2) - K * dr * (H / S) ** (2 * mu) * ndtr(-y2 + v)
    return float(A - B + C - D)


def up_and_out_call_mc(S0, K, H, T, r, q, sigma, n_steps, n_paths, seed=0):
    rng = np.random.default_rng(seed)
    S = gbm_paths(S0, T, r, q, sigma, n_paths, n_steps, rng)
    alive = S.max(axis=1) < H
    pay = np.exp(-r * T) * np.maximum(S[:, -1] - K, 0) * alive
    return float(pay.mean()), float(pay.std(ddof=1) / np.sqrt(n_paths))


def bgk_barrier(H, sigma, T, n_steps):
    """Broadie-Glasserman-Kou: a discrete up barrier behaves like a continuous one at H e^{0.5826 sigma sqrt(dt)}."""
    return H * np.exp(0.5826 * sigma * np.sqrt(T / n_steps))


def european_check(S0, K, T, r, q, sigma, n_paths, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n_paths)
    ST = S0 * np.exp((r - q - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * z)
    pay = np.exp(-r * T) * np.maximum(ST - K, 0)
    return float(pay.mean()), float(pay.std(ddof=1) / np.sqrt(n_paths)), float(bs.price(S0, K, T, r, q, sigma, 1))
