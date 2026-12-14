"""Black-Scholes-Merton prices, Greeks and implied volatility (continuous dividend yield q).

All functions are vectorised over numpy arrays. kind is +1 for a call, -1 for a put.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

SQRT2PI = np.sqrt(2 * np.pi)


def _pdf(x):
    return np.exp(-0.5 * x * x) / SQRT2PI


def d1d2(S, K, T, r, q, sigma):
    S, K, T, sigma = map(np.asarray, (S, K, T, sigma))
    v = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / v
    return d1, d1 - v


def price(S, K, T, r, q, sigma, kind=1):
    d1, d2 = d1d2(S, K, T, r, q, sigma)
    kind = np.asarray(kind)
    return kind * (S * np.exp(-q * T) * ndtr(kind * d1) - K * np.exp(-r * T) * ndtr(kind * d2))


def greeks(S, K, T, r, q, sigma, kind=1) -> dict:
    """Analytic delta, gamma, vega (per 1.00 vol), theta (per year), rho (per 1.00 rate)."""
    d1, d2 = d1d2(S, K, T, r, q, sigma)
    kind = np.asarray(kind)
    dq, dr = np.exp(-q * T), np.exp(-r * T)
    sqT = np.sqrt(T)
    delta = kind * dq * ndtr(kind * d1)
    gamma = dq * _pdf(d1) / (S * sigma * sqT)
    vega = S * dq * _pdf(d1) * sqT
    theta = (-S * dq * _pdf(d1) * sigma / (2 * sqT)
             - kind * r * K * dr * ndtr(kind * d2) + kind * q * S * dq * ndtr(kind * d1))
    rho = kind * K * T * dr * ndtr(kind * d2)
    return {'delta': delta, 'gamma': gamma, 'vega': vega, 'theta': theta, 'rho': rho}


def implied_vol(p, S, K, T, r, q, kind=1, lo=1e-4, hi=5.0) -> float:
    """Brent root of price(sigma) - p. Returns nan if p is outside the no-arbitrage bounds."""
    fwd_disc = S * np.exp(-q * T)
    k_disc = K * np.exp(-r * T)
    intrinsic = max(kind * (fwd_disc - k_disc), 0.0)
    upper = fwd_disc if kind == 1 else k_disc
    if not (intrinsic + 1e-12 < p < upper - 1e-12):
        return np.nan
    f = lambda s: float(price(S, K, T, r, q, s, kind)) - p
    if f(lo) > 0 or f(hi) < 0:
        return np.nan
    return brentq(f, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=200)


def implied_vol_vec(p, S, K, T, r, q, kind):
    p, K, T, kind = np.broadcast_arrays(np.asarray(p, float), np.asarray(K, float), np.asarray(T, float), np.asarray(kind))
    out = np.full(p.shape, np.nan)
    for i in np.ndindex(p.shape):
        out[i] = implied_vol(p[i], S, K[i], T[i], r, q, int(kind[i]))
    return out
