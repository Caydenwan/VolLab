"""Heston (1993) model: characteristic function, Lewis (2001) pricing integral, calibration, and an
Euler full-truncation Monte Carlo for cross-checks.

Parameters: v0 (initial variance), kappa (mean reversion), theta (long-run variance),
xi (vol of variance), rho (spot-variance correlation).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from . import bs

# Gauss-Legendre nodes on [0, U] for the Lewis integral
_U = 200.0
_N = 256
_x, _wgl = np.polynomial.legendre.leggauss(_N)
_u = 0.5 * _U * (_x + 1)
_w = 0.5 * _U * _wgl


@dataclass
class Heston:
    v0: float
    kappa: float
    theta: float
    xi: float
    rho: float

    def as_list(self):
        return [self.v0, self.kappa, self.theta, self.xi, self.rho]

    def feller(self) -> float:
        return 2 * self.kappa * self.theta - self.xi ** 2

    def cf(self, u, T):
        """E[exp(i u ln(S_T / F_T))], the 'little Heston trap' form (Albrecher et al. 2007)."""
        u = np.asarray(u, complex)
        k, th, xi, rho, v0 = self.kappa, self.theta, self.xi, self.rho, self.v0
        b = k - rho * xi * 1j * u
        d = np.sqrt(b * b + xi * xi * (1j * u + u * u))
        g = (b - d) / (b + d)
        e = np.exp(-d * T)
        C = k * th / xi ** 2 * ((b - d) * T - 2 * np.log((1 - g * e) / (1 - g)))
        D = (b - d) / xi ** 2 * (1 - e) / (1 - g * e)
        return np.exp(C + D * v0)

    def call(self, S, K, T, r, q):
        """Lewis (2001): C = S e^{-qT} - sqrt(S K) e^{-(r+q)T/2} / pi * int_0^inf Re[e^{iuk} phi(u - i/2)] / (u^2 + 1/4) du,
        with k = ln(F / K) written relative to the forward."""
        S, K, T = float(S), np.atleast_1d(np.asarray(K, float)), float(T)
        F = S * np.exp((r - q) * T)
        x = np.log(F / K)
        phi = self.cf(_u - 0.5j, T)
        integrand = np.real(np.exp(1j * np.outer(x, _u)) * phi[None, :]) / (_u ** 2 + 0.25)
        integral = integrand @ _w
        return np.exp(-r * T) * (F - np.sqrt(F * K) / np.pi * integral)

    def price(self, S, K, T, r, q, kind):
        c = self.call(S, K, T, r, q)
        kind = np.asarray(kind)
        put = c - S * np.exp(-q * T) + np.asarray(K) * np.exp(-r * T)
        return np.where(kind == 1, c, put)


def calibrate(quotes, S, r, q, x0=None) -> tuple[Heston, dict]:
    """Fit Heston to implied vols, minimising vega-weighted price errors (close to IV errors)."""
    K, T, iv, kind = (np.asarray(quotes[c], float) for c in ('K', 'T', 'iv', 'kind'))
    kind = kind.astype(int)
    mkt = bs.price(S, K, T, r, q, iv, kind)
    vega = np.maximum(bs.greeks(S, K, T, r, q, iv, kind)['vega'], 1e-3 * S)
    Ts = np.unique(T)

    def model_prices(p):
        h = Heston(*p)
        out = np.empty_like(K)
        for t in Ts:
            m = T == t
            out[m] = h.price(S, K[m], t, r, q, kind[m])
        return out

    def resid(p):
        return (model_prices(p) - mkt) / vega

    lo, hi = [1e-4, 0.05, 1e-4, 0.01, -0.999], [1.0, 20.0, 1.0, 5.0, 0.5]
    starts = [x0] if x0 is not None else []
    atm = float(np.median(iv[np.abs(np.log(K / S)) < 0.05])) if (np.abs(np.log(K / S)) < 0.05).any() else float(np.median(iv))
    starts += [[atm ** 2, 2.0, atm ** 2, 0.6, -0.7], [atm ** 2, 5.0, (atm * 1.2) ** 2, 1.2, -0.8], [atm ** 2, 1.0, (atm * 0.9) ** 2, 0.4, -0.5]]
    best = None
    for s0 in starts:
        s0 = np.clip(s0, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
        r_ = least_squares(resid, s0, bounds=(lo, hi), max_nfev=300, x_scale='jac')
        if best is None or r_.cost < best.cost:
            best = r_
    h = Heston(*best.x)
    mp = model_prices(best.x)
    model_iv = bs.implied_vol_vec(mp, S, K, T, r, q, kind)
    err = model_iv - iv
    ok = np.isfinite(err)
    return h, {'rmse_vol': float(np.sqrt(np.mean(err[ok] ** 2))), 'max_abs_vol': float(np.abs(err[ok]).max()),
               'model_iv': model_iv, 'feller': float(h.feller()), 'n': int(len(K))}


def simulate(h: Heston, S0, T, r, q, n_paths, n_steps, seed=0):
    """Euler full truncation (Lord, Koekkoek and van Dijk 2010); returns terminal prices."""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    x = np.full(n_paths, np.log(S0))
    v = np.full(n_paths, h.v0)
    for _ in range(n_steps):
        z1 = rng.standard_normal(n_paths)
        z2 = h.rho * z1 + np.sqrt(1 - h.rho ** 2) * rng.standard_normal(n_paths)
        vp = np.maximum(v, 0)
        x += (r - q - 0.5 * vp) * dt + np.sqrt(vp * dt) * z1
        v += h.kappa * (h.theta - vp) * dt + h.xi * np.sqrt(vp * dt) * z2
    return np.exp(x)
