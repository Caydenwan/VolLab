"""Raw SVI smiles (Gatheral 2004) and static no-arbitrage checks (Gatheral and Jacquier 2014).

Total implied variance w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + sigma^2)), k = log(K / F).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares


@dataclass
class SVI:
    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def w(self, k):
        k = np.asarray(k, float)
        return self.a + self.b * (self.rho * (k - self.m) + np.sqrt((k - self.m) ** 2 + self.sigma ** 2))

    def w1(self, k):
        k = np.asarray(k, float)
        x = k - self.m
        return self.b * (self.rho + x / np.sqrt(x * x + self.sigma ** 2))

    def w2(self, k):
        k = np.asarray(k, float)
        x = k - self.m
        return self.b * self.sigma ** 2 / (x * x + self.sigma ** 2) ** 1.5

    def vol(self, k, T):
        return np.sqrt(np.maximum(self.w(k), 0) / T)

    def g(self, k):
        """Butterfly-arbitrage density factor: the risk-neutral density is g(k) n(d2) / sqrt(w); need g >= 0."""
        k = np.asarray(k, float)
        w, w1, w2 = self.w(k), self.w1(k), self.w2(k)
        return (1 - k * w1 / (2 * w)) ** 2 - w1 ** 2 / 4 * (1 / w + 0.25) + w2 / 2

    def as_list(self):
        return [self.a, self.b, self.rho, self.m, self.sigma]


def fit_svi(k, w, weights=None, T=None, no_arb=False, lam=50.0) -> tuple[SVI, dict]:
    """Least-squares fit of raw SVI to total variance, with the usual parameter bounds and a
    penalty on min w < 0. With no_arb=True, negative values of the density factor g(k) on the
    check grid are penalised as well, which removes butterfly arbitrage at a small cost in fit.
    Several starts; best kept. Errors are reported in implied-vol points."""
    k, w = np.asarray(k, float), np.asarray(w, float)
    wt = np.ones_like(w) if weights is None else np.asarray(weights, float)
    lo = [-1.0, 1e-6, -0.999, -1.0, 1e-4]
    hi = [max(w.max(), 1e-4) * 2, 5.0, 0.999, 1.0, 2.0]

    def resid(p):
        s = SVI(*p)
        r = (s.w(k) - w) * np.sqrt(wt)
        pen = max(0.0, -(p[0] + p[1] * p[4] * np.sqrt(1 - p[2] ** 2))) * 100   # min of w over k
        if not no_arb:
            return np.r_[r, pen]
        gv = s.g(grid)
        gv = np.where(np.isfinite(gv), gv, -1.0)
        return np.r_[r, pen, lam * np.sqrt(len(k) / len(grid)) * np.minimum(gv, 0.0)]

    grid = np.linspace(k.min() - 0.5, k.max() + 0.5, 401)
    best = None
    for rho0 in (-0.7, -0.3, 0.0):
        for s0 in (0.05, 0.2):
            x0 = [max(w.min() * 0.5, 1e-4), 0.1, rho0, k[np.argmin(w)], s0]
            x0 = np.clip(x0, np.array(lo) + 1e-9, np.array(hi) - 1e-9)
            r = least_squares(resid, x0, bounds=(lo, hi), x_scale='jac', max_nfev=4000)
            if best is None or r.cost < best.cost:
                best = r
    s = SVI(*best.x)
    out = {'rmse_w': float(np.sqrt(np.mean((s.w(k) - w) ** 2)))}
    if T is not None:
        iv_fit, iv_mkt = np.sqrt(np.maximum(s.w(k), 0) / T), np.sqrt(w / T)
        err = iv_fit - iv_mkt
        out.update({'rmse_vol': float(np.sqrt(np.mean(err ** 2))), 'max_abs_vol': float(np.abs(err).max())})
    grid = np.linspace(k.min() - 0.5, k.max() + 0.5, 801)
    out['min_g'] = float(np.nanmin(s.g(grid)))
    out['butterfly_free'] = bool(out['min_g'] >= -1e-5)
    return s, out


def calendar_violations(slices: list[tuple[float, SVI]], k_grid=None) -> list[dict]:
    """Total variance must not decrease with maturity at any log-moneyness (no calendar arbitrage)."""
    k_grid = np.linspace(-0.3, 0.1, 81) if k_grid is None else k_grid
    s = sorted(slices, key=lambda x: x[0])
    out = []
    for (T1, a), (T2, b) in zip(s, s[1:]):
        d = b.w(k_grid) - a.w(k_grid)
        if d.min() < -1e-6:
            out.append({'T1': T1, 'T2': T2, 'worst_k': float(k_grid[np.argmin(d)]), 'gap': float(d.min())})
    return out
