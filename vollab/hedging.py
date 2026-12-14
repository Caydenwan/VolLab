"""Delta-hedged option selling on the S&P 500, 1990 onward.

Each start day t: sell one 21-trading-day at-the-money call on the S&P 500 at implied vol sigma_I,
then hold Black-Scholes delta (computed at sigma_I) in the index, rebalanced every `step` days,
with cash earning the T-bill rate and the index paying its dividend yield. Profit is measured at
expiry per 100 of starting spot.

Theory (e.g. Carr and Madan 1998; Ahmad and Wilmott 2005): hedging at implied vol, the profit is
approximately 0.5 * sum_i Gamma_i S_i^2 (sigma_I^2 dt - r_i^2), a gamma-weighted gap between implied
and realised variance. `decomposition` computes that sum so the two can be compared.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import ndtr

from . import bs

N = 21              # trading days to expiry
DT = 1 / 252


def load_market(path) -> pd.DataFrame:
    """Daily S&P 500 level, VIX, T-bill rate and SPY dividend yield, aligned."""
    rd = lambda f: pd.read_csv(f'{path}/{f}', index_col=0, parse_dates=True)
    spx, vix, irx, spy = rd('GSPC.csv')['Close'], rd('VIX.csv')['Close'], rd('IRX.csv')['Close'], rd('SPY.csv')
    # dividend yield: gap between total-return and price-return growth of SPY over the past year
    tr = np.log(spy['Adj Close']).diff()
    pr = np.log(spy['Close']).diff()
    q = (tr - pr).rolling(252, min_periods=200).sum().clip(lower=0)
    df = pd.DataFrame({'S': spx, 'VIX': vix, 'r': np.log(1 + irx / 100), 'q': q}).dropna(subset=['S', 'VIX'])
    df['r'] = df['r'].ffill()
    df['q'] = df['q'].ffill().fillna(0.025)      # 1990-1993 before SPY: about the index's yield then
    return df


def hedge_one(S: np.ndarray, r: float, q: float, sigma_i: float, step: int = 1) -> dict:
    """S has N+1 prices (t=0..N). Short a call struck at S[0]; returns profit per 100 of spot and pieces."""
    K, S0 = S[0], S[0]
    T = N * DT
    prem = float(bs.price(S0, K, T, r, q, sigma_i, 1))
    delta = lambda s, tau: float(np.exp(-q * tau) * ndtr((np.log(s / K) + (r - q + 0.5 * sigma_i ** 2) * tau) / (sigma_i * np.sqrt(tau))))
    d = delta(S0, T)
    cash = prem - d * S0
    gamma_term = 0.0
    for i in range(N):
        tau = (N - i) * DT
        if i % step == 0 and i > 0:
            nd = delta(S[i], tau)
            cash -= (nd - d) * S[i]
            d = nd
        # gamma-weighted variance gap for this day at the start-of-day spot
        d1 = (np.log(S[i] / K) + (r - q + 0.5 * sigma_i ** 2) * tau) / (sigma_i * np.sqrt(tau))
        g = np.exp(-q * tau) * np.exp(-0.5 * d1 * d1) / np.sqrt(2 * np.pi) / (S[i] * sigma_i * np.sqrt(tau))
        ret = np.log(S[i + 1] / S[i])
        gamma_term += 0.5 * g * S[i] ** 2 * (sigma_i ** 2 * DT - ret ** 2)
        cash = cash * np.exp(r * DT) + d * S[i] * (np.exp(q * DT) - 1)
    payoff = max(S[N] - K, 0.0)
    pnl = cash + d * S[N] - payoff
    unhedged = prem * np.exp(r * T) - payoff
    realized = float(np.sqrt(np.sum(np.diff(np.log(S)) ** 2) / T))
    return {'pnl': 100 * pnl / S0, 'unhedged': 100 * unhedged / S0, 'premium': 100 * prem / S0,
            'gamma_theory': 100 * gamma_term / S0, 'realized_vol': realized, 'implied_vol': sigma_i}


def run(df: pd.DataFrame, step: int = 1, vol_shift: float = 0.0, every: int = 1) -> pd.DataFrame:
    """One row per start date (every `every` days). sigma_I = VIX/100 + vol_shift."""
    S = df['S'].to_numpy()
    rows = []
    for t in range(0, len(df) - N, every):
        sig = df['VIX'].iloc[t] / 100 + vol_shift
        out = hedge_one(S[t:t + N + 1], df['r'].iloc[t], df['q'].iloc[t], sig, step)
        out['date'] = df.index[t]
        rows.append(out)
    return pd.DataFrame(rows).set_index('date')
