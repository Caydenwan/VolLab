"""From a raw option chain snapshot to an implied-volatility surface.

1. Forward and discount factor per expiry from put-call parity: C - P = D (F - K), fitted by least
   squares on the strikes nearest the money. No assumption on rates or dividends is needed.
2. Out-of-the-money quotes only (puts below F, calls above), mid price, Black implied vol on the forward.
3. Filters: both sides quoted, relative spread at most 25% of mid, |log(K/F)| <= 0.35, 7 days or more.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import bs

MIN_DAYS = 7
MAX_SPREAD = 0.25
MAX_K = 0.35


def parity_forward(calls: pd.DataFrame, puts: pd.DataFrame, D: float, n_near: int = 8):
    """Forward from put-call parity, F = K + (C - P) / D, median over the strikes nearest the money.
    The discount factor D comes from the T-bill rate: estimating it from parity too is ill-conditioned."""
    m = calls.merge(puts, on='strike', suffixes=('_c', '_p'))
    m = m[(m.bid_c > 0) & (m.bid_p > 0) & (m.ask_c > m.bid_c) & (m.ask_p > m.bid_p)]
    if len(m) < 4:
        return None
    cp = (m.bid_c + m.ask_c) / 2 - (m.bid_p + m.ask_p) / 2
    near = m.assign(cp=cp).iloc[cp.abs().argsort()[:n_near]]
    f = near.strike + near.cp / D
    return float(f.median()), float(f.max() - f.min())


def build(chain: pd.DataFrame, asof: pd.Timestamp, r: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (points, expiries). points: one row per usable OTM quote with T, k, iv, w."""
    pts, exps = [], []
    for exp, g in chain.groupby('expiration'):
        T = (pd.Timestamp(exp) + pd.Timedelta(hours=16) - asof).total_seconds() / (365.25 * 86400)
        days = T * 365.25
        if days < MIN_DAYS:
            continue
        calls, puts = g[g.kind == 'C'], g[g.kind == 'P']
        D = float(np.exp(-r * T))
        fd = parity_forward(calls[['strike', 'bid', 'ask']], puts[['strike', 'bid', 'ask']], D)
        if fd is None:
            continue
        F, f_range = fd
        q_side = []
        for _, row in g.iterrows():
            K = row.strike
            otm = (row.kind == 'P' and K < F) or (row.kind == 'C' and K >= F)
            if not otm or not (row.bid > 0 and row.ask > row.bid):
                continue
            mid = (row.bid + row.ask) / 2
            if (row.ask - row.bid) / mid > MAX_SPREAD:
                continue
            k = np.log(K / F)
            if abs(k) > MAX_K:
                continue
            kind = 1 if row.kind == 'C' else -1
            # Black on the forward: price = D * Black(F, K); equivalent to BSM with S=F, r=q
            iv = bs.implied_vol(mid / D, F, K, T, 0.0, 0.0, kind)
            if not np.isfinite(iv):
                continue
            q_side.append({'expiration': exp, 'T': T, 'days': days, 'K': K, 'k': k, 'kind': kind, 'mid': mid,
                           'bid': row.bid, 'ask': row.ask, 'iv': iv, 'w': iv * iv * T,
                           'iv_bid': bs.implied_vol(row.bid / D, F, K, T, 0, 0, kind),
                           'iv_ask': bs.implied_vol(row.ask / D, F, K, T, 0, 0, kind),
                           'vendor_iv': row.get('impliedVolatility', np.nan)})
        if len(q_side) >= 8:
            pts += q_side
            exps.append({'expiration': exp, 'T': T, 'days': days, 'F': F, 'D': D, 'forward_range': f_range, 'n': len(q_side)})
    return pd.DataFrame(pts), pd.DataFrame(exps)
