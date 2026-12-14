"""Delta-hedging study and Monte Carlo convergence -> web/data/hedging.json, web/data/mc.json,
reports/hedging_summary.json.

    python scripts/build_hedging.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vollab import hedging, mc  # noqa: E402

CRISES = {'1997 Asia / 1998 LTCM': ('1997-10-01', '1998-10-31'), '2008 GFC': ('2008-08-01', '2008-12-31'),
          '2011 US downgrade': ('2011-07-15', '2011-09-30'), '2018 Volmageddon': ('2018-01-15', '2018-03-31'),
          '2020 COVID': ('2020-02-15', '2020-04-30'), '2022 inflation': ('2022-01-01', '2022-10-31')}


def stats(x: pd.Series) -> dict:
    return {'mean': float(x.mean()), 'std': float(x.std()), 'win_rate': float((x > 0).mean()),
            'worst': float(x.min()), 'p5': float(x.quantile(0.05)), 'best': float(x.max()), 'n': int(len(x)),
            'sharpe_ann': float(x.mean() / x.std() * np.sqrt(12))}


def block_bootstrap_ci(x: np.ndarray, block=6, n=4000, seed=1):
    rng = np.random.default_rng(seed)
    T = len(x)
    means = np.empty(n)
    for i in range(n):
        idx = np.concatenate([np.arange(s, s + block) % T for s in rng.integers(0, T, T // block + 1)])[:T]
        means[i] = x[idx].mean()
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def main():
    df = hedging.load_market(ROOT / 'private_data')
    base = hedging.run(df, step=1, every=21)
    variants = {
        'Daily hedge, priced at VIX': base,
        'Daily hedge, priced 2 vol points below VIX': hedging.run(df, step=1, vol_shift=-0.02, every=21),
        'Weekly hedge, priced at VIX': hedging.run(df, step=5, every=21),
        'No hedge, priced at VIX': base.assign(pnl=base.unhedged),
    }
    allday = hedging.run(df, step=1, every=1)
    x, y = base.gamma_theory.to_numpy(), base.pnl.to_numpy()
    slope, icpt = np.polyfit(x, y, 1)
    r2 = float(np.corrcoef(x, y)[0, 1] ** 2)
    halves = {'1990-2007': base.loc[:'2007'], '2008-2026': base.loc['2008':]}
    crises = {}
    for c, (lo, hi) in CRISES.items():
        w = allday.loc[lo:hi]
        crises[c] = {'worst_trade': float(w.pnl.min()), 'worst_date': str(w.pnl.idxmin().date()),
                     'mean': float(w.pnl.mean()), 'implied': float(w.loc[w.pnl.idxmin(), 'implied_vol']),
                     'realized': float(w.loc[w.pnl.idxmin(), 'realized_vol'])}
    vrp = (base.implied_vol - base.realized_vol)
    # hedge frequency: the hedging error (actual minus gamma theory) should grow like sqrt(interval)
    freq = []
    for st in (1, 2, 3, 5, 7, 10, 21):
        r_ = base if st == 1 else hedging.run(df, step=st, every=21)
        err = r_.pnl - base.gamma_theory
        freq.append({'step': st, 'mean': float(r_.pnl.mean()), 'std': float(r_.pnl.std()), 'err_std': float(err.std())})
    res = {
        'data': {'first': str(df.index[0].date()), 'last': str(df.index[-1].date()), 'days': int(len(df)),
                 'sources': 'S&P 500 index, VIX, 13-week T-bill (Yahoo Finance); dividend yield from SPY total vs price return'},
        'design': {'maturity_days': hedging.N, 'strike': 'at the money (spot)', 'starts': 'every 21 trading days (non-overlapping)'},
        'variants': {k: stats(v.pnl) for k, v in variants.items()},
        'ci_mean_daily_vix': block_bootstrap_ci(base.pnl.to_numpy()),
        'theory_fit': {'slope': float(slope), 'intercept': float(icpt), 'r2': r2},
        'halves': {k: stats(v.pnl) for k, v in halves.items()},
        'crises': crises,
        'vrp': {'mean_vol_points': float(vrp.mean() * 100), 'share_positive': float((vrp > 0).mean())},
        'series': {'date': [str(d.date()) for d in base.index], 'pnl': base.pnl.round(4).tolist(),
                   'theory': base.gamma_theory.round(4).tolist(), 'implied': base.implied_vol.round(4).tolist(),
                   'realized': base.realized_vol.round(4).tolist(), 'unhedged': base.unhedged.round(4).tolist(),
                   'weekly': variants['Weekly hedge, priced at VIX'].pnl.round(4).tolist(),
                   'below': variants['Daily hedge, priced 2 vol points below VIX'].pnl.round(4).tolist()},
        'vix_last': float(df.VIX.iloc[-1]),
        'frequency': freq,
    }
    (ROOT / 'web' / 'data' / 'hedging.json').write_text(json.dumps(res, separators=(',', ':')))
    summ = {k: v for k, v in res.items() if k != 'series'}
    (ROOT / 'reports' / 'hedging_summary.json').write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1)[:3000])

    # Monte Carlo convergence: arithmetic Asian call, 12 monthly fixings
    S0, K, T, r, q, sig = 100.0, 100.0, 1.0, 0.04, 0.015, 0.2
    ref, ref_se = mc.asian_call(S0, K, T, r, q, sig, 12, 2_000_000, 'control', seed=99)
    conv = {'reference': ref, 'reference_se': ref_se, 'paths': [], 'plain': [], 'antithetic': [], 'control': []}
    for n in (1_000, 4_000, 16_000, 64_000, 256_000):
        conv['paths'].append(n)
        for m in ('plain', 'antithetic', 'control'):
            p, se = mc.asian_call(S0, K, T, r, q, sig, 12, n, m, seed=n)
            conv[m].append({'price': p, 'se': se})
    H, nb = 125.0, 250
    bm, bse = mc.up_and_out_call_mc(S0, K, H, T, r, q, sig, nb, 60_000, seed=4)
    conv['barrier'] = {'H': H, 'steps': nb, 'mc': bm, 'mc_se': bse,
                       'continuous_formula': mc.up_and_out_call_closed(S0, K, H, T, r, q, sig),
                       'bgk_formula': mc.up_and_out_call_closed(S0, K, mc.bgk_barrier(H, sig, T, nb), T, r, q, sig)}
    conv['geometric_closed'] = mc.geometric_asian_call(S0, K, T, r, q, sig, 12)
    (ROOT / 'web' / 'data' / 'mc.json').write_text(json.dumps(conv, indent=1))
    print(json.dumps(conv, indent=1)[:1500])


if __name__ == '__main__':
    main()
