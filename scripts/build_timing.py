"""Term-structure test (docs/protocol.md): design 2006-08..2015-12, choice frozen, then holdout once.

    python scripts/build_timing.py design
    python scripts/build_timing.py holdout
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vollab import hedging  # noqa: E402

DESIGN = ('2006-08-01', '2015-12-31')
HOLDOUT = ('2016-01-01', None)
RULES = ['Always', 'Contango', 'Premium', 'Both']
CHOSEN = 'Contango'   # frozen 2026-12-14 from reports/timing_design.json, before the holdout was run


def trades() -> pd.DataFrame:
    df = hedging.load_market(ROOT / 'private_data')
    vix3m = pd.read_csv(ROOT / 'private_data' / 'VIX3M.csv', index_col=0, parse_dates=True)['Close']
    df['VIX3M'] = vix3m.reindex(df.index)
    df['rv21'] = np.log(df.S).diff().rolling(21).std() * np.sqrt(252) * 100
    df = df.loc['2006-07-17':]
    t = hedging.run(df, step=1, every=21)
    sig = df.loc[t.index]
    t['Always'] = t.pnl
    t['Contango'] = np.where(sig.VIX < sig.VIX3M, t.pnl, 0.0)
    t['Premium'] = np.where(sig.VIX > sig.rv21, t.pnl, 0.0)
    t['Both'] = np.where((sig.VIX < sig.VIX3M) & (sig.VIX > sig.rv21), t.pnl, 0.0)
    for r in RULES:
        t[r + '_on'] = t[r] != 0 if r != 'Always' else True
    return t


def stats(x: pd.Series, on: pd.Series) -> dict:
    return {'mean': float(x.mean()), 'std': float(x.std()), 'ratio': float(x.mean() / x.std() * np.sqrt(12)),
            'traded': float(np.mean(on)), 'worst': float(x.min()), 'p5': float(x.quantile(0.05)), 'n': int(len(x))}


def table(t, lo, hi):
    w = t.loc[lo:hi]
    return {r: stats(w[r], w[r + '_on']) for r in RULES}


def boot_p(a: np.ndarray, b: np.ndarray, block=6, n=4000, seed=3) -> float:
    rng = np.random.default_rng(seed)
    T = len(a)
    f = lambda x: x.mean() / x.std()
    worse = 0
    for _ in range(n):
        idx = np.concatenate([np.arange(s, s + block) % T for s in rng.integers(0, T, T // block + 1)])[:T]
        worse += f(a[idx]) - f(b[idx]) <= 0
    return worse / n


def main(stage: str) -> None:
    t = trades()
    out_dir = ROOT / 'reports'
    if stage == 'design':
        d = table(t, *DESIGN)
        ok = [r for r in RULES if d[r]['worst'] >= d['Always']['worst'] - 1e-12]
        best = max(ok, key=lambda r: (round(d[r]['ratio'], 6), -RULES.index(r)))
        (out_dir / 'timing_design.json').write_text(json.dumps({'protocol': 'docs/protocol.md', 'design': d, 'eligible': ok, 'chosen': best}, indent=1))
        print(pd.DataFrame(d).T.round(3).to_string()); print('chosen:', best)
        return
    assert CHOSEN, 'freeze CHOSEN after the design stage'
    res = {'chosen': CHOSEN, 'design': table(t, *DESIGN), 'holdout': table(t, *HOLDOUT)}
    h = t.loc[HOLDOUT[0]:]
    res['p_ratio_gain_holdout'] = boot_p(h[CHOSEN].to_numpy(), h['Always'].to_numpy())
    res['series'] = {'date': [str(x.date()) for x in t.index], **{r: t[r].round(4).tolist() for r in RULES}}
    (out_dir / 'timing_holdout.json').write_text(json.dumps({k: v for k, v in res.items() if k != 'series'}, indent=1))
    (ROOT / 'web' / 'data' / 'timing.json').write_text(json.dumps(res, separators=(',', ':')))
    print(pd.DataFrame(res['holdout']).T.round(3).to_string()); print('p', res['p_ratio_gain_holdout'])


if __name__ == '__main__':
    main(sys.argv[1])
