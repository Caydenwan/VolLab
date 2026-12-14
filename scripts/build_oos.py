"""Same-day out-of-sample test: models fitted on 6 expiries, judged on the other expiries' quotes.

* Heston: the one parameter set calibrated on the 6 expiries prices every other expiry.
* SVI benchmark: total variance interpolated linearly in maturity between the two nearest calibration
  slices, at the same log-moneyness (a standard way to fill a surface between fitted slices).

Only expiries between the first and last calibration expiry and quotes with |log(K/F)| <= 0.25 count.

    python scripts/build_oos.py      # reads web/data/surface.json, writes web/data/oos.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vollab import bs, heston, svi  # noqa: E402


def main() -> None:
    S = json.loads((ROOT / 'web' / 'data' / 'surface.json').read_text())
    hp = S['heston']['params']
    h = heston.Heston(hp['v0'], hp['kappa'], hp['theta'], hp['xi'], hp['rho'])
    S0, r = S['spot'], S['r']
    E = {e['expiration']: e for e in S['expiries']}
    cal = sorted(S['heston']['by_expiry'], key=lambda k: E[k]['T'])
    Tc = [E[k]['T'] for k in cal]
    rows = []
    for exp, e in E.items():
        if exp in cal or not (Tc[0] < e['T'] < Tc[-1]):
            continue
        k = np.array(e['points']['k'])
        iv = np.array(e['points']['iv'])
        K = np.array(e['points']['K'])
        kind = np.array(e['points']['kind']).astype(int)
        m = np.abs(k) <= 0.25
        k, iv, K, kind = k[m], iv[m], K[m], kind[m]
        T = e['T']
        q_i = r - np.log(e['F'] / S0) / T
        hpx = h.price(S0, K, T, r, q_i, kind)
        hiv = bs.implied_vol_vec(hpx, S0, K, T, r, q_i, kind)
        j = int(np.searchsorted(Tc, T))
        a, b = E[cal[j - 1]], E[cal[j]]
        wa, wb = svi.SVI(*a['svi']).w(k), svi.SVI(*b['svi']).w(k)
        wt = wa + (wb - wa) * (T - a['T']) / (b['T'] - a['T'])
        siv = np.sqrt(np.maximum(wt, 0) / T)
        own = svi.SVI(*e['svi']).vol(k, T)
        ok = np.isfinite(hiv)
        rmse = lambda x: float(np.sqrt(np.mean((x[ok] - iv[ok]) ** 2)))
        rows.append({'expiration': exp, 'days': e['days'], 'n': int(ok.sum()), 'between': [cal[j - 1], cal[j]],
                     'heston_oos': rmse(hiv), 'svi_interp_oos': rmse(siv), 'svi_own_fit': rmse(own)})
    agg = {key: float(np.sqrt(np.average([x[key] ** 2 for x in rows], weights=[x['n'] for x in rows])))
           for key in ('heston_oos', 'svi_interp_oos', 'svi_own_fit')}
    heston_wins = sum(x['heston_oos'] < x['svi_interp_oos'] for x in rows)
    out = {'calibration_expiries': cal, 'expiries': rows, 'pooled_rmse': agg, 'heston_better_in': heston_wins, 'n_expiries': len(rows)}
    (ROOT / 'web' / 'data' / 'oos.json').write_text(json.dumps(out, indent=1))
    for x in rows:
        print(f"{x['expiration']} {x['days']:6.0f}d n={x['n']:3d}  heston {x['heston_oos']*100:5.2f}  svi-interp {x['svi_interp_oos']*100:5.2f}  own-svi {x['svi_own_fit']*100:5.2f}")
    print('pooled', {k: round(v * 100, 2) for k, v in agg.items()}, 'heston better in', heston_wins, 'of', len(rows))


if __name__ == '__main__':
    main()
