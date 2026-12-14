"""Surface study on one SPY chain snapshot -> web/data/surface.json and reports/surface_summary.json.

    python scripts/build_surface.py private_data/yahoo_spy_chain.csv "2026-12-14 11:55"
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vollab import bs, heston, surface, svi  # noqa: E402

HESTON_DAYS = (17, 46, 107, 198, 368, 732)   # one expiry per bucket, nearest match


def main(chain_path: str, asof: str) -> None:
    chain = pd.read_csv(chain_path)
    asof = pd.Timestamp(asof)
    irx = pd.read_csv(ROOT / 'private_data' / 'IRX.csv', index_col=0, parse_dates=True)['Close']
    spy = pd.read_csv(ROOT / 'private_data' / 'SPY.csv', index_col=0, parse_dates=True)['Close']
    r = float(np.log(1 + irx.loc[:asof.normalize()].iloc[-1] / 100))
    P, E = surface.build(chain, asof, r)
    # quotes taken outside market hours have zero or stale bids: keep the last good surface instead
    if len(E) < 10 or len(P) < 1000:
        print(f'only {len(P)} usable quotes in {len(E)} expiries; surface not updated')
        return

    slices, out_exp = [], []
    for _, e in E.iterrows():
        g = P[P.expiration == e.expiration].sort_values('k')
        # weight by 1/(bid-ask in vol)^2, capped, so wide quotes count less
        spread = (g.iv_ask - g.iv_bid).clip(lower=0.002).fillna(0.02)
        wts = 1 / spread ** 2 / (1 / spread ** 2).mean()
        s_raw, info_raw = svi.fit_svi(g.k, g.w, weights=wts, T=e['T'])
        s, info = svi.fit_svi(g.k, g.w, weights=wts, T=e['T'], no_arb=True)
        inside = float(((s.vol(g.k, e['T']) >= g.iv_bid - 1e-4) & (s.vol(g.k, e['T']) <= g.iv_ask + 1e-4)).mean())
        slices.append((e['T'], s))
        atm = float(s.vol(0.0, e['T']))
        skew = float((s.vol(np.log(0.95), e['T']) - s.vol(np.log(1.05), e['T'])))
        out_exp.append({'expiration': e.expiration, 'days': round(e.days, 2), 'T': e['T'], 'F': e.F, 'D': e.D,
                        'n': int(e.n), 'svi': s.as_list(), 'rmse_vol': info['rmse_vol'], 'max_abs_vol': info['max_abs_vol'],
                        'inside_spread': inside, 'min_g': info['min_g'], 'butterfly_free': info['butterfly_free'],
                        'atm_vol': atm, 'skew_95_105': skew,
                        'unconstrained': {'svi': s_raw.as_list(), 'rmse_vol': info_raw['rmse_vol'], 'min_g': info_raw['min_g'],
                                          'butterfly_free': info_raw['butterfly_free']},
                        'points': g[['K', 'k', 'iv', 'iv_bid', 'iv_ask', 'kind']].round(6).to_dict('list')})
    cal = svi.calendar_violations(slices)

    # Heston on a cross-section of expiries, OTM quotes within |k| <= 0.25
    pick = sorted({int(np.argmin(np.abs(E.days.to_numpy() - d))) for d in HESTON_DAYS})
    S0 = float(E.F.iloc[0] * E.D.iloc[0] * np.exp(0))  # spot implied by the shortest forward (q ~ r over a week)
    S0 = float(spy.loc[:asof.normalize()].iloc[-1]) if abs(S0 / spy.iloc[-1] - 1) > 0.01 else S0
    rows = []
    for i in pick:
        e = E.iloc[i]
        g = P[(P.expiration == e.expiration) & (P.k.abs() <= 0.25)]
        q_impl = r - np.log(e.F / S0) / e['T']
        for _, row in g.iterrows():
            rows.append({'K': row.K, 'T': e['T'], 'iv': row.iv, 'kind': row.kind, 'q': q_impl, 'expiration': e.expiration})
    H = pd.DataFrame(rows)
    q_avg = float(np.average(H.q, weights=H['T']))
    # use each expiry's own forward: rescale strikes so a single q reproduces it
    H['K_adj'] = H.K * np.exp((H.q - q_avg) * H['T'])
    quotes = {'K': H.K_adj.to_numpy(), 'T': H['T'].to_numpy(), 'iv': H.iv.to_numpy(), 'kind': H.kind.to_numpy()}
    hm, hinfo = heston.calibrate(quotes, S0, r, q_avg)
    H['heston_iv'] = hinfo['model_iv']
    by_exp = H.groupby('expiration').apply(lambda g: float(np.sqrt(np.nanmean((g.heston_iv - g.iv) ** 2))), include_groups=False)
    svi_by_exp = {x['expiration']: x['rmse_vol'] for x in out_exp}
    heston_curves = {}
    for i in pick:
        e = E.iloc[i]
        kk = np.linspace(-0.3, 0.15 if e.days < 60 else 0.25, 61)
        Kq = S0 * np.exp((r - q_avg) * e['T']) * np.exp(kk)
        kind = np.where(kk >= 0, 1, -1)
        pr = hm.price(S0, Kq, e['T'], r, q_avg, kind)
        heston_curves[e.expiration] = {'k': kk.round(4).tolist(),
                                       'iv': [None if not np.isfinite(v) else round(float(v), 5) for v in bs.implied_vol_vec(pr, S0, Kq, e['T'], r, q_avg, kind)]}

    res = {'asof': str(asof), 'source': 'SPY option chain, Yahoo Finance bid/ask snapshot', 'spot': S0, 'r': r,
           'n_quotes': int(len(P)), 'n_expiries': int(len(E)), 'expiries': out_exp, 'calendar_violations': cal,
           'heston': {'params': dict(zip(['v0', 'kappa', 'theta', 'xi', 'rho'], hm.as_list())), 'feller': hinfo['feller'],
                      'rmse_vol': hinfo['rmse_vol'], 'max_abs_vol': hinfo['max_abs_vol'], 'n': hinfo['n'], 'q': q_avg,
                      'by_expiry': {k: {'heston_rmse': float(v), 'svi_rmse': svi_by_exp[k]} for k, v in by_exp.items()},
                      'curves': heston_curves}}
    (ROOT / 'web' / 'data').mkdir(parents=True, exist_ok=True)
    (ROOT / 'web' / 'data' / 'surface.json').write_text(json.dumps(res, separators=(',', ':'), default=float))
    summ = {k: v for k, v in res.items() if k not in ('expiries',)}
    summ['heston'] = {k: v for k, v in res['heston'].items() if k != 'curves'}
    summ['svi'] = [{**{k: x[k] for k in ('expiration', 'days', 'n', 'rmse_vol', 'max_abs_vol', 'inside_spread', 'min_g', 'butterfly_free', 'atm_vol', 'skew_95_105')},
                    'raw_rmse_vol': x['unconstrained']['rmse_vol'], 'raw_min_g': x['unconstrained']['min_g'], 'raw_arb_free': x['unconstrained']['butterfly_free']} for x in out_exp]
    (ROOT / 'reports').mkdir(exist_ok=True)
    (ROOT / 'reports' / 'surface_summary.json').write_text(json.dumps(summ, indent=1, default=float))
    # keep one row per expiry per snapshot, so later runs build a surface history (fits only, no quotes)
    hist_path = ROOT / 'reports' / 'surface_history.csv'
    hp = res['heston']['params']
    new_rows = pd.DataFrame([{'asof': str(asof), 'expiration': x['expiration'], 'days': x['days'], 'F': x['F'],
                              'atm_vol': x['atm_vol'], 'skew_95_105': x['skew_95_105'], 'svi_rmse': x['rmse_vol'],
                              'raw_arb_free': x['unconstrained']['butterfly_free'],
                              **dict(zip(['a', 'b', 'rho', 'm', 'sigma'], x['svi'])),
                              **{f'heston_{k}': v for k, v in hp.items()}, 'heston_rmse': res['heston']['rmse_vol']} for x in out_exp])
    if hist_path.exists():
        old = pd.read_csv(hist_path)
        new_rows = pd.concat([old[old.asof != str(asof)], new_rows], ignore_index=True)
    new_rows.round(6).to_csv(hist_path, index=False)
    print(pd.DataFrame(summ['svi']).round(4).to_string())
    print('calendar violations', cal)
    print('heston', {k: round(v, 4) for k, v in res['heston']['params'].items()}, 'rmse', round(hinfo['rmse_vol'], 4), 'feller', round(hinfo['feller'], 4))
    print(pd.DataFrame(summ['heston']['by_expiry']).T.round(4))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
