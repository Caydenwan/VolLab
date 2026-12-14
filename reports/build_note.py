"""Research note PDF from the result files: reports/VolLab_Research_Note.pdf.

    pip install matplotlib playwright && playwright install chromium
    python reports/build_note.py
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / 'web' / 'data'
S, H, T, M, O = (json.loads((D / f).read_text()) for f in ('surface.json', 'hedging.json', 'timing.json', 'mc.json', 'oos.json'))
BLUE, ORANGE, INK, GRAY, RED, GREEN = '#257de0', '#d9822b', '#1d1d1f', '#8e8e93', '#c0392b', '#1f8a4c'
plt.rcParams.update({'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#999',
                     'axes.labelcolor': '#333', 'xtick.color': '#555', 'ytick.color': '#555', 'axes.titlesize': 9.5,
                     'axes.titleweight': 'bold', 'axes.titlelocation': 'left'})


def svg(fig) -> str:
    buf = io.StringIO()
    fig.savefig(buf, format='svg', bbox_inches='tight')
    plt.close(fig)
    return buf.getvalue()[buf.getvalue().index('<svg'):]


def sviv(p, k, t):
    a, b, r, m, s = p
    return np.sqrt(np.maximum(a + b * (r * (k - m) + np.sqrt((k - m) ** 2 + s * s)), 0) / t)


def fig_smile():
    e = next(x for x in S['expiries'] if x['days'] > 40 and x['expiration'] in S['heston']['curves'])
    P = e['points']
    k = np.array(P['k'])
    g = np.linspace(k.min(), k.max(), 200)
    hc = S['heston']['curves'][e['expiration']]
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    ax.vlines(k, np.array(P['iv_bid']) * 100, np.array(P['iv_ask']) * 100, color='#c7c7cc', lw=1)
    ax.scatter(k, np.array(P['iv']) * 100, s=3, color=INK, zorder=3, label='Market mid')
    ax.plot(g, sviv(e['svi'], g, e['T']) * 100, color=BLUE, lw=1.6, label='SVI (no-arbitrage)')
    hk = np.array(hc['k'])
    hv = np.array([np.nan if v is None else v for v in hc['iv']])
    m = (hk >= k.min()) & (hk <= k.max())
    ax.plot(hk[m], hv[m] * 100, color=ORANGE, lw=1.4, label='Heston (one set)')
    ax.set(title=f"SPY smile, {round(e['days'])} days", xlabel='log(K / F)', ylabel='Implied vol, %')
    ax.legend(frameon=False, fontsize=7)
    return svg(fig)


def fig_heston():
    hb = S['heston']['by_expiry']
    days = [round(next(x['days'] for x in S['expiries'] if x['expiration'] == k)) for k in hb]
    x = np.arange(len(hb))
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    ax.bar(x - .2, [v['svi_rmse'] * 100 for v in hb.values()], .4, color=BLUE, label='SVI, per expiry')
    ax.bar(x + .2, [v['heston_rmse'] * 100 for v in hb.values()], .4, color=ORANGE, label='Heston, one set')
    ax.set_xticks(x, [f'{d}d' for d in days])
    ax.set(title='Fit error by expiry', ylabel='RMSE, vol points')
    ax.legend(frameon=False, fontsize=7)
    return svg(fig)


def fig_scatter():
    s, f = H['series'], H['theory_fit']
    x, y = np.array(s['theory']), np.array(s['pnl'])
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    ax.scatter(x, y, s=5, c=np.where(y >= 0, GREEN, RED), alpha=.7)
    lim = [min(x.min(), y.min()) - .2, max(x.max(), y.max()) + .2]
    ax.plot(lim, lim, color=GRAY, lw=.8, ls='--')
    ax.set(title='Hedged profit vs theory, one dot per month', xlabel='½ ΣΓS²(σ_I²Δt − r²), % of spot', ylabel='Actual profit, % of spot')
    ax.text(.03, .93, f"R² {f['r2']:.2f}, slope {f['slope']:.2f}", transform=ax.transAxes, fontsize=8)
    return svg(fig)


def fig_cum():
    s = H['series']
    import pandas as pd
    d = pd.to_datetime(s['date'])
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    for key, lab, c in (('pnl', 'Daily hedge, at VIX', BLUE), ('below', '2 pts below VIX', '#9bbfe9'), ('weekly', 'Weekly hedge', ORANGE), ('unhedged', 'No hedge', GRAY)):
        ax.plot(d, np.cumsum(s[key]), color=c, lw=1.3, label=lab)
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.YearLocator(8))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.set(title='Cumulative profit, % of spot', ylabel='Sum of monthly profit, %')
    ax.legend(frameon=False, fontsize=7)
    return svg(fig)


def pct(x, d=2):
    return f'{x:.{d}f}%'


def html():
    V = H['variants']
    v0 = V['Daily hedge, priced at VIX']
    hb = S['heston']['by_expiry']
    first = list(hb)[0]
    sv = S['expiries']
    raw_arb = sum(not e['unconstrained']['butterfly_free'] for e in sv)
    med = np.median([e['rmse_vol'] for e in sv]) * 100
    rows = ''.join(f"<tr><td>{k}</td><td>{pct(v['mean'])}</td><td>{pct(v['std'])}</td><td>{v['win_rate']*100:.0f}%</td><td>{pct(v['worst'])}</td></tr>" for k, v in V.items())
    trows = ''.join(f"<tr><td>{r}{' (chosen)' if r == T['chosen'] else ''}</td><td>{T['design'][r]['ratio']:.2f}</td><td>{pct(T['design'][r]['worst'])}</td><td>{T['holdout'][r]['ratio']:.2f}</td><td>{pct(T['holdout'][r]['worst'])}</td></tr>" for r in ('Always', 'Contango', 'Premium', 'Both'))
    crows = ''.join(f"<tr><td>{k}</td><td>{pct(v['worst_trade'])}</td><td>{v['worst_date']}</td><td>{v['implied']*100:.0f}%</td><td>{v['realized']*100:.0f}%</td></tr>" for k, v in H['crises'].items())
    P = S['heston']['params']
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
@page {{ size: Letter; margin: 0.6in 0.65in; }}
body {{ font: 9.6pt/1.42 'Helvetica Neue', Arial, sans-serif; color: #1d1d1f; }}
h1 {{ font-size: 19pt; margin: 0 0 2px; letter-spacing: -.01em; }} h2 {{ font-size: 11.5pt; margin: 14px 0 4px; }}
.by {{ color: #6e6e73; margin-bottom: 10px; }} p {{ margin: 4px 0 6px; }}
.box {{ background: #f2f6fc; border-radius: 6px; padding: 8px 11px; margin: 8px 0; }} .box li {{ margin: 2px 0; }}
.two {{ display: flex; gap: 14px; }} .two > div {{ flex: 1; }} svg {{ width: 100%; height: auto; }}
table {{ border-collapse: collapse; width: 100%; font-size: 8.6pt; margin: 4px 0; }}
th, td {{ border-bottom: 1px solid #e5e5ea; padding: 3px 5px; text-align: right; }} th:first-child, td:first-child {{ text-align: left; }}
th {{ color: #6e6e73; font-weight: 500; }} .small {{ font-size: 8.2pt; color: #555; }} .pb {{ page-break-before: always; }}
</style></head><body>
<h1>VolLab: what option prices say, and what selling them earned</h1>
<div class="by">Yunhao (Cayden) Wan · Independent research · {S['asof'][:10]} · github.com/Caydenwan/VolLab</div>
<div class="box"><b>Findings</b><ul>
<li>On {S['n_quotes']:,} out-of-the-money SPY quotes across {S['n_expiries']} expiries, raw SVI fits each smile to a median {med:.2f} vol points, but {raw_arb} of {S['n_expiries']} freely fitted slices imply a negative density. A penalty on Gatheral-Jacquier's g(k) removes the arbitrage in all of them.</li>
<li>One Heston parameter set misses the short end: {hb[first]['heston_rmse']*100:.2f} vol points at {round(sv[[e['expiration'] for e in sv].index(first)]['days'])} days against {hb[first]['svi_rmse']*100:.2f} for SVI; vol of variance {P['xi']:.2f} violates the Feller condition.</li>
<li>Selling a one-month at-the-money S&P 500 call at the VIX and delta-hedging daily earned {pct(v0['mean'])} of spot a month over {v0['n']} months since 1990 (95% interval {pct(H['ci_mean_daily_vix'][0])} to {pct(H['ci_mean_daily_vix'][1])}), positive in {v0['win_rate']*100:.0f}% of months, worst {pct(v0['worst'])}.</li>
<li>The gamma-weighted gap between implied and realised variance explains that profit almost entirely: R² {H['theory_fit']['r2']:.2f}, slope {H['theory_fit']['slope']:.2f}.</li>
<li>A pre-registered rule to sell only in VIX contango, chosen on 2006-2015, did not improve results on 2016 onward (mean/std {T['holdout']['Contango']['ratio']:.2f} vs {T['holdout']['Always']['ratio']:.2f}; bootstrap p {T['p_ratio_gain_holdout']:.2f}).</li></ul></div>

<h2>1. The surface</h2>
<p>Discount factors come from the 13-week T-bill. Each expiry's forward is the median of K + (C − P)/D over the eight strikes nearest the money; estimating the discount factor from parity as well proved ill-conditioned on these quotes. Out-of-the-money mids are inverted with Black's formula on the forward (Brent's method). Quotes with spreads above 25% of mid, |log(K/F)| above 0.35, or under 7 days to expiry are dropped. SVI (Gatheral 2004) is fitted per expiry with weights 1/(bid-ask in vol)². Heston (characteristic function in the Albrecher et al. 2007 form, prices by the Lewis 2001 integral) is calibrated once on six expiries.</p>
<div class="two"><div>{fig_smile()}</div><div>{fig_heston()}</div></div>
<p>Same-day out-of-sample test: with only the six calibration expiries, Heston prices the {O['n_expiries']} expiries in between at {O['pooled_rmse']['heston_oos']*100:.2f} vol points of error, while simply interpolating SVI total variance in maturity gets {O['pooled_rmse']['svi_interp_oos']*100:.2f} (each expiry's own SVI fit: {O['pooled_rmse']['svi_own_fit']*100:.2f}). Heston wins on {O['heston_better_in']} of {O['n_expiries']}. Its value lies in a consistent dynamic for path-dependent pricing, not in filling today's surface.</p>
<p class="small">Calendar check: total variance must rise with maturity at every strike in the shared range. {len(S['calendar_violations'])} adjacent pairs fail it; both involve the 9-day expiry, which has only 19 usable quotes. Heston: v0 {P['v0']:.3f}, κ {P['kappa']:.2f}, θ {P['theta']:.3f}, ξ {P['xi']:.2f}, ρ {P['rho']:.2f}.</p>

<h2>2. Delta-hedged option selling, 1990-{H['data']['last'][:4]}</h2>
<p>Every 21 trading days the strategy sells a 21-day at-the-money call on the S&P 500 at an implied vol equal to the VIX. It holds Black-Scholes delta at that vol, rebalanced daily, with cash at the T-bill rate and the index paying its dividend yield, taken from SPY's total minus price return. Profit is measured at expiry. If you hedge at implied vol, theory says the profit is ½ Σ Γ S² (σ_I² Δt − r²) along the path (Carr and Madan 1998; Ahmad and Wilmott 2005). That is a gamma-weighted gap between the variance you sold and the variance that happened.</p>
<div class="two"><div>{fig_scatter()}</div><div>{fig_cum()}</div></div>
<table><tr><th>Variant</th><th>Mean / month</th><th>Std</th><th>Months positive</th><th>Worst</th></tr>{rows}</table>
<p class="small">Hedging removes the bet on market direction: monthly std falls from {pct(V['No hedge, priced at VIX']['std'])} unhedged to {pct(v0['std'])}. Unhedged, the short call also earns less, because the index rose more often than not. The VIX is a variance-swap rate that is usually above at-the-money implied vol, so pricing at the VIX flatters the seller: two vol points lower halves the mean. Rebalancing less often barely changes the mean ({pct(H['frequency'][0]['mean'])} daily, {pct(H['frequency'][-1]['mean'])} every 21 days) but the hedging error grows like the square root of the interval: its std divided by √days stays between {min(x['err_std']/x['step']**.5 for x in H['frequency'][1:]):.2f} and {max(x['err_std']/x['step']**.5 for x in H['frequency'][1:]):.2f} from 2 to 21 days.</p>

<h2>3. Crises</h2>
<table><tr><th>Window (all start days)</th><th>Worst trade</th><th>Started</th><th>Sold at</th><th>Realised</th></tr>{crows}</table>
<p>The losses come in the months when realised volatility jumps far above what was sold: the 2020 trade sold at 40% met 95% realised. They are the dots far to the left in the scatter: the same variance gap, with the sign reversed.</p>

<h2>4. Can you skip the bad months? A pre-registered test</h2>
<p>Before running it, I wrote down four rules (always; only when the VIX is below the 3-month VIX; only when the VIX is above the past month's realised vol; both), a design period (2006-2015), a choice rule (highest mean/std with no worse a worst month) and a holdout (2016 onward, run once).</p>
<table><tr><th>Rule</th><th>Design mean/std ×√12</th><th>Design worst</th><th>Holdout mean/std ×√12</th><th>Holdout worst</th></tr>{trows}</table>
<p>Contango looked useful in the design years because it sat out the 2008 spike. Out of sample it did nothing: the trades started on 2018-01-19 and 2020-02-21 were both sold in contango, and both lost, and the filter then skipped recovery months. The term structure inverts after a shock begins, not before.</p>

<h2>5. Checks on the code</h2>
<p>{29} unit tests cover several checks. Put-call parity; every Greek against central finite differences; implied vol round trips from 5% to 200%. SVI recovering its own parameters, and the arbitrage detector flagging a known bad slice. Heston collapsing to Black-Scholes as ξ → 0, matching a 400,000-path Monte Carlo, satisfying parity and recovering known parameters from its own prices. Monte Carlo: an arithmetic Asian call priced with a geometric control variate (Kemna and Vorst 1990), standard error {M['control'][-1]['se']:.5f} against {M['plain'][-1]['se']:.4f} plain at 256,000 paths; a discretely monitored up-and-out call matching the continuous formula only after the Broadie-Glasserman-Kou barrier shift ({M['barrier']['mc']:.3f} ± {M['barrier']['mc_se']:.3f} vs {M['barrier']['bgk_formula']:.3f}). Hedging: zero profit on a path that realises exactly the implied vol, and the full premium kept on a flat path.</p>

<h2>Limitations</h2>
<p>The surface results describe one snapshot; a weekly workflow appends each new snapshot's fits to a history file, so later work can test the fits out of sample. There are no option bid-ask costs or margin, and mean/std is not a fund Sharpe ratio, since short volatility has fat left tails. SPY options are American, though out-of-the-money quotes limit the effect. Yahoo quotes are not exchange-synchronised. Nothing here is investment advice.</p>
</body></html>"""


async def main():
    from playwright.async_api import async_playwright
    out = ROOT / 'reports' / 'VolLab_Research_Note.pdf'
    async with async_playwright() as p:
        b = await p.chromium.launch()
        pg = await b.new_page()
        await pg.set_content(html())
        await pg.pdf(path=str(out), format='Letter', print_background=True)
        await b.close()
    print(out)


if __name__ == '__main__':
    asyncio.run(main())
