// VolLab front end: surface (SVI, Heston), delta-hedging study, pricer, Monte Carlo. Data from ./data/*.json.
const $ = s => document.querySelector(s);
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const pct = (x, d = 1) => (x * 100).toFixed(d) + '%';
const num = (x, d = 2) => Number(x).toFixed(d);
const charts = new Map();
const narrow = () => window.innerWidth < 760;
const AX = {axisLine: {lineStyle: {color: '#c7c7cc'}}, splitLine: {lineStyle: {color: '#eeeef0'}}, axisLabel: {color: '#6e6e73'}, nameTextStyle: {color: '#6e6e73'}};
const TIP = {backgroundColor: 'rgba(255,255,255,.97)', borderColor: '#e5e5ea', textStyle: {color: '#1d1d1f', fontSize: 12}};
const C = {mkt: '#1d1d1f', svi: '#257de0', raw: '#9bbfe9', heston: '#d9822b', pos: '#1f8a4c', neg: '#c0392b', gray: '#8e8e93'};
function draw(id, opt) {
  const el = document.getElementById(id); if (!el) return;
  let c = charts.get(id); if (!c) { c = echarts.init(el, null, {renderer: 'canvas'}); charts.set(id, c); }
  c.setOption({animation: false, textStyle: {fontFamily: 'inherit'}, ...opt}, true);
}
window.addEventListener('resize', () => charts.forEach(c => c.resize()));
function segs(id, items, on) {
  return `<div class="segs" id="${id}">${items.map(([v, l]) => `<button class="seg ${String(v) === String(on) ? 'on' : ''}" data-v="${v}">${esc(l)}</button>`).join('')}</div>`;
}
function bindSegs(id, fn) {
  $('#' + id).addEventListener('click', e => { const b = e.target.closest('[data-v]'); if (!b) return;
    $('#' + id).querySelectorAll('.seg').forEach(s => s.classList.toggle('on', s === b)); fn(b.dataset.v); });
}

// ------------------------------------------------------------ Black-Scholes in the browser (pricer)
const ncdf = x => { const t = 1 / (1 + 0.2316419 * Math.abs(x)); const d = 0.3989422804014327 * Math.exp(-x * x / 2);
  const p = d * t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))); return x >= 0 ? 1 - p : p; };
const npdf = x => Math.exp(-x * x / 2) / Math.sqrt(2 * Math.PI);
function bsAll(S, K, T, r, q, v, kind) {
  const sq = Math.sqrt(T), d1 = (Math.log(S / K) + (r - q + v * v / 2) * T) / (v * sq), d2 = d1 - v * sq;
  const dq = Math.exp(-q * T), dr = Math.exp(-r * T), k = kind;
  return {price: k * (S * dq * ncdf(k * d1) - K * dr * ncdf(k * d2)), delta: k * dq * ncdf(k * d1), gamma: dq * npdf(d1) / (S * v * sq),
    vega: S * dq * npdf(d1) * sq / 100, theta: (-S * dq * npdf(d1) * v / (2 * sq) - k * r * K * dr * ncdf(k * d2) + k * q * S * dq * ncdf(k * d1)) / 365,
    rho: k * K * T * dr * ncdf(k * d2) / 100};
}

// ------------------------------------------------------------ data
let SURF, HEDGE, MC, TIM, OOS;
const state = {exp: null, hv: 'scatter'};
Promise.all(['surface', 'hedging', 'mc', 'timing', 'oos'].map(f => fetch(`./data/${f}.json`, {cache: 'no-cache'}).then(r => r.json())))
  .then(([s, h, m, t, o]) => { SURF = s; HEDGE = h; MC = m; TIM = t; OOS = o; render(); })
  .catch(e => { $('#app').innerHTML = `<p class="loading">Could not load data: ${esc(e.message)}</p>`; });

function render() {
  const S = SURF, H = HEDGE, V = H.variants['Daily hedge, priced at VIX'];
  const exps = S.expiries, hb = S.heston.by_expiry;
  const hKeys = Object.keys(hb);
  const hRmse = hKeys.map(k => hb[k].heston_rmse), sRmse = hKeys.map(k => hb[k].svi_rmse);
  const rawArb = exps.filter(e => !e.unconstrained.butterfly_free).length;
  state.exp = state.exp || (exps.find(e => e.days > 40 && hb[e.expiration]) || exps[0]).expiration;
  $('#app').innerHTML = `
  <section class="hero"><span class="pill">Real SPY quotes · S&P 500 and VIX since 1990 · every formula checked against a closed form or Monte Carlo</span>
    <h1>What option prices say,<br>and what selling them earned.</h1>
    <p>An implied-volatility surface for SPY built from a live bid/ask snapshot, fitted with arbitrage-free SVI and with the Heston model; then 36 years of
    selling one-month S&P 500 options and delta-hedging them, checked against the textbook formula that says where the profit comes from.</p></section>

  <div class="kpis">
    <div class="kpi"><span>SVI fit error (median over ${exps.length} expiries)</span><strong>${num(median(exps.map(e => e.rmse_vol)) * 100, 2)} vol pts</strong><small>Heston on 6 expiries: ${num(S.heston.rmse_vol * 100, 2)} vol pts</small></div>
    <div class="kpi"><span>Raw SVI slices with butterfly arbitrage</span><strong>${rawArb} of ${exps.length}</strong><small>${exps.filter(e => !e.butterfly_free).length} after the no-arbitrage penalty</small></div>
    <div class="kpi"><span>Delta-hedged short call, per month</span><strong>+${num(V.mean, 2)}%</strong><small>of spot, ${pct(V.win_rate, 0)} of months positive, worst ${num(V.worst, 1)}%</small></div>
    <div class="kpi"><span>Explained by implied minus realised variance</span><strong>R² ${num(H.theory_fit.r2, 2)}</strong><small>${H.series.date.length} non-overlapping months, ${H.data.first.slice(0, 4)}-${H.data.last.slice(0, 4)}</small></div></div>

  <section class="section" id="surface"><h2>1 · The SPY volatility surface</h2>
    <p class="sub">${S.n_quotes.toLocaleString()} out-of-the-money quotes across ${S.n_expiries} expiries, ${esc(S.asof.slice(0, 16))} ET. Forward per expiry from put-call parity; implied vol from the mid; bid and ask vols shown as the band.</p>
    <div class="card"><div class="row"><div><h3>Smile for one expiry</h3><p class="sub" style="margin:0">Dots: market mid. Band: bid to ask. Blue: arbitrage-free SVI. Light blue: unconstrained SVI. Orange: Heston (6 expiries).</p></div>
      <select id="exp">${exps.map(e => `<option value="${e.expiration}" ${e.expiration === state.exp ? 'selected' : ''}>${e.expiration} · ${Math.round(e.days)} days${hb[e.expiration] ? ' · Heston' : ''}</option>`).join('')}</select></div>
      <div id="smile" class="chart"></div><div id="smile-note" class="note"></div></div>
    <div class="grid2">
      <div class="card"><h3>Term structure</h3><p class="sub">At-the-money vol and skew (95% minus 105% strike vol) from the SVI fits.</p><div id="term" class="chart" style="height:340px"></div></div>
      <div class="card"><h3>SVI vs Heston, same quotes</h3><p class="sub">Root-mean-square error in vol points. One Heston parameter set must fit every expiry at once.</p><div id="hvs" class="chart" style="height:340px"></div></div></div>
    <div class="card"><h3>Out of sample on the same day: fill the gaps between fitted expiries</h3>
      <p class="sub">Both models see only the 6 calibration expiries, then price the ${OOS.n_expiries} expiries in between (|log(K/F)| ≤ 0.25). Heston uses its one parameter set; the benchmark interpolates SVI total variance linearly in maturity.</p>
      <div id="oos" class="chart" style="height:320px"></div>
      <p class="note">Pooled error: Heston ${num(OOS.pooled_rmse.heston_oos * 100, 2)} vol points, interpolated SVI ${num(OOS.pooled_rmse.svi_interp_oos * 100, 2)}, each expiry's own SVI fit, in sample, ${num(OOS.pooled_rmse.svi_own_fit * 100, 2)}. Heston wins on ${OOS.heston_better_in} of ${OOS.n_expiries} expiries. The structural model is not the better tool for filling a surface on the day; its value is a consistent dynamic for pricing path-dependent products.</p></div>
    <div class="card"><h3>Fit and arbitrage checks, every expiry</h3><div class="scroll-x"><table class="table"><thead><tr><th class="left">Expiry</th><th>Days</th><th>Quotes</th><th>ATM vol</th><th>Skew 95-105</th><th>SVI error</th><th>Inside bid-ask</th><th>Raw SVI arbitrage-free</th><th>Raw SVI error</th></tr></thead>
      <tbody>${exps.map(e => `<tr><td class="left">${e.expiration}</td><td>${Math.round(e.days)}</td><td>${e.n}</td><td>${pct(e.atm_vol)}</td><td>${num(e.skew_95_105 * 100, 1)}</td>
        <td>${num(e.rmse_vol * 100, 2)}</td><td>${pct(e.inside_spread, 0)}</td><td class="${e.unconstrained.butterfly_free ? 'pos' : 'neg'}">${e.unconstrained.butterfly_free ? 'yes' : 'no (g < 0)'}</td><td>${num(e.unconstrained.rmse_vol * 100, 2)}</td></tr>`).join('')}</tbody></table></div>
      <p class="note">Butterfly check: the risk-neutral density implied by a slice is proportional to g(k), which must stay non-negative (Gatheral and Jacquier 2014), tested on the quoted range plus 0.5 in log-moneyness either side. Calendar check: total variance must rise with maturity at every strike; ${S.calendar_violations.length} adjacent pair${S.calendar_violations.length === 1 ? '' : 's'} among the 1-day-apart weeklies break it, by up to ${num(Math.max(0, ...S.calendar_violations.map(c => -c.gap)) * 1e4, 1)} bp of total variance, on the 9-day expiry, which has only 19 usable quotes.
      Heston: v0 ${num(S.heston.params.v0, 3)}, kappa ${num(S.heston.params.kappa, 2)}, theta ${num(S.heston.params.theta, 3)}, xi ${num(S.heston.params.xi, 2)}, rho ${num(S.heston.params.rho, 2)}; the Feller condition fails (2·kappa·theta − xi² = ${num(S.heston.feller, 2)}), as it usually does on equity surfaces.</p></div>
  </section>

  <section class="section" id="hedging"><h2>2 · Selling options and hedging them, 1990-${H.data.last.slice(0, 4)}</h2>
    <p class="sub">Every 21 trading days: sell a one-month at-the-money S&P 500 call at an implied vol equal to the VIX, hold Black-Scholes delta in the index (rebalanced daily), finance at the T-bill rate, earn the dividend yield. Profit is measured at expiry, in percent of spot. Nothing here was tuned.</p>
    <div class="card"><div class="row"><h3 id="hv-title"></h3>${segs('hv', [['scatter', 'Profit vs theory'], ['cum', 'Cumulative'], ['vols', 'Implied vs realised']], state.hv)}</div>
      <div id="hchart" class="chart"></div><p class="note" id="hnote"></p></div>
    <div class="card"><h3>Variants</h3><div class="scroll-x"><table class="table"><thead><tr><th class="left">Variant</th><th>Mean / month</th><th>Std</th><th>Months positive</th><th>5th pct</th><th>Worst</th><th>Mean / std × √12</th></tr></thead>
      <tbody>${Object.entries(H.variants).map(([k, v]) => `<tr><td class="left">${esc(k)}</td><td class="${v.mean > 0 ? 'pos' : 'neg'}">${num(v.mean, 2)}%</td><td>${num(v.std, 2)}%</td><td>${pct(v.win_rate, 0)}</td><td>${num(v.p5, 2)}%</td><td class="neg">${num(v.worst, 2)}%</td><td>${num(v.sharpe_ann, 2)}</td></tr>`).join('')}</tbody></table></div>
      <p class="note">95% block-bootstrap interval for the daily-hedge mean: ${num(H.ci_mean_daily_vix[0], 2)}% to ${num(H.ci_mean_daily_vix[1], 2)}%. By half: ${Object.entries(H.halves).map(([k, v]) => `${k} mean ${num(v.mean, 2)}%, worst ${num(v.worst, 2)}%`).join('; ')}.
      The last column is not a fund Sharpe ratio: it ignores option bid-ask costs and margin, and short volatility has fat left tails.</p></div>
    <div class="card"><div class="row"><div><h3>How often to hedge</h3><p class="sub" style="margin:0">Same trades, delta rebalanced every 1 to 21 trading days. The average barely moves; the noise grows like the square root of the interval, as discrete-hedging theory says.</p></div></div>
      <div id="freq" class="chart" style="height:300px"></div></div>
    <div class="card"><h3>Crises: the worst single trade started in each window (all start days)</h3><div class="scroll-x"><table class="table"><thead><tr><th class="left">Window</th><th>Worst trade</th><th>Started</th><th>Sold at vol</th><th>Realised vol</th><th>Mean of trades started in window</th></tr></thead>
      <tbody>${Object.entries(H.crises).map(([k, v]) => `<tr><td class="left">${esc(k)}</td><td class="neg">${num(v.worst_trade, 2)}%</td><td>${v.worst_date}</td><td>${pct(v.implied, 0)}</td><td>${pct(v.realized, 0)}</td><td class="${v.mean >= 0 ? 'pos' : 'neg'}">${num(v.mean, 2)}%</td></tr>`).join('')}</tbody></table></div></div>
  </section>

  <section class="section" id="timing"><h2>2b · Can you skip the bad months? A pre-registered test</h2>
    <p class="sub">Four rules, written down before the test: always sell; sell only in contango (VIX below the 3-month VIX); sell only if the VIX is above the past month's realised vol; or both. Chosen on 2006-2015 by mean/std, with no worse a worst month. Then run once on 2016 onward. <a href="https://github.com/Caydenwan/VolLab/blob/main/docs/protocol.md" target="_blank" rel="noopener">Protocol</a>.</p>
    <div class="card"><div class="scroll-x"><table class="table"><thead><tr><th class="left">Rule</th><th>Design mean</th><th>Design mean/std ×√12</th><th>Design worst</th><th>Holdout mean</th><th>Holdout mean/std ×√12</th><th>Holdout worst</th><th>Months traded (holdout)</th></tr></thead>
      <tbody>${['Always', 'Contango', 'Premium', 'Both'].map(r => { const d = TIM.design[r], h = TIM.holdout[r];
        return `<tr><td class="left">${r === TIM.chosen ? '<b>' + r + '</b> (chosen)' : r}</td><td>${num(d.mean, 2)}%</td><td>${num(d.ratio, 2)}</td><td class="neg">${num(d.worst, 2)}%</td><td>${num(h.mean, 2)}%</td><td>${num(h.ratio, 2)}</td><td class="neg">${num(h.worst, 2)}%</td><td>${pct(h.traded, 0)}</td></tr>`; }).join('')}</tbody></table></div>
      <p class="note"><b>Result: the filter did not survive.</b> In the design years contango kept the seller out of the 2008 spike and cut the worst month from ${num(TIM.design.Always.worst, 1)}% to ${num(TIM.design.Contango.worst, 1)}%.
      After 2016 it changed almost nothing (mean/std ${num(TIM.holdout.Contango.ratio, 2)} vs ${num(TIM.holdout.Always.ratio, 2)}, bootstrap p ${num(TIM.p_ratio_gain_holdout, 2)} for a gain), because the 2018 and 2020 shocks arrived while the curve was still in contango (the trades started 2018-01-19 and 2020-02-21 both lost), and the filter then sat out recovery months such as the one started 2018-02-20, which earned +1.4%. The signal turns after the damage starts.</p></div></section>

  <section class="section" id="pricer"><h2>3 · Pricer</h2><p class="sub">Black-Scholes-Merton with a dividend yield. The Python version is tested against finite differences for every Greek.</p>
    <div class="card"><div class="form">
      ${[['S', 'Spot', S.spot.toFixed(2)], ['K', 'Strike', Math.round(S.spot)], ['T', 'Years', '0.0833'], ['v', 'Vol', '0.20'], ['r', 'Rate', S.r.toFixed(4)], ['q', 'Dividend yield', '0.011']].map(([id, l, v]) =>
        `<div><label for="p-${id}">${l}</label><input id="p-${id}" type="number" step="any" value="${v}"></div>`).join('')}
      <div><label for="p-kind">Type</label><select id="p-kind"><option value="1">Call</option><option value="-1">Put</option></select></div></div>
      <div class="kpis" id="p-out"></div></div></section>

  <section class="section" id="mc"><h2>4 · Monte Carlo, checked</h2><p class="sub">Arithmetic-average Asian call (12 monthly fixings, S = K = 100, vol 20%): standard error of the price by method and number of paths.</p>
    <div class="grid2"><div class="card"><h3>Error vs number of paths</h3><div id="mcchart" class="chart" style="height:340px"></div></div>
      <div class="card"><h3>What the checks show</h3><ul class="tight">
        <li>Plain Monte Carlo error falls like 1/√paths, as it should.</li>
        <li>The geometric-Asian control variate (closed form ${num(MC.geometric_closed, 4)}) cuts the standard error by about ${Math.round(MC.plain.at(-1).se / MC.control.at(-1).se)}× at the same number of paths, which is the same as running ${Math.round((MC.plain.at(-1).se / MC.control.at(-1).se) ** 2).toLocaleString()}× more plain paths.</li>
        <li>Up-and-out call, barrier ${MC.barrier.H}, monitored ${MC.barrier.steps} times: Monte Carlo ${num(MC.barrier.mc, 3)} ± ${num(MC.barrier.mc_se, 3)}. The continuous-barrier formula gives ${num(MC.barrier.continuous_formula, 3)}, too low; with the Broadie-Glasserman-Kou barrier shift it gives ${num(MC.barrier.bgk_formula, 3)}.</li>
        <li>Heston pricing by the Lewis integral matches a 400,000-path Monte Carlo and collapses to Black-Scholes when vol of variance goes to zero (unit tests).</li></ul></div></div></section>

  <section class="section" id="method"><h2>Method and limits</h2><div class="grid2">
    <div class="card"><h3>How it is built</h3><ul class="tight">
      <li><b>Surface.</b> Discount factor from the 13-week T-bill; forward per expiry as the median of K + (C − P)/D over the 8 strikes nearest the money. Out-of-the-money mids only; quotes with spreads above 25% of mid, |log(K/F)| above 0.35 or under 7 days dropped. Black implied vol on the forward, solved with Brent's method.</li>
      <li><b>SVI.</b> Raw SVI (Gatheral 2004) per expiry, weighted by 1/(bid-ask in vol)², several starts. The arbitrage-free version adds a penalty on negative g(k).</li>
      <li><b>Heston.</b> Characteristic function in the "little trap" form (Albrecher et al. 2007), prices by the Lewis (2001) integral with 256-point Gauss-Legendre, calibrated on vega-scaled price errors.</li>
      <li><b>Hedging.</b> Self-financing replication with daily cash interest and dividends; the theory column is ½ Σ Γ S² (σ_I² Δt − r²) along the same path.</li></ul></div>
    <div class="card"><h3>Limits</h3><ul class="tight">
      <li>One surface snapshot, not a history: the surface results describe one day.</li>
      <li>The VIX is a 30-day variance-swap rate, usually above at-the-money implied vol. Pricing 2 vol points below the VIX halves the mean profit (${num(H.variants['Daily hedge, priced 2 vol points below VIX'].mean, 2)}% a month).</li>
      <li>No option bid-ask, no margin, no early-exercise (SPY options are American; the surface uses out-of-the-money quotes, where this matters least).</li>
      <li>Yahoo quotes are not exchange-synchronised; a few long-dated forwards differ by a few dollars across strikes.</li></ul></div></div></section>`;
  $('#foot').innerHTML = `Yunhao (Cayden) Wan · Independent research · Option quotes: Yahoo Finance snapshot ${esc(S.asof.slice(0, 16))} ET; S&P 500, VIX and T-bill: Yahoo Finance to ${H.data.last}. Not investment advice.`;
  $('#exp').addEventListener('change', e => { state.exp = e.target.value; drawSmile(); });
  bindSegs('hv', v => { state.hv = v; drawHedge(); });
  document.querySelectorAll('.form input, .form select').forEach(el => el.addEventListener('input', price));
  drawSmile(); drawTerm(hKeys, hRmse, sRmse); drawOOS(); drawHedge(); drawFreq(); drawMC(); price();
}
const median = a => { const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; };
const sviVol = (p, k, T) => { const [a, b, rho, m, s] = p; const w = a + b * (rho * (k - m) + Math.sqrt((k - m) ** 2 + s * s)); return Math.sqrt(Math.max(w, 0) / T); };

function drawSmile() {
  const e = SURF.expiries.find(x => x.expiration === state.exp), P = e.points;
  const ks = P.k, lo = Math.min(...ks), hi = Math.max(...ks), grid = Array.from({length: 121}, (_, i) => lo + (hi - lo) * i / 120);
  const hc = SURF.heston.curves[e.expiration];
  const series = [
    {name: 'Bid to ask', type: 'custom', renderItem: (p, api) => { const a = api.coord([api.value(0), api.value(1)]), b = api.coord([api.value(0), api.value(2)]);
      return {type: 'line', shape: {x1: a[0], y1: a[1], x2: b[0], y2: b[1]}, style: {stroke: '#c7c7cc', lineWidth: 2}}; },
      data: ks.map((k, i) => [k, P.iv_bid[i] * 100, P.iv_ask[i] * 100]), z: 1},
    {name: 'Market mid', type: 'scatter', symbolSize: 4, itemStyle: {color: C.mkt}, data: ks.map((k, i) => [k, P.iv[i] * 100]), z: 3},
    {name: 'SVI, arbitrage-free', type: 'line', symbol: 'none', itemStyle: {color: C.svi}, lineStyle: {color: C.svi, width: 2.5}, data: grid.map(k => [k, sviVol(e.svi, k, e.T) * 100]), z: 4},
    {name: 'SVI, unconstrained', type: 'line', symbol: 'none', itemStyle: {color: C.raw}, lineStyle: {color: C.raw, width: 1.5, type: 'dashed'}, data: grid.map(k => [k, sviVol(e.unconstrained.svi, k, e.T) * 100]), z: 2},
  ];
  if (hc) series.push({name: 'Heston', type: 'line', symbol: 'none', itemStyle: {color: C.heston}, lineStyle: {color: C.heston, width: 2}, data: hc.k.map((k, i) => [k, hc.iv[i] == null ? null : hc.iv[i] * 100]).filter(d => d[0] >= lo - .02 && d[0] <= hi + .02), z: 4});
  draw('smile', {legend: {top: 0, left: 0, textStyle: {color: '#6e6e73'}, data: series.filter(s => s.name !== 'Bid to ask').map(s => s.name)},
    tooltip: {...TIP, trigger: 'axis', axisPointer: {type: 'line'}, valueFormatter: v => v == null ? '' : Number(v).toFixed(2) + '%'},
    grid: {left: 14, right: 16, top: narrow() ? 64 : 40, bottom: 34, containLabel: true},
    xAxis: {type: 'value', name: 'log(K / F)', nameLocation: 'middle', nameGap: 24, min: v => Math.floor(v.min * 50) / 50, max: v => Math.ceil(v.max * 50) / 50, ...AX, axisLine: {onZero: false, lineStyle: {color: '#c7c7cc'}}},
    yAxis: {type: 'value', name: 'Implied vol %', nameLocation: 'middle', nameGap: 36, scale: true, ...AX, axisLine: {onZero: false, lineStyle: {color: '#c7c7cc'}}}, series});
  const hb = SURF.heston.by_expiry[e.expiration];
  $('#smile-note').innerHTML = `${e.n} quotes · forward ${num(e.F, 2)} · ATM vol ${pct(e.atm_vol)} · SVI error ${num(e.rmse_vol * 100, 2)} vol pts (${pct(e.inside_spread, 0)} of fitted points inside bid-ask)` +
    (e.unconstrained.butterfly_free ? ' · raw SVI already arbitrage-free' : ` · raw SVI had butterfly arbitrage (min g ${num(e.unconstrained.min_g, 3)}); the penalty raises the error from ${num(e.unconstrained.rmse_vol * 100, 2)} to ${num(e.rmse_vol * 100, 2)} vol pts`) +
    (hb ? ` · Heston error ${num(hb.heston_rmse * 100, 2)} vol pts` : '');
}
function drawTerm(hKeys, hRmse, sRmse) {
  const E = SURF.expiries;
  draw('term', {legend: {top: 0, left: 0, textStyle: {color: '#6e6e73'}}, tooltip: {...TIP, trigger: 'axis', valueFormatter: v => Number(v).toFixed(2)},
    grid: {left: 8, right: 8, top: 64, bottom: 30, containLabel: true},
    xAxis: {type: 'log', name: 'Days', nameLocation: 'middle', nameGap: 24, min: 5, ...AX},
    yAxis: [{type: 'value', name: 'ATM vol %', scale: true, ...AX}, {type: 'value', name: 'Skew, vol pts', scale: true, ...AX, splitLine: {show: false}}],
    series: [{name: 'ATM vol', type: 'line', data: E.map(e => [e.days, e.atm_vol * 100]), itemStyle: {color: C.svi}, symbolSize: 5},
      {name: 'Skew 95-105', type: 'line', yAxisIndex: 1, data: E.map(e => [e.days, e.skew_95_105 * 100]), itemStyle: {color: C.heston}, symbolSize: 5}]});
  draw('hvs', {legend: {top: 0, left: 0, textStyle: {color: '#6e6e73'}}, tooltip: {...TIP, trigger: 'axis', valueFormatter: v => Number(v).toFixed(2) + ' vol pts'},
    grid: {left: 8, right: 8, top: 64, bottom: 30, containLabel: true},
    xAxis: {type: 'category', data: hKeys.map(k => Math.round(SURF.expiries.find(e => e.expiration === k).days) + 'd'), ...AX},
    yAxis: {type: 'value', name: 'RMSE, vol pts', ...AX},
    series: [{name: 'SVI (per expiry)', type: 'bar', data: sRmse.map(v => v * 100), itemStyle: {color: C.svi, borderRadius: [4, 4, 0, 0]}},
      {name: 'Heston (one set)', type: 'bar', data: hRmse.map(v => v * 100), itemStyle: {color: C.heston, borderRadius: [4, 4, 0, 0]}}]});
}
function drawHedge() {
  const s = HEDGE.series, f = HEDGE.theory_fit;
  if (state.hv === 'scatter') {
    $('#hv-title').textContent = 'Actual profit vs the gamma-weighted variance gap';
    const xs = s.theory, lim = [Math.min(...xs, ...s.pnl), Math.max(...xs, ...s.pnl)];
    draw('hchart', {tooltip: {...TIP, trigger: 'item', formatter: p => p.seriesIndex === 0 ? `${s.date[p.dataIndex]}<br>Theory ${num(p.value[0])}%<br>Actual ${num(p.value[1])}%<br>Sold at ${pct(s.implied[p.dataIndex], 0)}, realised ${pct(s.realized[p.dataIndex], 0)}` : ''},
      grid: {left: 8, right: 16, top: 16, bottom: 34, containLabel: true},
      xAxis: {type: 'value', name: '½ Σ Γ S² (σ_I² Δt − r²), % of spot', nameLocation: 'middle', nameGap: 24, min: Math.floor(lim[0]), max: Math.ceil(lim[1]), ...AX},
      yAxis: {type: 'value', name: 'Actual profit, % of spot', min: Math.floor(lim[0]), max: Math.ceil(lim[1]), ...AX},
      series: [{type: 'scatter', symbolSize: 5, data: xs.map((x, i) => [x, s.pnl[i]]), itemStyle: {color: p => s.pnl[p.dataIndex] >= 0 ? C.pos : C.neg, opacity: .7}},
        {type: 'line', symbol: 'none', data: [[lim[0], lim[0]], [lim[1], lim[1]]], lineStyle: {color: C.gray, type: 'dashed', width: 1}, tooltip: {show: false}}]});
    $('#hnote').textContent = `Each dot is one month. Regression: actual = ${num(f.intercept, 3)} + ${num(f.slope, 2)} × theory, R² ${num(f.r2, 2)}. The profit is the gap between the variance the option was sold at and the variance that happened, weighted by gamma. The few big losses are months when realised vol jumped far above what was sold.`;
  } else if (state.hv === 'cum') {
    $('#hv-title').textContent = 'Cumulative profit, % of spot summed over months';
    const cum = a => { let c = 0; return a.map(x => (c += x)); };
    draw('hchart', {legend: {top: 0, left: 0, textStyle: {color: '#6e6e73'}}, tooltip: {...TIP, trigger: 'axis', valueFormatter: v => num(v, 1) + '%'},
      grid: {left: 8, right: 16, top: 36, bottom: 30, containLabel: true},
      xAxis: {type: 'category', data: s.date, ...AX}, yAxis: {type: 'value', ...AX},
      series: [['Daily hedge, at VIX', s.pnl, C.svi], ['Daily hedge, 2 pts below VIX', s.below, C.raw], ['Weekly hedge, at VIX', s.weekly, C.heston], ['No hedge', s.unhedged, C.gray]]
        .map(([n, d, c]) => ({name: n, type: 'line', symbol: 'none', data: cum(d), lineStyle: {color: c, width: 2}, itemStyle: {color: c}}))});
    $('#hnote').textContent = 'Hedging removes the bet on market direction. Unhedged, the short call swings about four times as much and earns less, because the S&P 500 rose more often than not and a short call loses in rallies. Weekly hedging keeps the drift with more noise.';
  } else {
    $('#hv-title').textContent = 'Vol sold (VIX) vs vol that followed (next 21 trading days)';
    draw('hchart', {legend: {top: 0, left: 0, textStyle: {color: '#6e6e73'}}, tooltip: {...TIP, trigger: 'axis', valueFormatter: v => num(v, 1) + '%'},
      grid: {left: 8, right: 16, top: 36, bottom: 30, containLabel: true},
      xAxis: {type: 'category', data: s.date, ...AX}, yAxis: {type: 'value', name: 'Vol %', ...AX},
      series: [['Implied (VIX)', s.implied, C.svi], ['Realised next month', s.realized, C.neg]].map(([n, d, c]) => ({name: n, type: 'line', symbol: 'none', data: d.map(x => x * 100), lineStyle: {color: c, width: 1.5}, itemStyle: {color: c}}))});
    $('#hnote').textContent = `Implied was above the volatility that followed in ${pct(HEDGE.vrp.share_positive, 0)} of months, by ${num(HEDGE.vrp.mean_vol_points, 1)} vol points on average: the volatility risk premium the hedged seller collects, and pays back in the spikes.`;
  }
}
function drawOOS() {
  const X = OOS.expiries;
  draw('oos', {legend: {top: 0, left: 0, textStyle: {color: '#6e6e73'}}, tooltip: {...TIP, trigger: 'axis', valueFormatter: v => Number(v).toFixed(2) + ' vol pts'},
    grid: {left: 8, right: 8, top: 56, bottom: 30, containLabel: true},
    xAxis: {type: 'category', data: X.map(x => Math.round(x.days) + 'd'), ...AX}, yAxis: {type: 'value', name: 'RMSE, vol pts', ...AX},
    series: [['Heston, out of sample', 'heston_oos', C.heston], ['SVI interpolated, out of sample', 'svi_interp_oos', C.svi], ['Own SVI fit (in sample)', 'svi_own_fit', C.raw]]
      .map(([n, k, c]) => ({name: n, type: 'bar', data: X.map(x => x[k] * 100), itemStyle: {color: c, borderRadius: [3, 3, 0, 0]}}))});
}
function drawFreq() {
  const F = HEDGE.frequency, k = F.filter(x => x.step > 1).reduce((s, x) => s + x.err_std / Math.sqrt(x.step), 0) / F.filter(x => x.step > 1).length;
  draw('freq', {legend: {top: 0, left: 0, textStyle: {color: '#6e6e73'}}, tooltip: {...TIP, trigger: 'axis', valueFormatter: v => Number(v).toFixed(2) + '%'},
    grid: {left: 8, right: 16, top: 58, bottom: 30, containLabel: true},
    xAxis: {type: 'value', name: 'Trading days between rebalances', nameLocation: 'middle', nameGap: 24, min: 0, max: 22, ...AX}, yAxis: {type: 'value', name: '% of spot', ...AX},
    series: [{name: 'Mean profit', type: 'line', data: F.map(x => [x.step, x.mean]), itemStyle: {color: C.pos}},
      {name: 'Std of hedging error', type: 'line', data: F.map(x => [x.step, x.err_std]), itemStyle: {color: C.neg}},
      {name: `${k.toFixed(2)} × √days`, type: 'line', symbol: 'none', lineStyle: {type: 'dashed', color: C.gray}, itemStyle: {color: C.gray},
        data: Array.from({length: 22}, (_, i) => [i + 1, k * Math.sqrt(i + 1)])}]});
}
function drawMC() {
  const ref = MC.reference, n = MC.paths;
  const err = m => MC[m].map(x => Math.abs(x.price - ref));
  const se = m => MC[m].map(x => x.se);
  draw('mcchart', {legend: {top: 0, left: 0, textStyle: {color: '#6e6e73'}}, tooltip: {...TIP, trigger: 'axis', valueFormatter: v => Number(v).toExponential(1)},
    grid: {left: 8, right: 16, top: 64, bottom: 30, containLabel: true},
    xAxis: {type: 'log', name: 'Paths', nameLocation: 'middle', nameGap: 24, ...AX}, yAxis: {type: 'log', name: 'Standard error', ...AX},
    series: [['Plain', 'plain', C.gray], ['Antithetic', 'antithetic', C.raw], ['Control variate', 'control', C.svi]]
      .map(([name, m, c]) => ({name, type: 'line', data: n.map((p, i) => [p, se(m)[i]]), itemStyle: {color: c}, lineStyle: {color: c, width: 2}}))});
}
function price() {
  const g = id => parseFloat($('#p-' + id).value);
  const o = bsAll(g('S'), g('K'), g('T'), g('r'), g('q'), g('v'), parseInt($('#p-kind').value, 10));
  $('#p-out').innerHTML = [['Price', num(o.price, 4)], ['Delta', num(o.delta, 4)], ['Gamma', num(o.gamma, 5)], ['Vega (per vol pt)', num(o.vega, 4)], ['Theta (per day)', num(o.theta, 4)], ['Rho (per 1%)', num(o.rho, 4)]]
    .map(([k, v]) => `<div class="kpi"><span>${k}</span><strong>${isFinite(+v) ? v : '–'}</strong></div>`).join('');
}
