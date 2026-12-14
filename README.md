# VolLab

**Option prices, implied-volatility surfaces and what delta hedging actually earned, on real S&P 500 data.** An arbitrage-free SVI and a Heston fit on a live SPY surface; 36 years of selling one-month S&P 500 options and delta-hedging them, checked against the formula that says where the profit comes from; and a pre-registered test of whether you can skip the bad months. Every pricing formula is checked against a closed form, finite differences or Monte Carlo.

Yunhao (Cayden) Wan · Independent research · **[Live site](https://vollab-workbench.vercel.app)** · **[Research note (PDF, 3 pages)](reports/VolLab_Research_Note.pdf)**

## Results at a glance

| Question | Answer |
|---|---|
| How well does SVI fit a real SPY surface? | 2,902 out-of-the-money quotes, 26 expiries (2026-12-14 11:55 ET). Median error 0.26 vol points per expiry. Fitted freely, **13 of 26 slices had butterfly arbitrage** (negative implied density); a penalty on g(k) removes it in all 26; the median error moves from 0.20 to 0.26 vol points (at most +0.13 on one slice). |
| Can one Heston parameter set fit the whole surface? | Not well at the short end: 1.49 vol points at 17 days vs 0.34 for SVI; 0.93 overall. Calibrated vol of variance 1.94 breaks the Feller condition, a common outcome when Heston is pushed to produce steep short-dated equity skew. |
| Which fills the surface better between fitted expiries? | Fitted on 6 expiries and judged on the 15 in between, simple SVI interpolation in maturity beats Heston: 0.47 vs 0.67 vol points pooled; Heston wins on 2 of 15 expiries. |
| What did a delta-hedged short one-month call earn, 1990-2026? | +0.46% of spot a month on average (95% block-bootstrap interval 0.40% to 0.52%), positive in 83% of 443 months, worst -3.43%. Priced 2 vol points below the VIX, the mean halves to 0.23%. |
| Where does that profit come from? | The gamma-weighted gap between implied and realised variance: actual = 0.037 + 0.93 × theory, **R² 0.96**. |
| What does the hedge do? | It removes the bet on the market's direction: monthly std 0.57% hedged daily, 0.86% weekly, 2.49% unhedged. Unhedged, the short call also earns less (0.16% a month), because the S&P 500 rose more often than not and a short call loses in rallies. |
| How often should you hedge? | The mean barely depends on it (0.46% daily, 0.52% every 21 days); the hedging error's std grows like √(interval): divided by √days it stays between 0.24 and 0.27 for every interval from 2 to 21 days. |
| Can a term-structure rule skip the bad months? | Chosen on 2006-2015 (contango filter cut the worst month from -3.7% to -0.9%), it **did not help on 2016 onward**: mean/std 2.45 vs 2.50, p 0.79. The 2018 and 2020 shocks started in contango. |

## 1. Pricing library ([vollab/](vollab/))

| Module | What it does | Checked against |
|---|---|---|
| [bs.py](vollab/bs.py) | Black-Scholes-Merton price and Greeks with dividend yield; implied vol by Brent's method | Put-call parity; every Greek vs central finite differences; IV round trip from 5% to 200% vol |
| [svi.py](vollab/svi.py) | Raw SVI (Gatheral 2004); butterfly density factor g(k) and calendar checks (Gatheral and Jacquier 2014); fit with an optional no-arbitrage penalty | Recovers its own parameters; flags a known arbitrageable slice |
| [heston.py](vollab/heston.py) | Characteristic function ("little trap", Albrecher et al. 2007), Lewis (2001) pricing integral, calibration, full-truncation Euler MC | Collapses to Black-Scholes as vol of variance goes to 0; matches 400,000-path MC; parity; recovers known parameters from its own prices |
| [mc.py](vollab/mc.py) | GBM paths; arithmetic Asian with antithetic and geometric control variate (Kemna and Vorst 1990); discretely monitored up-and-out call | Geometric Asian closed form; European BS; barrier MC vs Reiner-Rubinstein with the Broadie-Glasserman-Kou shift |
| [surface.py](vollab/surface.py) | Chain to surface: forward by put-call parity, OTM mids, Black IV on the forward, filters | Synthetic chain with a known smile and forward |
| [hedging.py](vollab/hedging.py) | Self-financing delta hedge with cash interest and dividends; gamma-weighted variance decomposition | Zero-P&L on a path that realises exactly the implied vol; full premium kept on a flat path |

Monte Carlo, arithmetic Asian call (12 fixings, 256,000 paths): standard error 0.0160 plain, 0.0118 antithetic, 0.00043 with the control variate (1,368× fewer paths for the same accuracy). Up-and-out call, barrier 125, 250 fixings: MC 2.249 ± 0.020; continuous formula 2.053 (too low); BGK-shifted 2.243.

## 2. The SPY surface ([scripts/build_surface.py](scripts/build_surface.py))

Discount factor from the 13-week T-bill. Forward per expiry: median of K + (C − P)/D over the 8 strikes nearest the money (estimating D from parity as well is ill-conditioned on these quotes). Out-of-the-money mids; quotes dropped if the spread is over 25% of mid, |log(K/F)| > 0.35 or under 7 days. SVI weighted by 1/(bid-ask in vol)².

SVI vs Heston (one parameter set for all six expiries), RMSE in vol points:

| Expiry | SVI | Heston |
|---|---:|---:|
| 2026-12-31 | 0.34 | 1.49 |
| 2027-01-29 | 0.47 | 0.65 |
| 2027-03-31 | 0.26 | 0.29 |
| 2027-06-30 | 0.80 | 0.88 |
| 2027-12-17 | 0.14 | 0.46 |
| 2028-12-15 | 0.16 | 0.85 |

Heston: v0 0.055, kappa 8.86, theta 0.052, xi 1.94, rho -0.76.

## 3. Delta-hedged option selling, 1990-2026 ([scripts/build_hedging.py](scripts/build_hedging.py))

Every 21 trading days: sell a 21-day at-the-money S&P 500 call at an implied vol equal to the VIX, hold Black-Scholes delta (at that vol) in the index, rebalanced daily; cash earns the T-bill rate and the index pays its dividend yield (from SPY total vs price return). Profit at expiry in percent of spot. 443 non-overlapping trades. Nothing was tuned.

| Variant | Mean / month | Std | Months positive | 5th pct | Worst |
|---|---:|---:|---:|---:|---:|
| Daily hedge, priced at VIX | 0.46% | 0.57% | 83% | -0.42% | -3.43% |
| Daily hedge, priced 2 vol points below VIX | 0.23% | 0.54% | 73% | -0.61% | -3.40% |
| Weekly hedge, priced at VIX | 0.48% | 0.86% | 79% | -0.90% | -4.87% |
| No hedge, priced at VIX | 0.16% | 2.49% | 59% | -4.72% | -9.96% |

Worst single trade started in each crisis window (all start days):

| Window | Worst trade | Started | Sold at | Realised |
|---|---:|---|---:|---:|
| 1997 Asia / 1998 LTCM | -1.67% | 1997-10-16 | 21% | 36% |
| 2008 GFC | -4.74% | 2008-09-09 | 25% | 59% |
| 2011 US downgrade | -1.97% | 2011-08-02 | 25% | 48% |
| 2018 Volmageddon | -1.34% | 2018-01-16 | 12% | 25% |
| 2020 COVID | -4.75% | 2020-02-28 | 40% | 95% |
| 2022 inflation | -1.28% | 2022-04-18 | 22% | 32% |

## 4. Can you skip the bad months? ([docs/protocol.md](docs/protocol.md), [scripts/build_timing.py](scripts/build_timing.py))

Protocol committed before the test ran. Four rules, design 2006-08 to 2015-12, choice frozen in code, holdout 2016 onward run once (skipped months earn 0):

| Rule | Design mean | Design mean/std ×√12 | Design worst | Holdout mean | Holdout mean/std ×√12 | Holdout worst |
|---|---:|---:|---:|---:|---:|---:|
| Always | 0.43% | 2.15 | -3.69% | 0.40% | 2.50 | -1.91% |
| Contango (chosen) | 0.34% | 2.51 | -0.87% | 0.37% | 2.45 | -1.91% |
| Premium | 0.32% | 1.83 | -3.69% | 0.34% | 2.50 | -1.22% |
| Both | 0.28% | 2.20 | -0.87% | 0.34% | 2.48 | -1.22% |

The contango filter looked useful in the design years because it sat out the 2008 spike. Out of sample it changed almost nothing (bootstrap p 0.79 for a gain): the 2018 and 2020 shocks started while the curve was still in contango, and the filter then missed recovery months.

## Limitations

* One surface snapshot, not a surface history. The weekly workflow appends each new snapshot's fits to [reports/surface_history.csv](reports/surface_history.csv), so the surface models can be tested out of sample as the history grows; today there is one snapshot.
* The VIX is a 30-day variance-swap rate, usually above at-the-money implied vol, so pricing at the VIX flatters the seller; the 2-point haircut shows how much.
* No option bid-ask costs, no margin. The ratio of mean to std is not a fund Sharpe ratio; short volatility has fat left tails that a monthly std understates.
* SPY options are American; the surface uses out-of-the-money quotes, where early exercise matters least. Yahoo quotes are not exchange-synchronised.

## Reproduce

```bash
pip install -r requirements.txt yfinance
python -m pytest -q                       # 21 tests
python scripts/fetch_data.py              # public data into private_data/ (git-ignored)
python scripts/build_surface.py private_data/yahoo_spy_chain.csv "YYYY-MM-DD HH:MM"
python scripts/build_oos.py               # same-day out-of-sample test on the surface
python scripts/build_hedging.py
python scripts/build_timing.py holdout    # the design stage is: build_timing.py design
python reports/build_note.py              # the research note (needs matplotlib and playwright)
```

The website is static ([web/](web/)): open `web/index.html` through any local server. GitHub Actions runs the tests on every push and refreshes the data and studies weekly.

Nothing here is investment advice.
