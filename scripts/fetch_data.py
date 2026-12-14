"""Download the public inputs into private_data/ (git-ignored; raw prices are not redistributed).

S&P 500, VIX, VIX3M, VIX9D, 13-week T-bill and SPY daily from Yahoo Finance; the current SPY option chain
(bid/ask for every listed expiry). Runs in GitHub Actions; needs internet.

    python scripts/fetch_data.py
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

OUT = Path(__file__).resolve().parents[1] / 'private_data'


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for t in ['^GSPC', '^VIX', '^IRX', '^VIX9D', '^VIX3M', 'SPY']:
        df = yf.download(t, start='1989-12-01', auto_adjust=False, progress=False)
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
        df.to_csv(OUT / f"{t.strip('^')}.csv")
        print(t, df.index[0].date(), df.index[-1].date(), len(df))
    tk = yf.Ticker('SPY')
    rows = []
    for exp in tk.options:
        ch = tk.option_chain(exp)
        rows += [ch.calls.assign(expiration=exp, kind='C'), ch.puts.assign(expiration=exp, kind='P')]
    chain = pd.concat(rows)
    stamp = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')
    chain.to_csv(OUT / 'yahoo_spy_chain.csv', index=False)
    (OUT / 'chain_asof_utc.txt').write_text(stamp)
    print('chain', len(chain), 'quotes at', stamp, 'UTC')


if __name__ == '__main__':
    main()
