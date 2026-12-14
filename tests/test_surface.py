import numpy as np
import pandas as pd
import pytest

from vollab import bs, surface, svi


def synthetic_chain(F=500.0, r=0.04, days=(30, 90), vol=lambda k: 0.2 - 0.3 * k):
    asof = pd.Timestamp('2026-01-05 12:00')
    rows = []
    for d in days:
        exp = (asof + pd.Timedelta(days=d)).normalize()
        T = (exp + pd.Timedelta(hours=16) - asof).total_seconds() / (365.25 * 86400)
        D = np.exp(-r * T)
        for K in np.arange(F * 0.75, F * 1.25, 5.0):
            k = np.log(K / F)
            for kind, tag in ((1, 'C'), (-1, 'P')):
                p = D * float(bs.price(F, K, T, 0, 0, vol(k), kind))
                rows.append({'strike': K, 'bid': p * 0.99, 'ask': p * 1.01 + 0.01, 'kind': tag, 'expiration': str(exp.date()),
                             'impliedVolatility': vol(k)})
    return pd.DataFrame(rows), asof, r


def test_forward_and_vols_recovered_from_a_clean_chain():
    chain, asof, r = synthetic_chain()
    P, E = surface.build(chain, asof, r)
    assert len(E) == 2
    assert E.F.to_numpy() == pytest.approx([500.0, 500.0], abs=0.02)
    true = 0.2 - 0.3 * P.k
    assert np.abs(P.iv - true).max() < 0.004        # mid is inside a 1% bid/ask band
    assert (P.iv_bid <= P.iv + 1e-12).all() and (P.iv_ask >= P.iv - 1e-12).all()


def test_only_out_of_the_money_quotes_are_used():
    chain, asof, r = synthetic_chain()
    P, E = surface.build(chain, asof, r)
    F = dict(zip(E.expiration, E.F))
    assert all((row.kind == 1) == (row.K >= F[row.expiration]) for row in P.itertuples())


def test_no_arbitrage_penalty_removes_negative_density():
    k = np.linspace(-0.3, 0.1, 30)
    # a steep, noisy smile that a free SVI fit tends to over-bend in the wings
    w = 0.04 * 0.25 + 0.01 * np.maximum(-k, 0) ** 1.2 * 3 + np.random.default_rng(0).normal(0, 2e-4, k.size)
    _, raw = svi.fit_svi(k, w, T=0.25)
    s, fixed = svi.fit_svi(k, w, T=0.25, no_arb=True)
    assert fixed['butterfly_free']
    assert fixed['rmse_vol'] < raw['rmse_vol'] + 0.01
