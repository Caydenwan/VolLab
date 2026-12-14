import numpy as np
import pytest

from vollab import bs, heston, mc, svi

S, K, T, r, q, sig = 100.0, 105.0, 0.75, 0.04, 0.015, 0.22


def test_put_call_parity():
    c, p = bs.price(S, K, T, r, q, sig, 1), bs.price(S, K, T, r, q, sig, -1)
    assert c - p == pytest.approx(S * np.exp(-q * T) - K * np.exp(-r * T), abs=1e-12)


@pytest.mark.parametrize('kind', [1, -1])
def test_greeks_match_finite_differences(kind):
    g = bs.greeks(S, K, T, r, q, sig, kind)
    h = 1e-4
    f = lambda **kw: float(bs.price(kw.get('S', S), K, kw.get('T', T), kw.get('r', r), q, kw.get('sig', sig), kind))
    assert g['delta'] == pytest.approx((f(S=S + h) - f(S=S - h)) / (2 * h), rel=1e-6)
    assert g['gamma'] == pytest.approx((f(S=S + 1e-2) - 2 * f() + f(S=S - 1e-2)) / 1e-4, rel=1e-4)
    assert g['vega'] == pytest.approx((f(sig=sig + h) - f(sig=sig - h)) / (2 * h), rel=1e-6)
    assert g['rho'] == pytest.approx((f(r=r + h) - f(r=r - h)) / (2 * h), rel=1e-6)
    assert g['theta'] == pytest.approx(-(f(T=T + h) - f(T=T - h)) / (2 * h), rel=1e-5)


@pytest.mark.parametrize('vol', [0.05, 0.2, 0.8, 2.0])
@pytest.mark.parametrize('kind', [1, -1])
def test_implied_vol_round_trip(vol, kind):
    for k in (60.0, 100.0, 150.0):
        p = float(bs.price(S, k, T, r, q, vol, kind))
        intrinsic = max(kind * (S * np.exp(-q * T) - k * np.exp(-r * T)), 0)
        if p - intrinsic < 1e-6:      # no time value left: vol is not identifiable from the price
            continue
        assert bs.implied_vol(p, S, k, T, r, q, kind) == pytest.approx(vol, abs=1e-8)


def test_implied_vol_rejects_arbitrage_prices():
    assert np.isnan(bs.implied_vol(0.0, S, K, T, r, q, 1))
    assert np.isnan(bs.implied_vol(S * 2, S, K, T, r, q, 1))


def test_svi_recovers_its_own_parameters_and_is_arbitrage_free():
    true = svi.SVI(0.01, 0.1, -0.6, 0.02, 0.15)
    k = np.linspace(-0.4, 0.3, 41)
    fit, info = svi.fit_svi(k, true.w(k), T=0.5)
    assert info['rmse_w'] < 1e-8
    assert info['butterfly_free']


def test_svi_flags_butterfly_arbitrage():
    bad = svi.SVI(-0.05, 0.8, -0.95, 0.0, 0.02)   # far too steep wing for this level
    assert bad.g(np.linspace(-1, 1, 401)).min() < 0


def test_calendar_check():
    a, b = svi.SVI(0.02, 0.1, -0.5, 0, 0.1), svi.SVI(0.01, 0.1, -0.5, 0, 0.1)
    assert svi.calendar_violations([(0.25, a), (0.5, b)])
    assert not svi.calendar_violations([(0.25, b), (0.5, a)])


def test_heston_reduces_to_black_scholes():
    h = heston.Heston(v0=sig ** 2, kappa=1.0, theta=sig ** 2, xi=1e-4, rho=0.0)
    ks = np.array([70.0, 100.0, 130.0])
    assert h.call(S, ks, T, r, q) == pytest.approx(bs.price(S, ks, T, r, q, sig, 1), abs=1e-6)


def test_heston_matches_monte_carlo():
    h = heston.Heston(v0=0.04, kappa=1.5, theta=0.05, xi=0.6, rho=-0.7)
    ST = heston.simulate(h, S, 1.0, r, q, 400_000, 200, seed=3)
    for k in (80.0, 100.0, 120.0):
        mcp = np.exp(-r) * np.maximum(ST - k, 0)
        assert h.call(S, k, 1.0, r, q)[0] == pytest.approx(mcp.mean(), abs=4 * mcp.std() / np.sqrt(len(mcp)) + 0.02)


def test_heston_put_call_parity():
    h = heston.Heston(0.04, 2.0, 0.04, 0.5, -0.6)
    c = h.price(S, 95.0, T, r, q, 1)
    p = h.price(S, 95.0, T, r, q, -1)
    assert c - p == pytest.approx(S * np.exp(-q * T) - 95 * np.exp(-r * T), abs=1e-10)


def test_heston_calibration_recovers_parameters():
    true = heston.Heston(0.03, 2.5, 0.045, 0.7, -0.75)
    rows = []
    for t in (0.1, 0.25, 0.5, 1.0):
        for k in np.linspace(80, 115, 8):
            kind = 1 if k >= S else -1
            p = true.price(S, k, t, r, q, kind)[0]
            rows.append((k, t, bs.implied_vol(p, S, k, t, r, q, kind), kind))
    rows = np.array(rows)
    quotes = {'K': rows[:, 0], 'T': rows[:, 1], 'iv': rows[:, 2], 'kind': rows[:, 3]}
    h, info = heston.calibrate(quotes, S, r, q)
    assert info['rmse_vol'] < 1e-4
    assert h.rho == pytest.approx(true.rho, abs=0.05)
    assert h.v0 == pytest.approx(true.v0, rel=0.05)


def test_mc_european_matches_black_scholes():
    m, se, exact = mc.european_check(S, K, T, r, q, sig, 400_000, seed=1)
    assert abs(m - exact) < 4 * se


def test_control_variate_cuts_error_and_stays_unbiased():
    plain = mc.asian_call(S, 100, 1.0, r, q, sig, 12, 100_000, 'plain', seed=2)
    cv = mc.asian_call(S, 100, 1.0, r, q, sig, 12, 100_000, 'control', seed=2)
    assert cv[1] < plain[1] / 10
    assert abs(cv[0] - plain[0]) < 4 * plain[1]


def test_geometric_asian_closed_form_matches_mc():
    rng = np.random.default_rng(5)
    P = mc.gbm_paths(S, 1.0, r, q, sig, 400_000, 12, rng)
    pay = np.exp(-r) * np.maximum(np.exp(np.log(P).mean(axis=1)) - 100, 0)
    assert mc.geometric_asian_call(S, 100, 1.0, r, q, sig, 12) == pytest.approx(pay.mean(), abs=4 * pay.std() / np.sqrt(len(pay)))


def test_barrier_closed_form_limits():
    v = mc.up_and_out_call_closed(S, 100, 1e6, 1.0, r, q, sig)   # barrier never hit -> vanilla
    assert v == pytest.approx(float(bs.price(S, 100, 1.0, r, q, sig, 1)), rel=1e-9)
    assert mc.up_and_out_call_closed(130, 100, 120, 1.0, r, q, sig) == 0.0


def test_bgk_shift_makes_discrete_mc_match_closed_form():
    H, n = 125.0, 250
    m, se = mc.up_and_out_call_mc(S, 100, H, 1.0, r, q, sig, n, 60_000, seed=4)
    shifted = mc.up_and_out_call_closed(S, 100, mc.bgk_barrier(H, sig, 1.0, n), 1.0, r, q, sig)
    raw = mc.up_and_out_call_closed(S, 100, H, 1.0, r, q, sig)
    assert abs(m - shifted) < 4 * se
    assert abs(m - raw) > 10 * se          # the continuous formula alone is clearly off


def test_hedging_constant_vol_path_gives_small_pnl():
    """If the path realises exactly the implied vol (a deterministic up-down zig-zag), hedging at implied ~ breaks even."""
    from vollab import hedging
    sig = 0.2
    step = sig * np.sqrt(hedging.DT)
    path = 100 * np.exp(np.cumsum(np.r_[0, np.tile([step, -step], 11)[:hedging.N]]))
    out = hedging.hedge_one(path, 0.0, 0.0, sig, 1)
    assert abs(out['pnl']) < 0.15
    assert out['pnl'] == pytest.approx(out['gamma_theory'], abs=0.15)


def test_hedging_profits_when_realised_is_below_implied():
    from vollab import hedging
    flat = np.full(hedging.N + 1, 100.0)
    out = hedging.hedge_one(flat, 0.0, 0.0, 0.2, 1)
    assert out['pnl'] == pytest.approx(out['premium'], rel=1e-6)   # no move: keep the whole premium
