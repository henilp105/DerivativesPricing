import math

from derivatives_pricing_engine.iv import (
    brenner_subrahmanyam_guess,
    implied_vol,
    implied_vol_bisection,
    implied_vol_brent,
)
from derivatives_pricing_engine.pricing import bsm_price


def test_implied_vol_recovery() -> None:
    """Test implied volatility recovery from synthetic BSM prices."""
    s = 100.0
    k = 100.0
    t = 0.5
    r = 0.02
    q = 0.01
    true_sigma = 0.27

    market = bsm_price(s, k, t, r, true_sigma, "call", q)
    recovered = implied_vol(market, s, k, t, r, "call", q, initial_vol=0.15)

    assert recovered.converged
    assert abs(recovered.implied_vol - true_sigma) < 1e-6


def test_default_brenner_subrahmanyam_guess_recovers_vol() -> None:
    spot = 100.0
    strike = 100.0
    maturity = 0.5
    rate = 0.01
    dividend = 0.0
    true_sigma = 0.22
    market = bsm_price(spot, strike, maturity, rate, true_sigma, "call", dividend)
    guess = brenner_subrahmanyam_guess(market, spot, strike, maturity, rate, "call", dividend)
    intrinsic = max(0.0, spot * math.exp(-dividend * maturity) - strike * math.exp(-rate * maturity))
    expected = math.sqrt(2.0 * math.pi / maturity) * (market - intrinsic) / spot
    assert abs(guess - min(max(expected, 0.05), 2.0)) < 1e-12
    recovered = implied_vol(market, spot, strike, maturity, rate, "call", dividend)
    assert recovered.converged
    assert abs(recovered.implied_vol - true_sigma) < 1e-6


def test_bisection_and_brent_recover_wing_vol() -> None:
    spot = 100.0
    strike = 140.0
    maturity = 0.4
    rate = 0.02
    dividend = 0.0
    true_sigma = 0.45
    market = bsm_price(spot, strike, maturity, rate, true_sigma, "call", dividend)
    brent = implied_vol_brent(market, spot, strike, maturity, rate, "call", dividend)
    bisection = implied_vol_bisection(market, spot, strike, maturity, rate, "call", dividend)
    assert brent.converged and brent.method == "brent"
    assert bisection.converged and bisection.method == "bisection"
    assert abs(brent.implied_vol - true_sigma) < 1e-6
    assert abs(bisection.implied_vol - true_sigma) < 1e-6


def test_price_below_intrinsic_is_rejected() -> None:
    rejected = implied_vol(0.01, 100.0, 100.0, 1.0, 0.05, "call", 0.0)
    assert not rejected.converged
    assert rejected.method == "no-arbitrage"
