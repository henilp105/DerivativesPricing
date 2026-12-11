import math

import numpy as np
import pytest

from derivatives_pricing_engine.pricing import black76_price, bsm_greeks, bsm_price


def test_put_call_parity_with_dividend_yield() -> None:
    """Test put-call parity holds with continuous dividend yield."""
    s = 100.0
    k = 100.0
    t = 1.0
    r = 0.05
    q = 0.02
    sigma = 0.20

    call = bsm_price(s, k, t, r, sigma, "call", q)
    put = bsm_price(s, k, t, r, sigma, "put", q)

    lhs = call - put
    rhs = s * math.exp(-q * t) - k * math.exp(-r * t)

    assert abs(lhs - rhs) < 1e-10


def test_option_price_monotonic_in_volatility() -> None:
    """Test that option price increases with volatility."""
    s = 100.0
    k = 95.0
    t = 0.75
    r = 0.03
    q = 0.0

    low_vol = bsm_price(s, k, t, r, 0.1, "call", q)
    high_vol = bsm_price(s, k, t, r, 0.4, "call", q)

    assert high_vol > low_vol


def test_vectorized_bsm_matches_scalar() -> None:
    strikes = np.array([80.0, 100.0, 120.0])
    vector = bsm_price(100.0, strikes, 1.0, 0.03, 0.2, "call", 0.01)
    for strike, price in zip(strikes, vector, strict=True):
        assert abs(price - bsm_price(100.0, float(strike), 1.0, 0.03, 0.2, "call", 0.01)) < 1e-12


def test_black76_matches_bsm_with_r_equals_q() -> None:
    spot = 100.0
    strike = 105.0
    maturity = 0.75
    rate = 0.04
    volatility = 0.22
    black = black76_price(spot, strike, maturity, rate, volatility, "put")
    merton = bsm_price(spot, strike, maturity, rate, volatility, "put", dividend_yield=rate)
    assert abs(black - merton) < 1e-10


def test_black76_matches_bsm_forward() -> None:
    spot = 100.0
    strike = 90.0
    maturity = 1.25
    rate = 0.03
    dividend = 0.01
    volatility = 0.18
    forward = spot * math.exp((rate - dividend) * maturity)
    black = black76_price(forward, strike, maturity, rate, volatility, "call")
    merton = bsm_price(spot, strike, maturity, rate, volatility, "call", dividend)
    assert abs(black - merton) < 1e-10


def test_bsm_input_validation() -> None:
    with pytest.raises(ValueError):
        bsm_price(-1.0, 100.0, 1.0, 0.01, 0.2, "call")
    with pytest.raises(ValueError):
        bsm_price(100.0, 100.0, 1.0, 0.01, 0.2, "straddle")


def test_cross_greeks_match_finite_differences() -> None:
    spot = 100.0
    strike = 100.0
    maturity = 0.8
    rate = 0.02
    dividend = 0.01
    volatility = 0.25
    analytical = bsm_greeks(spot, strike, maturity, rate, volatility, "call", dividend)
    bump_s = 1e-4 * spot
    bump_v = 1e-4
    bump_t = 1e-4

    def price(spot_: float, vol_: float, maturity_: float) -> float:
        return float(bsm_price(spot_, strike, maturity_, rate, vol_, "call", dividend))

    vanna = (
        price(spot + bump_s, volatility + bump_v, maturity)
        - price(spot + bump_s, volatility - bump_v, maturity)
        - price(spot - bump_s, volatility + bump_v, maturity)
        + price(spot - bump_s, volatility - bump_v, maturity)
    ) / (4.0 * bump_s * bump_v)
    volga = (
        price(spot, volatility + bump_v, maturity)
        - 2.0 * price(spot, volatility, maturity)
        + price(spot, volatility - bump_v, maturity)
    ) / (bump_v * bump_v)
    delta_up = bsm_greeks(spot, strike, maturity + bump_t, rate, volatility, "put", dividend).delta
    delta_down = bsm_greeks(spot, strike, maturity - bump_t, rate, volatility, "put", dividend).delta
    charm = -((delta_up - delta_down) / (2.0 * bump_t))
    put = bsm_greeks(spot, strike, maturity, rate, volatility, "put", dividend)

    assert abs(analytical.vanna - vanna) < 1e-4
    assert abs(analytical.volga - volga) < 1e-2
    assert abs(put.charm - charm) < 1e-3
