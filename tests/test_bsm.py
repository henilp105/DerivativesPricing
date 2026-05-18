import math

from derivatives_pricing_engine.pricing import bsm_price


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
