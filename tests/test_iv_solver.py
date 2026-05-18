from derivatives_pricing_engine.iv import implied_vol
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
