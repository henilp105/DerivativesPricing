from derivatives_pricing_engine.greeks import finite_difference_greeks
from derivatives_pricing_engine.pricing import bsm_greeks, bsm_price


def test_numerical_greeks_track_analytical_bsm() -> None:
    """Test numerical Greeks match analytical BSM Greeks within tolerance."""
    s = 100.0
    k = 100.0
    t = 1.0
    r = 0.03
    q = 0.01
    sigma = 0.2

    analytical = bsm_greeks(s, k, t, r, sigma, "call", q)
    numerical = finite_difference_greeks(
        pricer=bsm_price,
        spot=s,
        strike=k,
        maturity=t,
        rate=r,
        volatility=sigma,
        option_type="call",
        dividend_yield=q,
        ds=0.05,
        dv=1e-4,
        dr=1e-4,
        dt=1.0 / 365.0,
    )

    assert abs(analytical.delta - numerical.delta) < 5e-4
    assert abs(analytical.gamma - numerical.gamma) < 5e-5
    assert abs(analytical.vega - numerical.vega) < 2e-3
