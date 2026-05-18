from derivatives_pricing_engine.pricing import bsm_price, crr_binomial_price, monte_carlo_price


def test_binomial_converges_close_to_bsm() -> None:
    """Test binomial tree price converges to BSM for large step counts."""
    s = 100.0
    k = 100.0
    t = 1.0
    r = 0.03
    q = 0.01
    sigma = 0.2

    bsm = bsm_price(s, k, t, r, sigma, "call", q)
    tree = crr_binomial_price(s, k, t, r, sigma, "call", steps=1200, dividend_yield=q)

    assert abs(bsm - tree) < 0.03


def test_monte_carlo_ci_contains_bsm() -> None:
    """Test Monte Carlo confidence interval contains BSM price."""
    s = 100.0
    k = 105.0
    t = 1.0
    r = 0.03
    q = 0.01
    sigma = 0.25

    bsm = bsm_price(s, k, t, r, sigma, "put", q)
    mc_price, ci = monte_carlo_price(
        s, k, t, r, sigma, "put", paths=120_000, dividend_yield=q, antithetic=True, seed=7
    )

    assert ci[0] <= bsm <= ci[1]
    assert abs(mc_price - bsm) < 0.12
