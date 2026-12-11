import math

from derivatives_pricing_engine.data import clean_option_chain, generate_synthetic_market_snapshot
from derivatives_pricing_engine.iv import compute_chain_implied_vols


def test_put_call_parity_recovers_forward_and_dividend() -> None:
    rate = 0.04
    dividend = 0.015
    spot = 100.0
    snapshot = generate_synthetic_market_snapshot(
        symbol="TEST",
        spot=spot,
        seed=11,
        asof="2026-12-11",
        rate=rate,
        dividend_yield=dividend,
    )
    cleaned = clean_option_chain(
        snapshot.option_chains,
        spot=snapshot.spot,
        yield_curve=snapshot.yield_curve,
        asof=snapshot.asof,
    )
    assert cleaned.dropped_rows >= 8
    assert (cleaned.options["bid"] > 0.0).all()
    assert (cleaned.options["rel_spread"] <= 0.40).all()
    assert not cleaned.options.empty

    for result in cleaned.forwards.values():
        assert result.matched_strikes >= 4
        theoretical = spot * math.exp((rate - dividend) * result.maturity)
        assert abs(result.implied_forward - theoretical) < 1e-6
        assert abs(result.implied_dividend_yield - dividend) < 1e-6
        assert result.parity_rmse < 1e-6

    priced = compute_chain_implied_vols(cleaned.options, spot, cleaned.forwards)
    atm = priced[priced["iv_converged"] & ((priced["strike"] / spot - 1.0).abs() < 0.02)]
    assert not atm.empty
    assert abs(float(atm["implied_vol"].median()) - 0.18) < 0.02
