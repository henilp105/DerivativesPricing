"""Offline smoke demo for pricing, early exercise, and implied volatility."""

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from derivatives_pricing_engine.greeks import finite_difference_greeks
from derivatives_pricing_engine.iv import implied_vol
from derivatives_pricing_engine.pricing import (
    bsm_greeks,
    bsm_price,
    crr_binomial_price,
    monte_carlo_price,
)


def main() -> None:
    spot = 100.0
    strike = 100.0
    maturity = 1.0
    rate = 0.03
    volatility = 0.20
    dividend_yield = 0.01

    call_bsm = bsm_price(spot, strike, maturity, rate, volatility, "call", dividend_yield)
    put_bsm = bsm_price(spot, strike, maturity, rate, volatility, "put", dividend_yield)
    call_tree = crr_binomial_price(
        spot, strike, maturity, rate, volatility, "call", 500, dividend_yield
    )
    european_put = crr_binomial_price(
        80.0, 100.0, 1.0, 0.08, 0.25, "put", 400, 0.0, american=False
    )
    american_put = crr_binomial_price(
        80.0, 100.0, 1.0, 0.08, 0.25, "put", 400, 0.0, american=True
    )
    call_mc, ci = monte_carlo_price(
        spot,
        strike,
        maturity,
        rate,
        volatility,
        "call",
        paths=50_000,
        dividend_yield=dividend_yield,
    )
    greek_strike = 110.0
    call_greeks = bsm_greeks(spot, greek_strike, maturity, rate, volatility, "call", dividend_yield)
    num_greeks = finite_difference_greeks(
        pricer=bsm_price,
        spot=spot,
        strike=greek_strike,
        maturity=maturity,
        rate=rate,
        volatility=volatility,
        option_type="call",
        dividend_yield=dividend_yield,
    )
    iv = implied_vol(call_bsm, spot, strike, maturity, rate, "call", dividend_yield)

    print("=== Derivatives Pricing Engine Demo ===")
    print(f"BSM Call: {call_bsm:.6f}")
    print(f"BSM Put: {put_bsm:.6f}")
    print(f"CRR Call (500 steps): {call_tree:.6f}")
    print(f"European put / American put: {european_put:.6f} / {american_put:.6f}")
    print(f"Early-exercise premium: {american_put - european_put:.6f}")
    print(f"MC Call: {call_mc:.6f} | 95% CI: [{ci[0]:.6f}, {ci[1]:.6f}]")
    print("---")
    print(f"Greeks below are for K={greek_strike:.0f}, where Vanna and Volga are away from the d2=0 point.")
    print(
        "Analytical Delta/Gamma/Vega/Vanna/Volga/Charm: "
        f"{call_greeks.delta:.6f}, {call_greeks.gamma:.6f}, {call_greeks.vega:.6f}, "
        f"{call_greeks.vanna:.6f}, {call_greeks.volga:.6f}, {call_greeks.charm:.6f}"
    )
    print(
        f"Numerical  Delta/Gamma/Vega/Vanna/Volga: {num_greeks.delta:.6f}, "
        f"{num_greeks.gamma:.6f}, {num_greeks.vega:.6f}, {num_greeks.vanna:.6f}, {num_greeks.volga:.6f}"
    )
    print("---")
    print(
        f"Recovered IV: {iv.implied_vol:.6f} via {iv.method} "
        f"(converged={iv.converged}, iters={iv.iterations})"
    )


if __name__ == "__main__":
    main()
