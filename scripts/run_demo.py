"""Quick demo script for pricing and implied vol recovery.

Demonstrates BSM pricing, binomial tree, Monte Carlo simulation,
analytical and numerical Greeks, and implied volatility recovery.
"""

from derivatives_pricing_engine.greeks import finite_difference_greeks
from derivatives_pricing_engine.iv import implied_vol
from derivatives_pricing_engine.pricing import bsm_greeks, bsm_price, crr_binomial_price, monte_carlo_price


def main() -> None:
    spot = 100.0
    strike = 100.0
    maturity = 1.0
    rate = 0.03
    volatility = 0.20
    dividend_yield = 0.01

    call_bsm = bsm_price(spot, strike, maturity, rate, volatility, "call", dividend_yield)
    put_bsm = bsm_price(spot, strike, maturity, rate, volatility, "put", dividend_yield)
    call_tree = crr_binomial_price(spot, strike, maturity, rate, volatility, "call", 500, dividend_yield)
    call_mc, ci = monte_carlo_price(spot, strike, maturity, rate, volatility, "call", paths=100_000, dividend_yield=dividend_yield)

    call_greeks = bsm_greeks(spot, strike, maturity, rate, volatility, "call", dividend_yield)
    num_greeks = finite_difference_greeks(
        pricer=bsm_price,
        spot=spot,
        strike=strike,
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
    print(f"MC Call: {call_mc:.6f} | 95% CI: [{ci[0]:.6f}, {ci[1]:.6f}]")
    print("---")
    print(f"Analytical Delta/Gamma/Vega: {call_greeks.delta:.6f}, {call_greeks.gamma:.6f}, {call_greeks.vega:.6f}")
    print(f"Numerical  Delta/Gamma/Vega: {num_greeks.delta:.6f}, {num_greeks.gamma:.6f}, {num_greeks.vega:.6f}")
    print("---")
    print(f"Recovered IV: {iv.implied_vol:.6f} via {iv.method} (converged={iv.converged}, iters={iv.iterations})")


if __name__ == "__main__":
    main()
