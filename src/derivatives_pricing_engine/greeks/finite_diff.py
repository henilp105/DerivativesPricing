"""Finite-difference Greeks for generic pricing functions.

Computes numerical approximations of Delta, Gamma, Theta, Vega, and Rho
using central finite differences.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


PriceFn = Callable[[float, float, float, float, float, str, float], float]


@dataclass(frozen=True)
class NumericalGreeks:
    delta: float
    gamma: float
    theta: float
    vega: float
    rho: float


def finite_difference_greeks(
    pricer: PriceFn,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option_type: str,
    dividend_yield: float = 0.0,
    ds: float = 0.01,
    dv: float = 1e-4,
    dr: float = 1e-4,
    dt: float = 1.0 / 365.0,
) -> NumericalGreeks:
    if spot <= ds:
        raise ValueError("spot must exceed ds for central difference")
    if maturity <= dt:
        raise ValueError("maturity must exceed dt for theta estimation")

    base = pricer(spot, strike, maturity, rate, volatility, option_type, dividend_yield)

    up_s = pricer(spot + ds, strike, maturity, rate, volatility, option_type, dividend_yield)
    down_s = pricer(spot - ds, strike, maturity, rate, volatility, option_type, dividend_yield)
    delta = (up_s - down_s) / (2.0 * ds)
    gamma = (up_s - 2.0 * base + down_s) / (ds * ds)

    up_v = pricer(spot, strike, maturity, rate, volatility + dv, option_type, dividend_yield)
    down_v = pricer(spot, strike, maturity, rate, volatility - dv, option_type, dividend_yield)
    vega = (up_v - down_v) / (2.0 * dv)

    up_r = pricer(spot, strike, maturity, rate + dr, volatility, option_type, dividend_yield)
    down_r = pricer(spot, strike, maturity, rate - dr, volatility, option_type, dividend_yield)
    rho = (up_r - down_r) / (2.0 * dr)

    # Theta is quoted as dV/dt, with t = time-to-maturity.
    # Market convention often reports negative carry for long options.
    earlier = pricer(spot, strike, maturity - dt, rate, volatility, option_type, dividend_yield)
    theta = (earlier - base) / dt

    return NumericalGreeks(delta=delta, gamma=gamma, theta=theta, vega=vega, rho=rho)
