"""Finite-difference Greeks for a generic pricing function.

Spot bumps scale with the underlying so index levels do not cancel.
Theta uses a central difference when maturity allows it. Vanna and Volga
are mixed and pure second differences in spot and volatility.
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
    vanna: float = 0.0
    volga: float = 0.0


def finite_difference_greeks(
    pricer: PriceFn,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option_type: str,
    dividend_yield: float = 0.0,
    ds: float | None = None,
    dv: float = 1e-4,
    dr: float = 1e-4,
    dt: float = 1.0 / 365.0,
) -> NumericalGreeks:
    """Central-difference Greeks.

    ``ds`` defaults to ``max(1e-4 * spot, 1e-4)``. Theta is calendar theta.
    A central time difference is used when ``maturity > 2 dt``; otherwise the
    estimator falls back to a one-sided step toward expiry.
    """
    if ds is None:
        ds = max(1e-4 * spot, 1e-4)
    if ds <= 0 or dv <= 0 or dr <= 0 or dt <= 0:
        raise ValueError("finite-difference steps must be strictly positive")
    if spot <= ds:
        raise ValueError("spot must exceed ds for central difference")
    if maturity <= dt:
        raise ValueError("maturity must exceed dt for theta estimation")
    if volatility <= dv:
        raise ValueError("volatility must exceed dv for central difference")

    def price(spot_: float, maturity_: float, rate_: float, volatility_: float) -> float:
        return float(pricer(spot_, strike, maturity_, rate_, volatility_, option_type, dividend_yield))

    base = price(spot, maturity, rate, volatility)
    up_s = price(spot + ds, maturity, rate, volatility)
    down_s = price(spot - ds, maturity, rate, volatility)
    delta = (up_s - down_s) / (2.0 * ds)
    gamma = (up_s - 2.0 * base + down_s) / (ds * ds)

    up_v = price(spot, maturity, rate, volatility + dv)
    down_v = price(spot, maturity, rate, volatility - dv)
    vega = (up_v - down_v) / (2.0 * dv)
    volga = (up_v - 2.0 * base + down_v) / (dv * dv)

    up_r = price(spot, maturity, rate + dr, volatility)
    down_r = price(spot, maturity, rate - dr, volatility)
    rho = (up_r - down_r) / (2.0 * dr)

    up_s_up_v = price(spot + ds, maturity, rate, volatility + dv)
    up_s_down_v = price(spot + ds, maturity, rate, volatility - dv)
    down_s_up_v = price(spot - ds, maturity, rate, volatility + dv)
    down_s_down_v = price(spot - ds, maturity, rate, volatility - dv)
    vanna = (up_s_up_v - up_s_down_v - down_s_up_v + down_s_down_v) / (4.0 * ds * dv)

    earlier = price(spot, maturity - dt, rate, volatility)
    if maturity > 2.0 * dt:
        later = price(spot, maturity + dt, rate, volatility)
        theta = (earlier - later) / (2.0 * dt)
    else:
        theta = (earlier - base) / dt

    return NumericalGreeks(
        delta=delta,
        gamma=gamma,
        theta=theta,
        vega=vega,
        rho=rho,
        vanna=vanna,
        volga=volga,
    )
