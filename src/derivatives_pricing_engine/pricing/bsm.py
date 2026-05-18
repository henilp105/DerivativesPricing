"""Black-Scholes-Merton pricing and analytical Greeks.

Implements closed-form European option pricing under geometric Brownian motion
with continuous dividend yield. Provides analytical Greeks: Delta, Gamma, Theta,
Vega, and Rho.

Example:
    >>> bsm_price(100.0, 100.0, 1.0, 0.03, 0.20, "call", 0.01)
    10.4506
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

from scipy.stats import norm


@dataclass(frozen=True)
class Greeks:
    delta: float
    gamma: float
    theta: float
    vega: float
    rho: float


def _validate_inputs(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    dividend_yield: float,
) -> None:
    if spot <= 0:
        raise ValueError("spot must be strictly positive")
    if strike <= 0:
        raise ValueError("strike must be strictly positive")
    if maturity <= 0:
        raise ValueError("maturity must be strictly positive")
    if volatility <= 0:
        raise ValueError("volatility must be strictly positive")
    if not all(map(math.isfinite, [spot, strike, maturity, rate, volatility, dividend_yield])):
        raise ValueError("all inputs must be finite")


def _d1_d2(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
) -> tuple[float, float]:
    sqrt_t = math.sqrt(maturity)
    d1 = (
        math.log(spot / strike)
        + (rate - dividend_yield + 0.5 * volatility * volatility) * maturity
    ) / (volatility * sqrt_t)
    d2 = d1 - volatility * sqrt_t
    return d1, d2


def bsm_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option_type: Literal["call", "put"],
    dividend_yield: float = 0.0,
) -> float:
    """Price a European call or put option using Black-Scholes-Merton formula.

    Args:
        spot: Current underlying price (must be > 0)
        strike: Strike price (must be > 0)
        maturity: Time to expiry in years (must be > 0)
        rate: Risk-free interest rate
        volatility: Annualized volatility (must be > 0)
        option_type: "call" or "put"
        dividend_yield: Continuous dividend yield

    Returns:
        Option price
    """
    _validate_inputs(spot, strike, maturity, rate, volatility, dividend_yield)

    option_type = option_type.lower()
    if option_type not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'")

    d1, d2 = _d1_d2(spot, strike, maturity, rate, volatility, dividend_yield)
    discount_r = math.exp(-rate * maturity)
    discount_q = math.exp(-dividend_yield * maturity)

    if option_type == "call":
        return spot * discount_q * norm.cdf(d1) - strike * discount_r * norm.cdf(d2)

    return strike * discount_r * norm.cdf(-d2) - spot * discount_q * norm.cdf(-d1)


def bsm_greeks(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option_type: Literal["call", "put"],
    dividend_yield: float = 0.0,
) -> Greeks:
    """Compute analytical Greeks for a European option under BSM.

    Args:
        spot: Current underlying price (must be > 0)
        strike: Strike price (must be > 0)
        maturity: Time to expiry in years (must be > 0)
        rate: Risk-free interest rate
        volatility: Annualized volatility (must be > 0)
        option_type: "call" or "put"
        dividend_yield: Continuous dividend yield

    Returns:
        Greeks dataclass with delta, gamma, theta, vega, rho
    """
    _validate_inputs(spot, strike, maturity, rate, volatility, dividend_yield)

    option_type = option_type.lower()
    if option_type not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'")

    d1, d2 = _d1_d2(spot, strike, maturity, rate, volatility, dividend_yield)
    sqrt_t = math.sqrt(maturity)
    n_d1 = norm.pdf(d1)
    discount_r = math.exp(-rate * maturity)
    discount_q = math.exp(-dividend_yield * maturity)

    gamma = discount_q * n_d1 / (spot * volatility * sqrt_t)
    vega = spot * discount_q * n_d1 * sqrt_t

    if option_type == "call":
        delta = discount_q * norm.cdf(d1)
        theta = (
            -spot * discount_q * n_d1 * volatility / (2.0 * sqrt_t)
            - rate * strike * discount_r * norm.cdf(d2)
            + dividend_yield * spot * discount_q * norm.cdf(d1)
        )
        rho = strike * maturity * discount_r * norm.cdf(d2)
    else:
        delta = discount_q * (norm.cdf(d1) - 1.0)
        theta = (
            -spot * discount_q * n_d1 * volatility / (2.0 * sqrt_t)
            + rate * strike * discount_r * norm.cdf(-d2)
            - dividend_yield * spot * discount_q * norm.cdf(-d1)
        )
        rho = -strike * maturity * discount_r * norm.cdf(-d2)

    return Greeks(delta=delta, gamma=gamma, theta=theta, vega=vega, rho=rho)
