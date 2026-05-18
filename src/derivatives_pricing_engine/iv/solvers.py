"""Implied volatility inversion with robust solver orchestration.

Implements Newton-Raphson and bisection methods for implied volatility recovery.
Uses Newton-Raphson for fast local convergence with bisection fallback for
global robustness in low-Vega regimes.

Example:
    >>> result = implied_vol(10.45, 100.0, 100.0, 1.0, 0.03, "call", 0.01)
    >>> result.implied_vol
    0.200000
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from derivatives_pricing_engine.pricing.bsm import bsm_greeks, bsm_price


@dataclass(frozen=True)
class IVResult:
    implied_vol: float
    method: str
    iterations: int
    converged: bool


def implied_vol_newton(
    market_price: float,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    option_type: Literal["call", "put"],
    dividend_yield: float = 0.0,
    initial_vol: float = 0.2,
    tol: float = 1e-8,
    max_iter: int = 100,
) -> IVResult:
    """Recover implied volatility using Newton-Raphson method.

    Args:
        market_price: Observed market option price
        spot: Current underlying price
        strike: Strike price
        maturity: Time to expiry in years
        rate: Risk-free interest rate
        option_type: "call" or "put"
        dividend_yield: Continuous dividend yield
        initial_vol: Initial volatility guess
        tol: Convergence tolerance
        max_iter: Maximum iterations

    Returns:
        IVResult with implied_vol, method, iterations, converged
    """
    sigma = initial_vol

    for i in range(1, max_iter + 1):
        model_price = bsm_price(
            spot=spot,
            strike=strike,
            maturity=maturity,
            rate=rate,
            volatility=sigma,
            option_type=option_type,
            dividend_yield=dividend_yield,
        )
        diff = model_price - market_price

        if abs(diff) < tol:
            return IVResult(implied_vol=sigma, method="newton", iterations=i, converged=True)

        vega = bsm_greeks(
            spot=spot,
            strike=strike,
            maturity=maturity,
            rate=rate,
            volatility=sigma,
            option_type=option_type,
            dividend_yield=dividend_yield,
        ).vega

        if abs(vega) < 1e-10:
            return IVResult(implied_vol=sigma, method="newton", iterations=i, converged=False)

        step = diff / vega
        if step > 0.5:
            step = 0.5
        elif step < -0.5:
            step = -0.5

        sigma -= step
        if sigma <= 1e-8 or sigma > 10.0:
            return IVResult(implied_vol=max(min(sigma, 10.0), 1e-8), method="newton", iterations=i, converged=False)

    return IVResult(implied_vol=sigma, method="newton", iterations=max_iter, converged=False)


def implied_vol_bisection(
    market_price: float,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    option_type: Literal["call", "put"],
    dividend_yield: float = 0.0,
    low: float = 1e-6,
    high: float = 5.0,
    tol: float = 1e-8,
    max_iter: int = 200,
) -> IVResult:
    """Recover implied volatility using bisection method.

    Args:
        market_price: Observed market option price
        spot: Current underlying price
        strike: Strike price
        maturity: Time to expiry in years
        rate: Risk-free interest rate
        option_type: "call" or "put"
        dividend_yield: Continuous dividend yield
        low: Lower bound for volatility search
        high: Upper bound for volatility search
        tol: Convergence tolerance
        max_iter: Maximum iterations

    Returns:
        IVResult with implied_vol, method, iterations, converged
    """
    f_low = bsm_price(spot, strike, maturity, rate, low, option_type, dividend_yield) - market_price
    f_high = bsm_price(spot, strike, maturity, rate, high, option_type, dividend_yield) - market_price

    if f_low * f_high > 0:
        return IVResult(implied_vol=low, method="bisection", iterations=0, converged=False)

    left = low
    right = high

    for i in range(1, max_iter + 1):
        mid = 0.5 * (left + right)
        f_mid = bsm_price(spot, strike, maturity, rate, mid, option_type, dividend_yield) - market_price

        if abs(f_mid) < tol or (right - left) < tol:
            return IVResult(implied_vol=mid, method="bisection", iterations=i, converged=True)

        if f_low * f_mid < 0:
            right = mid
            f_high = f_mid
        else:
            left = mid
            f_low = f_mid

    return IVResult(implied_vol=0.5 * (left + right), method="bisection", iterations=max_iter, converged=False)


def implied_vol(
    market_price: float,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    option_type: Literal["call", "put"],
    dividend_yield: float = 0.0,
    initial_vol: float = 0.2,
) -> IVResult:
    """Recover implied volatility using Newton-Raphson with bisection fallback.

    Args:
        market_price: Observed market option price
        spot: Current underlying price
        strike: Strike price
        maturity: Time to expiry in years
        rate: Risk-free interest rate
        option_type: "call" or "put"
        dividend_yield: Continuous dividend yield
        initial_vol: Initial volatility guess

    Returns:
        IVResult with implied_vol, method, iterations, converged
    """
    newton = implied_vol_newton(
        market_price=market_price,
        spot=spot,
        strike=strike,
        maturity=maturity,
        rate=rate,
        option_type=option_type,
        dividend_yield=dividend_yield,
        initial_vol=initial_vol,
    )
    if newton.converged:
        return newton

    return implied_vol_bisection(
        market_price=market_price,
        spot=spot,
        strike=strike,
        maturity=maturity,
        rate=rate,
        option_type=option_type,
        dividend_yield=dividend_yield,
    )
