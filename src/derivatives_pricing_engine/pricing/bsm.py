"""Black-Scholes-Merton pricing, Black-76, and analytical Greeks.

European calls and puts under geometric Brownian motion with a continuous
dividend yield. Pricing and Greeks are evaluated with ``scipy.special.ndtr``
so strikes broadcast across a chain. Second-order cross-Greeks are Vanna,
Volga (Vomma), and Charm.

Example:
    >>> bsm_price(100.0, 100.0, 1.0, 0.03, 0.20, "call", 0.01)
    10.450583572185565
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
from scipy.special import ndtr

OptionType = Literal["call", "put"]


@dataclass(frozen=True)
class Greeks:
    delta: float
    gamma: float
    theta: float
    vega: float
    rho: float
    vanna: float = 0.0
    volga: float = 0.0
    charm: float = 0.0


def _validate_inputs(
    spot: np.ndarray,
    strike: np.ndarray,
    maturity: np.ndarray,
    rate: np.ndarray,
    volatility: np.ndarray,
    dividend_yield: np.ndarray,
) -> None:
    if np.any(spot <= 0):
        raise ValueError("spot must be strictly positive")
    if np.any(strike <= 0):
        raise ValueError("strike must be strictly positive")
    if np.any(maturity <= 0):
        raise ValueError("maturity must be strictly positive")
    if np.any(volatility <= 0):
        raise ValueError("volatility must be strictly positive")
    arrays = (spot, strike, maturity, rate, volatility, dividend_yield)
    if any(not np.all(np.isfinite(arr)) for arr in arrays):
        raise ValueError("all inputs must be finite")


def _as_float(value: float | np.ndarray) -> np.ndarray:
    return np.asarray(value, dtype=float)


def _maybe_scalar(result: np.ndarray, *inputs: float | np.ndarray) -> float | np.ndarray:
    if all(np.ndim(value) == 0 for value in inputs):
        return float(result)
    return result


def _normal_pdf(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _d1_d2(
    spot: np.ndarray,
    strike: np.ndarray,
    maturity: np.ndarray,
    rate: np.ndarray,
    volatility: np.ndarray,
    dividend_yield: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    sqrt_t = np.sqrt(maturity)
    d1 = (
        np.log(spot / strike) + (rate - dividend_yield + 0.5 * volatility * volatility) * maturity
    ) / (volatility * sqrt_t)
    d2 = d1 - volatility * sqrt_t
    return d1, d2


def _d1_dT(
    spot: np.ndarray,
    strike: np.ndarray,
    maturity: np.ndarray,
    rate: np.ndarray,
    volatility: np.ndarray,
    dividend_yield: np.ndarray,
) -> np.ndarray:
    """Partial of d1 with respect to time-to-maturity."""
    log_moneyness = np.log(spot / strike)
    carry = rate - dividend_yield + 0.5 * volatility * volatility
    sqrt_t = np.sqrt(maturity)
    numerator = carry * sqrt_t - (log_moneyness + carry * maturity) / (2.0 * sqrt_t)
    return numerator / (volatility * maturity)


def bsm_price(
    spot: float | np.ndarray,
    strike: float | np.ndarray,
    maturity: float | np.ndarray,
    rate: float | np.ndarray,
    volatility: float | np.ndarray,
    option_type: OptionType,
    dividend_yield: float | np.ndarray = 0.0,
) -> float | np.ndarray:
    """Price a European call or put with the Black-Scholes-Merton formula.

    Scalar inputs return a Python float. Array inputs broadcast and return an ndarray.
    """
    spot_a = _as_float(spot)
    strike_a = _as_float(strike)
    maturity_a = _as_float(maturity)
    rate_a = _as_float(rate)
    volatility_a = _as_float(volatility)
    dividend_a = _as_float(dividend_yield)
    _validate_inputs(spot_a, strike_a, maturity_a, rate_a, volatility_a, dividend_a)

    kind = option_type.lower()
    if kind not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'")

    d1, d2 = _d1_d2(spot_a, strike_a, maturity_a, rate_a, volatility_a, dividend_a)
    discount_r = np.exp(-rate_a * maturity_a)
    discount_q = np.exp(-dividend_a * maturity_a)

    if kind == "call":
        value = spot_a * discount_q * ndtr(d1) - strike_a * discount_r * ndtr(d2)
    else:
        value = strike_a * discount_r * ndtr(-d2) - spot_a * discount_q * ndtr(-d1)

    return _maybe_scalar(value, spot, strike, maturity, rate, volatility, dividend_yield)


def black76_price(
    forward: float | np.ndarray,
    strike: float | np.ndarray,
    maturity: float | np.ndarray,
    rate: float | np.ndarray,
    volatility: float | np.ndarray,
    option_type: OptionType,
) -> float | np.ndarray:
    """Price a European option on a forward with Black-76.

    Matches BSM when ``forward = spot * exp((rate - dividend_yield) * maturity)``.
    """
    forward_a = _as_float(forward)
    strike_a = _as_float(strike)
    maturity_a = _as_float(maturity)
    rate_a = _as_float(rate)
    volatility_a = _as_float(volatility)
    _validate_inputs(forward_a, strike_a, maturity_a, rate_a, volatility_a, np.zeros_like(forward_a))

    kind = option_type.lower()
    if kind not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'")

    sqrt_t = np.sqrt(maturity_a)
    d1 = (np.log(forward_a / strike_a) + 0.5 * volatility_a * volatility_a * maturity_a) / (
        volatility_a * sqrt_t
    )
    d2 = d1 - volatility_a * sqrt_t
    discount = np.exp(-rate_a * maturity_a)
    if kind == "call":
        value = discount * (forward_a * ndtr(d1) - strike_a * ndtr(d2))
    else:
        value = discount * (strike_a * ndtr(-d2) - forward_a * ndtr(-d1))
    return _maybe_scalar(value, forward, strike, maturity, rate, volatility)


def bsm_greeks(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option_type: OptionType,
    dividend_yield: float = 0.0,
) -> Greeks:
    """Analytical BSM Greeks, including Vanna, Volga, and Charm.

    Theta is calendar theta, dV/dt, not the derivative with respect to
    time-to-maturity. Charm is -d(Delta)/dT with T the time-to-maturity.
    Vega, Vanna, and Volga are per 1.0 change in volatility, not per vol point.
    """
    spot_a = _as_float(spot)
    strike_a = _as_float(strike)
    maturity_a = _as_float(maturity)
    rate_a = _as_float(rate)
    volatility_a = _as_float(volatility)
    dividend_a = _as_float(dividend_yield)
    _validate_inputs(spot_a, strike_a, maturity_a, rate_a, volatility_a, dividend_a)

    kind = option_type.lower()
    if kind not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'")

    d1, d2 = _d1_d2(spot_a, strike_a, maturity_a, rate_a, volatility_a, dividend_a)
    sqrt_t = np.sqrt(maturity_a)
    n_d1 = _normal_pdf(d1)
    discount_r = np.exp(-rate_a * maturity_a)
    discount_q = np.exp(-dividend_a * maturity_a)

    gamma = discount_q * n_d1 / (spot_a * volatility_a * sqrt_t)
    vega = spot_a * discount_q * n_d1 * sqrt_t
    vanna = -discount_q * n_d1 * d2 / volatility_a
    volga = vega * d1 * d2 / volatility_a

    d1_dt = _d1_dT(spot_a, strike_a, maturity_a, rate_a, volatility_a, dividend_a)
    cdf_d1 = ndtr(d1)
    if kind == "call":
        delta = discount_q * cdf_d1
        theta = (
            -spot_a * discount_q * n_d1 * volatility_a / (2.0 * sqrt_t)
            - rate_a * strike_a * discount_r * ndtr(d2)
            + dividend_a * spot_a * discount_q * cdf_d1
        )
        rho = strike_a * maturity_a * discount_r * ndtr(d2)
        delta_dT = -dividend_a * discount_q * cdf_d1 + discount_q * n_d1 * d1_dt
    else:
        delta = discount_q * (cdf_d1 - 1.0)
        theta = (
            -spot_a * discount_q * n_d1 * volatility_a / (2.0 * sqrt_t)
            + rate_a * strike_a * discount_r * ndtr(-d2)
            - dividend_a * spot_a * discount_q * ndtr(-d1)
        )
        rho = -strike_a * maturity_a * discount_r * ndtr(-d2)
        delta_dT = -dividend_a * discount_q * (cdf_d1 - 1.0) + discount_q * n_d1 * d1_dt

    charm = -delta_dT
    return Greeks(
        delta=float(delta),
        gamma=float(gamma),
        theta=float(theta),
        vega=float(vega),
        rho=float(rho),
        vanna=float(vanna),
        volga=float(volga),
        charm=float(charm),
    )
