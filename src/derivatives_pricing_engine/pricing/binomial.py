"""Cox-Ross-Rubinstein binomial tree pricer for European options.

Implements the CRR lattice model for European option pricing. The tree converges
to BSM as the number of steps increases.

Example:
    >>> crr_binomial_price(100.0, 100.0, 1.0, 0.03, 0.20, "call", 500, 0.01)
    10.4512
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np


def crr_binomial_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option_type: Literal["call", "put"],
    steps: int = 500,
    dividend_yield: float = 0.0,
) -> float:
    """Price a European option using CRR binomial tree.

    Args:
        spot: Current underlying price (must be > 0)
        strike: Strike price (must be > 0)
        maturity: Time to expiry in years (must be > 0)
        rate: Risk-free interest rate
        volatility: Annualized volatility (must be > 0)
        option_type: "call" or "put"
        steps: Number of time steps (must be >= 2)
        dividend_yield: Continuous dividend yield

    Returns:
        Option price
    """
    if spot <= 0 or strike <= 0:
        raise ValueError("spot and strike must be strictly positive")
    if maturity <= 0:
        raise ValueError("maturity must be strictly positive")
    if volatility <= 0:
        raise ValueError("volatility must be strictly positive")
    if steps < 2:
        raise ValueError("steps must be >= 2")

    option_type = option_type.lower()
    if option_type not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'")

    dt = maturity / steps
    u = math.exp(volatility * math.sqrt(dt))
    d = 1.0 / u
    growth = math.exp((rate - dividend_yield) * dt)
    p = (growth - d) / (u - d)

    if p <= 0.0 or p >= 1.0:
        raise ValueError("risk-neutral probability out of bounds; increase steps or review inputs")

    terminal_spots = np.array([spot * (u ** j) * (d ** (steps - j)) for j in range(steps + 1)])

    if option_type == "call":
        values = np.maximum(terminal_spots - strike, 0.0)
    else:
        values = np.maximum(strike - terminal_spots, 0.0)

    discount = math.exp(-rate * dt)
    for _ in range(steps):
        values = discount * (p * values[1:] + (1.0 - p) * values[:-1])

    return float(values[0])
