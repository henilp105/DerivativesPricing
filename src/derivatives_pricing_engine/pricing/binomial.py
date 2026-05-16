"""Cox-Ross-Rubinstein binomial tree pricer for European options."""

from __future__ import annotations

import math

import numpy as np


def crr_binomial_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option_type: str,
    steps: int = 500,
    dividend_yield: float = 0.0,
) -> float:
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
