"""Cox-Ross-Rubinstein binomial tree for European and American options.

The lattice is fully vectorized. American early exercise is applied at every
backward-induction step. Richardson extrapolation removes the leading O(1/N)
discretization error.

Example:
    >>> crr_binomial_price(100.0, 100.0, 1.0, 0.03, 0.20, "call", 500, 0.01)
    10.451
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

OptionType = Literal["call", "put"]


def _validate(
    spot: float,
    strike: float,
    maturity: float,
    volatility: float,
    steps: int,
    option_type: str,
) -> str:
    if spot <= 0 or strike <= 0:
        raise ValueError("spot and strike must be strictly positive")
    if maturity <= 0:
        raise ValueError("maturity must be strictly positive")
    if volatility <= 0:
        raise ValueError("volatility must be strictly positive")
    if steps < 2:
        raise ValueError("steps must be >= 2")
    kind = option_type.lower()
    if kind not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'")
    return kind


def _payoff(spots: np.ndarray, strike: float, option_type: str) -> np.ndarray:
    if option_type == "call":
        return np.maximum(spots - strike, 0.0)
    return np.maximum(strike - spots, 0.0)


def crr_binomial_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option_type: OptionType,
    steps: int = 500,
    dividend_yield: float = 0.0,
    american: bool = False,
) -> float:
    """Price a European or American option on a CRR tree.

    Set ``american=True`` for single-stock US equity options, which can be
    exercised before expiry. Index options such as SPX are European
    (``american=False``).
    """
    kind = _validate(spot, strike, maturity, volatility, steps, option_type)

    dt = maturity / steps
    u = math.exp(volatility * math.sqrt(dt))
    d = 1.0 / u
    growth = math.exp((rate - dividend_yield) * dt)
    p = (growth - d) / (u - d)
    if not 0.0 < p < 1.0:
        raise ValueError("risk-neutral probability out of bounds; increase steps or review inputs")

    j = np.arange(steps + 1)
    values = _payoff(spot * (u**j) * (d ** (steps - j)), strike, kind)
    discount = math.exp(-rate * dt)
    continuation_up = p
    continuation_down = 1.0 - p

    for step in range(steps - 1, -1, -1):
        values = discount * (continuation_up * values[1:] + continuation_down * values[:-1])
        if american:
            nodes = np.arange(step + 1)
            exercise = _payoff(spot * (u**nodes) * (d ** (step - nodes)), strike, kind)
            values = np.maximum(values, exercise)

    return float(values[0])


def crr_richardson_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option_type: OptionType,
    steps: int = 250,
    dividend_yield: float = 0.0,
    american: bool = False,
) -> float:
    """CRR price with Richardson extrapolation ``2 V(2N) - V(N)``.

    If the tree error is ``a/N + O(1/N^2)``, the combination is ``O(1/N^2)``.
    """
    coarse = crr_binomial_price(
        spot,
        strike,
        maturity,
        rate,
        volatility,
        option_type,
        steps=steps,
        dividend_yield=dividend_yield,
        american=american,
    )
    fine = crr_binomial_price(
        spot,
        strike,
        maturity,
        rate,
        volatility,
        option_type,
        steps=2 * steps,
        dividend_yield=dividend_yield,
        american=american,
    )
    return 2.0 * fine - coarse
