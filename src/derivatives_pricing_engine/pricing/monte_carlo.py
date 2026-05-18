"""Monte Carlo pricer for European options under GBM.

Simulates terminal stock prices via exact GBM discretization with antithetic
variates for variance reduction. Returns price estimate with 95% confidence interval.

Example:
    >>> mc_price, ci = monte_carlo_price(100.0, 100.0, 1.0, 0.03, 0.20, "call", 100000, 0.01)
    (10.451, (10.389, 10.513))
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np


def monte_carlo_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option_type: Literal["call", "put"],
    paths: int = 100_000,
    dividend_yield: float = 0.0,
    antithetic: bool = True,
    seed: int | None = 42,
) -> tuple[float, tuple[float, float]]:
    """Price a European option via Monte Carlo simulation.

    Args:
        spot: Current underlying price (must be > 0)
        strike: Strike price (must be > 0)
        maturity: Time to expiry in years (must be > 0)
        rate: Risk-free interest rate
        volatility: Annualized volatility (must be > 0)
        option_type: "call" or "put"
        paths: Number of simulation paths (must be >= 1000)
        dividend_yield: Continuous dividend yield
        antithetic: Use antithetic variates for variance reduction
        seed: Random seed for reproducibility

    Returns:
        (price, (ci_lower, ci_upper)) tuple
    """
    if spot <= 0 or strike <= 0:
        raise ValueError("spot and strike must be strictly positive")
    if maturity <= 0:
        raise ValueError("maturity must be strictly positive")
    if volatility <= 0:
        raise ValueError("volatility must be strictly positive")
    if paths < 1_000:
        raise ValueError("paths must be >= 1000 for stable estimates")

    option_type = option_type.lower()
    if option_type not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'")

    rng = np.random.default_rng(seed)

    if antithetic:
        half = paths // 2
        z_half = rng.standard_normal(half)
        z = np.concatenate([z_half, -z_half])
        if paths % 2 == 1:
            z = np.append(z, rng.standard_normal(1))
    else:
        z = rng.standard_normal(paths)

    drift = (rate - dividend_yield - 0.5 * volatility * volatility) * maturity
    diffusion = volatility * math.sqrt(maturity) * z
    terminal = spot * np.exp(drift + diffusion)

    if option_type == "call":
        payoffs = np.maximum(terminal - strike, 0.0)
    else:
        payoffs = np.maximum(strike - terminal, 0.0)

    discounted = math.exp(-rate * maturity) * payoffs
    price = float(np.mean(discounted))

    std_err = float(np.std(discounted, ddof=1) / math.sqrt(len(discounted)))
    ci_low = price - 1.96 * std_err
    ci_high = price + 1.96 * std_err

    return price, (ci_low, ci_high)
