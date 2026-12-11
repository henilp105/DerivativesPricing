"""Implied volatility inversion.

Quotes outside Black-Scholes no-arbitrage bounds are rejected before any
root search. Newton-Raphson starts from the Brenner-Subrahmanyam time-value
guess and falls back to Brent, then bisection, in the wings.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from derivatives_pricing_engine.pricing.bsm import bsm_greeks, bsm_price

OptionType = Literal["call", "put"]


@dataclass(frozen=True)
class IVResult:
    implied_vol: float
    method: str
    iterations: int
    converged: bool


def arbitrage_bounds(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    option_type: OptionType,
    dividend_yield: float = 0.0,
) -> tuple[float, float]:
    """Strict European price bounds, exclusive of the discounted forward intrinsic."""
    discount_r = math.exp(-rate * maturity)
    discount_q = math.exp(-dividend_yield * maturity)
    if option_type.lower() == "call":
        lower = max(0.0, spot * discount_q - strike * discount_r)
        upper = spot * discount_q
    elif option_type.lower() == "put":
        lower = max(0.0, strike * discount_r - spot * discount_q)
        upper = strike * discount_r
    else:
        raise ValueError("option_type must be 'call' or 'put'")
    return lower, upper


def _outside_bounds(
    market_price: float,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    option_type: OptionType,
    dividend_yield: float,
) -> bool:
    lower, upper = arbitrage_bounds(spot, strike, maturity, rate, option_type, dividend_yield)
    return market_price <= lower or market_price >= upper


def brenner_subrahmanyam_guess(
    market_price: float,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    option_type: OptionType,
    dividend_yield: float = 0.0,
) -> float:
    """ATM time-value approximation ``sqrt(2 pi / T) * time_value / (S e^{-qT})``."""
    lower, _upper = arbitrage_bounds(spot, strike, maturity, rate, option_type, dividend_yield)
    time_value = max(market_price - lower, 0.0)
    scale = spot * math.exp(-dividend_yield * maturity)
    if time_value <= 0.0 or scale <= 0.0 or maturity <= 0.0:
        return 0.2
    guess = math.sqrt(2.0 * math.pi / maturity) * time_value / scale
    return float(min(max(guess, 0.05), 2.0))


def implied_vol_newton(
    market_price: float,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    option_type: OptionType,
    dividend_yield: float = 0.0,
    initial_vol: float | None = None,
    tol: float = 1e-8,
    max_iter: int = 100,
) -> IVResult:
    """Recover implied volatility with damped Newton-Raphson."""
    if _outside_bounds(market_price, spot, strike, maturity, rate, option_type, dividend_yield):
        return IVResult(implied_vol=float("nan"), method="no-arbitrage", iterations=0, converged=False)

    if initial_vol is None:
        sigma = brenner_subrahmanyam_guess(
            market_price, spot, strike, maturity, rate, option_type, dividend_yield
        )
    else:
        sigma = initial_vol

    for i in range(1, max_iter + 1):
        model_price = float(
            bsm_price(spot, strike, maturity, rate, sigma, option_type, dividend_yield)
        )
        diff = model_price - market_price
        if abs(diff) < tol:
            return IVResult(implied_vol=sigma, method="newton", iterations=i, converged=True)

        vega = bsm_greeks(
            spot, strike, maturity, rate, sigma, option_type, dividend_yield
        ).vega
        if abs(vega) < 1e-10:
            return IVResult(implied_vol=sigma, method="newton", iterations=i, converged=False)

        step = diff / vega
        step = min(max(step, -0.5), 0.5)
        sigma -= step
        if sigma <= 1e-8 or sigma > 5.0:
            return IVResult(
                implied_vol=min(max(sigma, 1e-8), 5.0),
                method="newton",
                iterations=i,
                converged=False,
            )

    return IVResult(implied_vol=sigma, method="newton", iterations=max_iter, converged=False)


def _objective(
    sigma: float,
    market_price: float,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    option_type: OptionType,
    dividend_yield: float,
) -> float:
    return float(bsm_price(spot, strike, maturity, rate, sigma, option_type, dividend_yield)) - market_price


def implied_vol_brent(
    market_price: float,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    option_type: OptionType,
    dividend_yield: float = 0.0,
    low: float = 1e-6,
    high: float = 5.0,
    tol: float = 1e-8,
) -> IVResult:
    """Recover implied volatility with Brent's method."""
    if _outside_bounds(market_price, spot, strike, maturity, rate, option_type, dividend_yield):
        return IVResult(implied_vol=float("nan"), method="no-arbitrage", iterations=0, converged=False)

    f_low = _objective(low, market_price, spot, strike, maturity, rate, option_type, dividend_yield)
    f_high = _objective(high, market_price, spot, strike, maturity, rate, option_type, dividend_yield)
    if f_low * f_high > 0.0:
        return IVResult(implied_vol=low, method="brent", iterations=0, converged=False)

    sigma = float(
        brentq(
            _objective,
            low,
            high,
            args=(market_price, spot, strike, maturity, rate, option_type, dividend_yield),
            xtol=tol,
            rtol=tol,
            maxiter=200,
        )
    )
    return IVResult(implied_vol=sigma, method="brent", iterations=0, converged=True)


def implied_vol_bisection(
    market_price: float,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    option_type: OptionType,
    dividend_yield: float = 0.0,
    low: float = 1e-6,
    high: float = 5.0,
    tol: float = 1e-8,
    max_iter: int = 200,
) -> IVResult:
    """Recover implied volatility by bisection."""
    if _outside_bounds(market_price, spot, strike, maturity, rate, option_type, dividend_yield):
        return IVResult(implied_vol=float("nan"), method="no-arbitrage", iterations=0, converged=False)

    f_low = _objective(low, market_price, spot, strike, maturity, rate, option_type, dividend_yield)
    f_high = _objective(high, market_price, spot, strike, maturity, rate, option_type, dividend_yield)
    if f_low * f_high > 0.0:
        return IVResult(implied_vol=low, method="bisection", iterations=0, converged=False)

    left = low
    right = high
    for i in range(1, max_iter + 1):
        mid = 0.5 * (left + right)
        f_mid = _objective(mid, market_price, spot, strike, maturity, rate, option_type, dividend_yield)
        if abs(f_mid) < tol or (right - left) < tol:
            return IVResult(implied_vol=mid, method="bisection", iterations=i, converged=True)
        if f_low * f_mid < 0.0:
            right = mid
            f_high = f_mid
        else:
            left = mid
            f_low = f_mid

    return IVResult(
        implied_vol=0.5 * (left + right),
        method="bisection",
        iterations=max_iter,
        converged=False,
    )


def implied_vol(
    market_price: float,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    option_type: OptionType,
    dividend_yield: float = 0.0,
    initial_vol: float | None = None,
) -> IVResult:
    """Newton-Raphson implied vol, with Brent and bisection fallbacks."""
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

    if newton.method == "no-arbitrage":
        return newton

    brent = implied_vol_brent(
        market_price=market_price,
        spot=spot,
        strike=strike,
        maturity=maturity,
        rate=rate,
        option_type=option_type,
        dividend_yield=dividend_yield,
    )
    if brent.converged:
        return brent

    return implied_vol_bisection(
        market_price=market_price,
        spot=spot,
        strike=strike,
        maturity=maturity,
        rate=rate,
        option_type=option_type,
        dividend_yield=dividend_yield,
    )


def compute_chain_implied_vols(
    options: pd.DataFrame,
    spot: float,
    forwards: dict,
    price_col: str = "mid_price",
) -> pd.DataFrame:
    """Invert implied vol for each cleaned chain row.

    ``forwards`` maps expiry strings to objects with ``maturity``,
    ``risk_free_rate``, and ``implied_dividend_yield``. Rows that violate
    no-arbitrage bounds keep a NaN implied vol and ``iv_converged=False``.
    """
    required = {"expiry", "strike", "option_type", price_col}
    missing = required.difference(options.columns)
    if missing:
        raise ValueError(f"option chain is missing columns: {sorted(missing)}")

    out = options.copy()
    implied = np.empty(len(out), dtype=float)
    converged = np.empty(len(out), dtype=bool)
    for i, row in enumerate(out.itertuples(index=False)):
        expiry = str(row.expiry)
        if expiry not in forwards:
            implied[i] = np.nan
            converged[i] = False
            continue
        forward = forwards[expiry]
        result = implied_vol(
            market_price=float(getattr(row, price_col)),
            spot=spot,
            strike=float(row.strike),
            maturity=float(forward.maturity),
            rate=float(forward.risk_free_rate),
            option_type=row.option_type,
            dividend_yield=float(forward.implied_dividend_yield),
        )
        implied[i] = result.implied_vol
        converged[i] = result.converged
    out["implied_vol"] = implied
    out["iv_converged"] = converged
    return out
