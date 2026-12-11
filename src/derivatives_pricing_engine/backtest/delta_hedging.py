"""Discrete delta hedge of a short European option, with PnL attribution.

The hedge is rebalanced on the supplied spot path. Cumulative profit is split
into gamma, theta, financing and dividend carry, transaction costs, and a
residual that collects higher-order and discretization error.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from derivatives_pricing_engine.pricing.bsm import bsm_greeks, bsm_price


@dataclass(frozen=True)
class DeltaHedgeResult:
    total_pnl: float
    gamma_pnl: float
    theta_pnl: float
    carry_pnl: float
    transaction_cost: float
    residual_pnl: float
    pnl_path: pd.DataFrame


def _intrinsic(spot: float, strike: float, option_type: str) -> float:
    if option_type == "call":
        return max(spot - strike, 0.0)
    return max(strike - spot, 0.0)


def delta_hedge_short_option(
    spots: np.ndarray | pd.Series,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option_type: str = "call",
    dividend_yield: float = 0.0,
    transaction_cost_bps: float = 0.0,
) -> DeltaHedgeResult:
    """Replicate a short option by holding ``+delta`` shares and a cash account.

    ``spots`` has one observation per rebalance, including inception. Time to
    expiry is divided evenly across the gaps, so the option is settled on the
    last spot. Theta is the long-option calendar theta; the short book records
    ``-theta * dt``. Gamma PnL is ``-0.5 * Gamma * dS^2``.
    """
    path = np.asarray(spots, dtype=float)
    if path.ndim != 1 or path.size < 2:
        raise ValueError("spots must contain at least two observations")
    if np.any(path <= 0.0) or not np.all(np.isfinite(path)):
        raise ValueError("spots must be finite and strictly positive")
    kind = option_type.lower()
    if kind not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'")
    if maturity <= 0.0 or volatility <= 0.0:
        raise ValueError("maturity and volatility must be strictly positive")
    if transaction_cost_bps < 0.0:
        raise ValueError("transaction_cost_bps cannot be negative")

    steps = path.size - 1
    dt = maturity / steps
    cost = transaction_cost_bps / 10_000.0

    def mark(spot: float, time_left: float) -> tuple[float, float, float, float]:
        if time_left <= 1e-12:
            payoff = _intrinsic(spot, strike, kind)
            return payoff, 0.0, 0.0, 0.0
        value = float(bsm_price(spot, strike, time_left, rate, volatility, kind, dividend_yield))
        greeks = bsm_greeks(spot, strike, time_left, rate, volatility, kind, dividend_yield)
        return value, greeks.delta, greeks.gamma, greeks.theta

    value0, delta0, _, _ = mark(float(path[0]), maturity)
    shares = delta0
    open_cost = cost * abs(shares) * float(path[0])
    cash = value0 - shares * float(path[0]) - open_cost
    equity = cash + shares * float(path[0]) - value0

    gamma_sum = 0.0
    theta_sum = 0.0
    carry_sum = 0.0
    cost_sum = open_cost
    residual_sum = 0.0
    rows: list[dict[str, float]] = [
        {
            "step": 0.0,
            "spot": float(path[0]),
            "equity": equity,
            "gamma_pnl": 0.0,
            "theta_pnl": 0.0,
            "carry_pnl": 0.0,
            "transaction_cost": open_cost,
            "residual_pnl": 0.0,
        }
    ]

    for step in range(steps):
        spot = float(path[step])
        spot_next = float(path[step + 1])
        time_left = maturity - step * dt
        _value, _delta, gamma, theta = mark(spot, time_left)
        cash_before = cash
        cash = cash * np.exp(rate * dt) + shares * spot * (np.exp(dividend_yield * dt) - 1.0)
        carry = cash - cash_before
        time_next = time_left - dt
        if time_next <= 1e-10:
            option_next = _intrinsic(spot_next, strike, kind)
            trade_cost = cost * abs(shares) * spot_next
            cash = cash + shares * spot_next - trade_cost - option_next
            shares = 0.0
        else:
            _value_next, delta_next, _, _ = mark(spot_next, time_next)
            option_next = _value_next
            trade = delta_next - shares
            trade_cost = cost * abs(trade) * spot_next
            cash = cash - trade * spot_next - trade_cost
            shares = delta_next
        equity_next = cash + shares * spot_next - option_next
        gamma_pnl = -0.5 * gamma * (spot_next - spot) ** 2
        theta_pnl = -theta * dt
        increment = equity_next - equity
        residual = increment - gamma_pnl - theta_pnl - carry + trade_cost
        gamma_sum += gamma_pnl
        theta_sum += theta_pnl
        carry_sum += carry
        cost_sum += trade_cost
        residual_sum += residual
        equity = equity_next
        rows.append(
            {
                "step": float(step + 1),
                "spot": spot_next,
                "equity": equity,
                "gamma_pnl": gamma_sum,
                "theta_pnl": theta_sum,
                "carry_pnl": carry_sum,
                "transaction_cost": cost_sum,
                "residual_pnl": residual_sum,
            }
        )

    return DeltaHedgeResult(
        total_pnl=float(equity),
        gamma_pnl=float(gamma_sum),
        theta_pnl=float(theta_sum),
        carry_pnl=float(carry_sum),
        transaction_cost=float(cost_sum),
        residual_pnl=float(residual_sum),
        pnl_path=pd.DataFrame(rows),
    )
