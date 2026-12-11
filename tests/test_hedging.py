import numpy as np

from derivatives_pricing_engine.backtest import delta_hedge_short_option
from derivatives_pricing_engine.pricing import bsm_price


def test_flat_spot_hedge_earns_the_option_decay() -> None:
    spot = 100.0
    strike = 100.0
    steps = 15
    maturity = steps / 252.0
    volatility = 0.2
    spots = np.full(steps + 1, spot)
    result = delta_hedge_short_option(
        spots,
        strike=strike,
        maturity=maturity,
        rate=0.0,
        volatility=volatility,
        option_type="call",
        dividend_yield=0.0,
        transaction_cost_bps=0.0,
    )
    premium = float(bsm_price(spot, strike, maturity, 0.0, volatility, "call", 0.0))
    payoff = 0.0
    assert abs(result.total_pnl - (premium - payoff)) < 1e-8
    assert abs(result.gamma_pnl) < 1e-12
    identity = (
        result.gamma_pnl
        + result.theta_pnl
        + result.carry_pnl
        - result.transaction_cost
        + result.residual_pnl
    )
    assert abs(identity - result.total_pnl) < 1e-8


def test_transaction_costs_reduce_hedge_pnl() -> None:
    rng = np.random.default_rng(1)
    spots = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, 21)))
    kwargs = dict(
        strike=100.0,
        maturity=20 / 252.0,
        rate=0.03,
        volatility=0.2,
        option_type="put",
        dividend_yield=0.01,
    )
    free = delta_hedge_short_option(spots, transaction_cost_bps=0.0, **kwargs)
    costly = delta_hedge_short_option(spots, transaction_cost_bps=5.0, **kwargs)
    assert costly.transaction_cost > 0.0
    assert costly.total_pnl < free.total_pnl
    identity = (
        costly.gamma_pnl
        + costly.theta_pnl
        + costly.carry_pnl
        - costly.transaction_cost
        + costly.residual_pnl
    )
    assert abs(identity - costly.total_pnl) < 1e-8
