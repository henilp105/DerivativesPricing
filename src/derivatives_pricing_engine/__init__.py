"""Derivatives pricing engine package.

A quant-grade Python library for pricing and risk analytics of European
options. Implements Black-Scholes-Merton, binomial tree, Monte Carlo
simulation, implied volatility solvers, GARCH forecasting, and numerical
Greeks computation.
"""

from derivatives_pricing_engine.pricing.bsm import bsm_price, bsm_greeks
from derivatives_pricing_engine.pricing.binomial import crr_binomial_price
from derivatives_pricing_engine.pricing.monte_carlo import monte_carlo_price

__all__ = [
    "bsm_price",
    "bsm_greeks",
    "crr_binomial_price",
    "monte_carlo_price",
]
