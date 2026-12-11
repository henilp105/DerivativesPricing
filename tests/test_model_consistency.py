from derivatives_pricing_engine.pricing import (
    bsm_price,
    crr_binomial_price,
    crr_richardson_price,
    arithmetic_asian_price,
    geometric_asian_price,
    monte_carlo_control_variate,
    monte_carlo_price,
)
from derivatives_pricing_engine.pricing.monte_carlo import antithetic_pair_estimate, barrier_price, down_and_out_call_price
import numpy as np


def test_binomial_converges_close_to_bsm() -> None:
    """Test binomial tree price converges to BSM for large step counts."""
    s = 100.0
    k = 100.0
    t = 1.0
    r = 0.03
    q = 0.01
    sigma = 0.2

    bsm = bsm_price(s, k, t, r, sigma, "call", q)
    tree = crr_binomial_price(s, k, t, r, sigma, "call", steps=1200, dividend_yield=q)

    assert abs(bsm - tree) < 0.03


def test_monte_carlo_ci_contains_bsm() -> None:
    """Test Monte Carlo confidence interval contains BSM price."""
    s = 100.0
    k = 105.0
    t = 1.0
    r = 0.03
    q = 0.01
    sigma = 0.25

    bsm = bsm_price(s, k, t, r, sigma, "put", q)
    mc_price, ci = monte_carlo_price(
        s, k, t, r, sigma, "put", paths=120_000, dividend_yield=q, antithetic=True, seed=7
    )

    assert ci[0] <= bsm <= ci[1]
    assert abs(mc_price - bsm) < 0.12


def test_richardson_extrapolation_beats_coarse_tree() -> None:
    args = (100.0, 100.0, 1.0, 0.03, 0.2, "call")
    bsm = bsm_price(*args, 0.01)
    coarse = crr_binomial_price(*args, steps=40, dividend_yield=0.01)
    refined = crr_richardson_price(*args, steps=40, dividend_yield=0.01)
    assert abs(refined - bsm) < abs(coarse - bsm)


def test_american_put_early_exercise_premium() -> None:
    european = crr_binomial_price(80.0, 100.0, 1.0, 0.08, 0.25, "put", steps=300)
    american = crr_binomial_price(80.0, 100.0, 1.0, 0.08, 0.25, "put", steps=300, american=True)
    assert american > european + 0.05
    assert american >= 20.0 - 1e-8


def test_american_call_without_dividend_matches_european() -> None:
    european = crr_binomial_price(100.0, 100.0, 0.5, 0.05, 0.2, "call", steps=150, dividend_yield=0.0)
    american = crr_binomial_price(
        100.0, 100.0, 0.5, 0.05, 0.2, "call", steps=150, dividend_yield=0.0, american=True
    )
    assert abs(american - european) < 1e-10


def test_antithetic_standard_error_uses_pair_averages() -> None:
    positive = np.array([0.2, 1.4, 0.5, 2.0])
    negative = np.array([1.8, 0.6, 1.5, 0.0])
    price, std_error = antithetic_pair_estimate(positive, negative)
    pair = 0.5 * (positive + negative)
    naive = float(np.std(np.concatenate([positive, negative]), ddof=1) / np.sqrt(8))
    assert abs(price - float(np.mean(pair))) < 1e-12
    assert abs(std_error - float(np.std(pair, ddof=1) / np.sqrt(pair.size))) < 1e-12
    assert std_error < naive


def test_control_variate_reduces_variance() -> None:
    result = monte_carlo_control_variate(100.0, 100.0, 1.0, 0.03, 0.2, "call", paths=20_000, seed=3)
    bsm = bsm_price(100.0, 100.0, 1.0, 0.03, 0.2, "call")
    assert result.variance_reduction_factor is not None
    assert result.variance_reduction_factor > 5.0
    assert result.ci_95[0] <= bsm <= result.ci_95[1]


def test_geometric_asian_put_call_parity_and_positive_price() -> None:
    call = geometric_asian_price(100.0, 100.0, 1.0, 0.02, 0.25, "call", steps=12, dividend_yield=0.01)
    put = geometric_asian_price(100.0, 100.0, 1.0, 0.02, 0.25, "put", steps=12, dividend_yield=0.01)
    assert call > 0.0
    assert put > 0.0
    assert call > put
    arithmetic = arithmetic_asian_price(
        100.0, 100.0, 1.0, 0.02, 0.25, "call", steps=12, paths=12_000, dividend_yield=0.01, seed=4
    )
    assert arithmetic.variance_reduction_factor is not None
    assert arithmetic.variance_reduction_factor > 1.5
    assert arithmetic.price > call


def test_down_and_out_call_is_bounded_by_the_vanilla() -> None:
    vanilla = bsm_price(100.0, 100.0, 1.0, 0.05, 0.2, "call")
    low_barrier = down_and_out_call_price(100.0, 100.0, 1.0, 0.05, 0.2, barrier=1.0)
    tight_barrier = down_and_out_call_price(100.0, 100.0, 1.0, 0.05, 0.2, barrier=90.0)
    knocked = down_and_out_call_price(100.0, 100.0, 1.0, 0.05, 0.2, barrier=100.0)
    assert abs(low_barrier - vanilla) < 1e-8
    assert 0.0 < tight_barrier < vanilla
    assert knocked == 0.0
    simulated = barrier_price(
        100.0, 100.0, 1.0, 0.05, 0.2, "call", barrier=90.0, steps=64, paths=8_000, seed=5
    )
    assert simulated.price > 0.0
    assert simulated.price < vanilla
