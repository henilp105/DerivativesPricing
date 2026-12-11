"""Monte Carlo pricers under geometric Brownian motion.

Antithetic standard errors are computed on the M independent pair averages,
not on the 2M correlated draws. Control variates, arithmetic Asians, and
barrier options are included because that is where simulation earns its keep.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.special import ndtr

from derivatives_pricing_engine.pricing.bsm import bsm_price

OptionType = Literal["call", "put"]
BarrierType = Literal["down-and-out", "up-and-out"]


@dataclass(frozen=True)
class MonteCarloResult:
    price: float
    std_error: float
    ci_95: tuple[float, float]
    variance_reduction_factor: float | None = None
    beta: float | None = None


def _validate_common(
    spot: float,
    strike: float,
    maturity: float,
    volatility: float,
    paths: int,
    option_type: str,
) -> str:
    if spot <= 0 or strike <= 0:
        raise ValueError("spot and strike must be strictly positive")
    if maturity <= 0:
        raise ValueError("maturity must be strictly positive")
    if volatility <= 0:
        raise ValueError("volatility must be strictly positive")
    if paths < 1_000:
        raise ValueError("paths must be >= 1000 for stable estimates")
    kind = option_type.lower()
    if kind not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'")
    return kind


def _payoff(terminal: np.ndarray, strike: float, option_type: str) -> np.ndarray:
    if option_type == "call":
        return np.maximum(terminal - strike, 0.0)
    return np.maximum(strike - terminal, 0.0)


def _ci(price: float, std_error: float) -> tuple[float, float]:
    half = 1.96 * std_error
    return price - half, price + half


def antithetic_pair_estimate(positive: np.ndarray, negative: np.ndarray) -> tuple[float, float]:
    """Unbiased mean and standard error of antithetic pair averages.

    ``positive`` and ``negative`` are paired draws. The estimator averages
    ``0.5 * (Y+ + Y-)`` and divides the sample standard deviation by sqrt(M),
    where M is the number of pairs.
    """
    if positive.shape != negative.shape:
        raise ValueError("antithetic samples must be paired")
    if positive.size < 2:
        raise ValueError("at least two antithetic pairs are required")
    pair = 0.5 * (positive + negative)
    price = float(np.mean(pair))
    std_error = float(np.std(pair, ddof=1) / math.sqrt(pair.size))
    return price, std_error


def _control_variate(
    target: np.ndarray,
    control: np.ndarray,
    control_mean: float,
) -> tuple[np.ndarray, float, float]:
    centered = control - control_mean
    var_control = float(np.var(centered, ddof=1))
    if var_control < 1e-18:
        beta = 0.0
    else:
        beta = float(np.cov(target, control, ddof=1)[0, 1] / var_control)
    adjusted = target - beta * (control - control_mean)
    var_target = float(np.var(target, ddof=1))
    var_adjusted = float(np.var(adjusted, ddof=1))
    if var_adjusted <= 0.0:
        vrf = float("inf")
    else:
        vrf = var_target / var_adjusted
    return adjusted, beta, vrf


def _result_from_samples(
    samples: np.ndarray,
    control: np.ndarray | None = None,
    control_mean: float | None = None,
) -> MonteCarloResult:
    beta: float | None = None
    vrf: float | None = None
    values = samples
    if control is not None:
        if control_mean is None:
            raise ValueError("control_mean is required when a control variate is supplied")
        values, beta, vrf = _control_variate(samples, control, control_mean)
    price = float(np.mean(values))
    std_error = float(np.std(values, ddof=1) / math.sqrt(values.size))
    return MonteCarloResult(
        price=price,
        std_error=std_error,
        ci_95=_ci(price, std_error),
        variance_reduction_factor=vrf,
        beta=beta,
    )


def _terminal_normals(paths: int, antithetic: bool, rng: np.random.Generator) -> np.ndarray:
    if not antithetic:
        return rng.standard_normal(paths)
    half = paths // 2
    z_half = rng.standard_normal(half)
    return np.concatenate([z_half, -z_half])


def monte_carlo_estimate(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option_type: OptionType,
    paths: int = 100_000,
    dividend_yield: float = 0.0,
    antithetic: bool = True,
    control_variate: bool = False,
    seed: int | None = 42,
) -> MonteCarloResult:
    """European price, pair-correct standard error, and optional BSM control variate.

    The control is the discounted terminal spot, whose mean is ``S exp(-qT)``.
    """
    kind = _validate_common(spot, strike, maturity, volatility, paths, option_type)
    rng = np.random.default_rng(seed)
    z = _terminal_normals(paths, antithetic, rng)
    drift = (rate - dividend_yield - 0.5 * volatility * volatility) * maturity
    terminal = spot * np.exp(drift + volatility * math.sqrt(maturity) * z)
    discount = math.exp(-rate * maturity)
    discounted = discount * _payoff(terminal, strike, kind)

    if antithetic:
        half = z.size // 2
        y_pos = discounted[:half]
        y_neg = discounted[half:]
        if not control_variate:
            price, std_error = antithetic_pair_estimate(y_pos, y_neg)
            return MonteCarloResult(price=price, std_error=std_error, ci_95=_ci(price, std_error))
        x_pos = discount * terminal[:half]
        x_neg = discount * terminal[half:]
        y_pair = 0.5 * (y_pos + y_neg)
        x_pair = 0.5 * (x_pos + x_neg)
        return _result_from_samples(y_pair, x_pair, spot * math.exp(-dividend_yield * maturity))

    if control_variate:
        return _result_from_samples(
            discounted,
            discount * terminal,
            spot * math.exp(-dividend_yield * maturity),
        )
    return _result_from_samples(discounted)


def monte_carlo_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option_type: OptionType,
    paths: int = 100_000,
    dividend_yield: float = 0.0,
    antithetic: bool = True,
    seed: int | None = 42,
    control_variate: bool = False,
) -> tuple[float, tuple[float, float]]:
    """European Monte Carlo price and 95% confidence interval.

    With ``antithetic=True`` the interval uses the standard error of the M
    pair averages. ``control_variate=True`` subtracts a multiple of the
    discounted terminal spot.
    """
    estimate = monte_carlo_estimate(
        spot=spot,
        strike=strike,
        maturity=maturity,
        rate=rate,
        volatility=volatility,
        option_type=option_type,
        paths=paths,
        dividend_yield=dividend_yield,
        antithetic=antithetic,
        control_variate=control_variate,
        seed=seed,
    )
    return estimate.price, estimate.ci_95


def monte_carlo_control_variate(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option_type: OptionType,
    paths: int = 50_000,
    dividend_yield: float = 0.0,
    seed: int | None = 42,
) -> MonteCarloResult:
    """Antithetic European price with a BSM terminal-spot control variate."""
    return monte_carlo_estimate(
        spot=spot,
        strike=strike,
        maturity=maturity,
        rate=rate,
        volatility=volatility,
        option_type=option_type,
        paths=paths,
        dividend_yield=dividend_yield,
        antithetic=True,
        control_variate=True,
        seed=seed,
    )


def geometric_asian_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option_type: OptionType,
    steps: int = 52,
    dividend_yield: float = 0.0,
) -> float:
    """Kemna-Vorst closed form for a geometric-average price Asian.

    The average uses the ``steps`` monitoring dates ``i * T / steps``,
    ``i = 1, ..., steps``. The fixings are equally spaced and include expiry.
    """
    kind = _validate_common(spot, strike, maturity, volatility, 1_000, option_type)
    if steps < 1:
        raise ValueError("steps must be >= 1")

    n = steps
    mean_log = math.log(spot) + (rate - dividend_yield - 0.5 * volatility * volatility) * maturity * (
        n + 1
    ) / (2.0 * n)
    var_log = volatility * volatility * maturity * (n + 1) * (2 * n + 1) / (6.0 * n * n)
    sigma_g = math.sqrt(var_log)
    expected_g = math.exp(mean_log + 0.5 * var_log)
    d2 = (mean_log - math.log(strike)) / sigma_g
    d1 = d2 + sigma_g
    discount = math.exp(-rate * maturity)
    if kind == "call":
        return float(discount * (expected_g * ndtr(d1) - strike * ndtr(d2)))
    return float(discount * (strike * ndtr(-d2) - expected_g * ndtr(-d1)))


def _simulate_paths(
    spot: float,
    maturity: float,
    rate: float,
    volatility: float,
    dividend_yield: float,
    steps: int,
    paths: int,
    antithetic: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return a ``(steps, n_paths)`` spot grid. Row ``i`` is the fixing at step ``i + 1``."""
    dt = maturity / steps
    n_draws = paths // 2 if antithetic else paths
    z = rng.standard_normal((steps, n_draws))
    if antithetic:
        z = np.concatenate([z, -z], axis=1)
    drift = (rate - dividend_yield - 0.5 * volatility * volatility) * dt
    diffusion = volatility * math.sqrt(dt) * z
    log_paths = np.log(spot) + np.cumsum(drift + diffusion, axis=0)
    return np.exp(log_paths)


def arithmetic_asian_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option_type: OptionType,
    steps: int = 52,
    paths: int = 40_000,
    dividend_yield: float = 0.0,
    seed: int | None = 42,
) -> MonteCarloResult:
    """Arithmetic-average Asian with a geometric-Asian control variate."""
    kind = _validate_common(spot, strike, maturity, volatility, paths, option_type)
    if steps < 2:
        raise ValueError("steps must be >= 2")
    rng = np.random.default_rng(seed)
    grid = _simulate_paths(
        spot, maturity, rate, volatility, dividend_yield, steps, paths, True, rng
    )
    half = grid.shape[1] // 2
    arithmetic = np.mean(grid, axis=0)
    geometric = np.exp(np.mean(np.log(grid), axis=0))
    discount = math.exp(-rate * maturity)
    y = discount * _payoff(arithmetic, strike, kind)
    x = discount * _payoff(geometric, strike, kind)
    control_mean = geometric_asian_price(
        spot, strike, maturity, rate, volatility, kind, steps, dividend_yield
    )
    y_pair = 0.5 * (y[:half] + y[half:])
    x_pair = 0.5 * (x[:half] + x[half:])
    return _result_from_samples(y_pair, x_pair, control_mean)


def down_and_out_call_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    barrier: float,
    dividend_yield: float = 0.0,
) -> float:
    """Continuous down-and-out European call for ``barrier <= strike`` and ``barrier < spot``.

    The option is already knocked out when ``spot <= barrier``.
    """
    if barrier <= 0:
        raise ValueError("barrier must be strictly positive")
    if spot <= barrier:
        return 0.0
    if barrier > strike:
        raise ValueError("closed-form down-and-out call requires barrier <= strike")

    vanilla = float(bsm_price(spot, strike, maturity, rate, volatility, "call", dividend_yield))
    lam = (rate - dividend_yield + 0.5 * volatility * volatility) / (volatility * volatility)
    sqrt_t = math.sqrt(maturity)
    vol_sqrt = volatility * sqrt_t
    y = math.log(barrier * barrier / (spot * strike)) / vol_sqrt + lam * vol_sqrt
    power = (barrier / spot) ** (2.0 * lam)
    power_put = (barrier / spot) ** (2.0 * lam - 2.0)
    discount_q = math.exp(-dividend_yield * maturity)
    discount_r = math.exp(-rate * maturity)
    down_in = spot * discount_q * power * ndtr(y) - strike * discount_r * power_put * ndtr(y - vol_sqrt)
    return float(vanilla - down_in)


def barrier_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option_type: OptionType,
    barrier: float,
    barrier_type: BarrierType = "down-and-out",
    steps: int = 126,
    paths: int = 40_000,
    dividend_yield: float = 0.0,
    seed: int | None = 42,
) -> MonteCarloResult:
    """Discrete-monitoring knock-out barrier price with antithetic pairs."""
    kind = _validate_common(spot, strike, maturity, volatility, paths, option_type)
    if barrier <= 0:
        raise ValueError("barrier must be strictly positive")
    if steps < 2:
        raise ValueError("steps must be >= 2")
    style = barrier_type.lower()
    if style not in {"down-and-out", "up-and-out"}:
        raise ValueError("barrier_type must be 'down-and-out' or 'up-and-out'")

    rng = np.random.default_rng(seed)
    grid = _simulate_paths(
        spot, maturity, rate, volatility, dividend_yield, steps, paths, True, rng
    )
    if style == "down-and-out":
        alive = np.all(grid > barrier, axis=0)
    else:
        alive = np.all(grid < barrier, axis=0)
    discount = math.exp(-rate * maturity)
    payoffs = discount * _payoff(grid[-1], strike, kind) * alive
    half = payoffs.size // 2
    price, std_error = antithetic_pair_estimate(payoffs[:half], payoffs[half:])
    return MonteCarloResult(price=price, std_error=std_error, ci_95=_ci(price, std_error))
