"""Gatheral raw SVI and Durrleman butterfly diagnostics.

Total implied variance in log-forward moneyness is

``w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + sigma^2))``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from derivatives_pricing_engine.calibration.objectives import weighted_rmse


@dataclass(frozen=True)
class SVIParams:
    a: float
    b: float
    rho: float
    m: float
    sigma: float
    rmse: float
    min_butterfly_g: float


def svi_total_variance(
    k: np.ndarray,
    a: float,
    b: float,
    rho: float,
    m: float,
    sigma: float,
) -> np.ndarray:
    diff = np.asarray(k, dtype=float) - m
    return a + b * (rho * diff + np.sqrt(diff * diff + sigma * sigma))


def svi_butterfly_g(
    k: np.ndarray,
    a: float,
    b: float,
    rho: float,
    m: float,
    sigma: float,
) -> np.ndarray:
    """Durrleman ``g(k)``. A negative value is butterfly arbitrage."""
    moneyness = np.asarray(k, dtype=float)
    diff = moneyness - m
    sqrt_term = np.sqrt(diff * diff + sigma * sigma)
    total_var = np.maximum(svi_total_variance(moneyness, a, b, rho, m, sigma), 1e-12)
    first = b * (rho + diff / sqrt_term)
    second = b * (sigma * sigma) / (sqrt_term**3)
    return (1.0 - moneyness * first / (2.0 * total_var)) ** 2 - (first**2) * (
        1.0 / total_var + 0.25
    ) / 4.0 + 0.5 * second


def calendar_spread_arbitrage(near_variance: np.ndarray, far_variance: np.ndarray, tol: float = 1e-8) -> bool:
    """True when total variance falls as maturity increases."""
    near = np.asarray(near_variance, dtype=float)
    far = np.asarray(far_variance, dtype=float)
    if near.shape != far.shape:
        raise ValueError("variance slices must have the same shape")
    return bool(np.any(far + tol < near))


def _unpack(theta: np.ndarray) -> tuple[float, float, float, float, float]:
    a = float(theta[0])
    b = float(np.exp(theta[1]))
    rho = float(np.clip(np.tanh(theta[2]), -0.999, 0.999))
    m = float(theta[3])
    sigma = float(np.exp(theta[4]))
    return a, b, rho, m, sigma


def fit_svi(
    k: np.ndarray,
    total_variance: np.ndarray,
    weights: np.ndarray | None = None,
) -> SVIParams:
    """Calibrate raw SVI by weighted least squares on total variance."""
    moneyness = np.asarray(k, dtype=float)
    target = np.asarray(total_variance, dtype=float)
    if moneyness.shape != target.shape:
        raise ValueError("k and total_variance must have the same shape")
    if moneyness.size < 5:
        raise ValueError("at least five strikes are required to fit SVI")
    if weights is None:
        weight = np.ones_like(target)
    else:
        weight = np.asarray(weights, dtype=float)
        if weight.shape != target.shape:
            raise ValueError("weights must have the same shape as total_variance")
    scale = np.sqrt(np.maximum(weight, 0.0))

    def residuals(theta: np.ndarray) -> np.ndarray:
        a, b, rho, m, sigma = _unpack(theta)
        model = svi_total_variance(moneyness, a, b, rho, m, sigma)
        floor = a + b * sigma * np.sqrt(max(1.0 - rho * rho, 0.0))
        penalty = np.array([10.0 * max(-floor, 0.0) + 10.0 * max(-b, 0.0)])
        return np.concatenate([scale * (model - target), penalty])

    starts = (
        np.array([0.04, np.log(0.15), np.arctanh(-0.25), 0.0, np.log(0.20)]),
        np.array([float(np.min(target)) * 0.5, np.log(0.4), np.arctanh(-0.4), 0.0, np.log(0.30)]),
        np.array([0.01, np.log(0.05), 0.0, 0.05, np.log(0.15)]),
    )
    best_theta: np.ndarray | None = None
    best_cost = np.inf
    for start in starts:
        fitted = least_squares(residuals, start, method="trf", max_nfev=400)
        if fitted.cost < best_cost:
            best_cost = float(fitted.cost)
            best_theta = fitted.x
    if best_theta is None:
        raise RuntimeError("SVI calibration did not return a parameter vector")

    a, b, rho, m, sigma = _unpack(best_theta)
    model = svi_total_variance(moneyness, a, b, rho, m, sigma)
    grid = np.linspace(float(np.min(moneyness)) - 0.05, float(np.max(moneyness)) + 0.05, 81)
    min_g = float(np.min(svi_butterfly_g(grid, a, b, rho, m, sigma)))
    return SVIParams(
        a=a,
        b=b,
        rho=rho,
        m=m,
        sigma=sigma,
        rmse=weighted_rmse(target, model, weight),
        min_butterfly_g=min_g,
    )
