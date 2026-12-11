"""Hagan SABR implied volatility and smile calibration.

Beta is held fixed (0.5 by default) so alpha is identified. The expansion is
the 2002 lognormal Black volatility approximation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from derivatives_pricing_engine.calibration.objectives import weighted_rmse


@dataclass(frozen=True)
class SABRParams:
    alpha: float
    beta: float
    rho: float
    nu: float
    rmse: float


def sabr_implied_vol(
    forward: float,
    strike: np.ndarray | float,
    maturity: float,
    alpha: float,
    beta: float,
    rho: float,
    nu: float,
) -> np.ndarray:
    """Black implied volatility from the Hagan SABR expansion."""
    if forward <= 0.0 or maturity <= 0.0 or alpha <= 0.0 or nu < 0.0:
        raise ValueError("forward, maturity, and alpha must be positive")
    if not 0.0 <= beta <= 1.0:
        raise ValueError("beta must lie in [0, 1]")
    if abs(rho) >= 1.0:
        raise ValueError("rho must lie in (-1, 1)")

    strike_a = np.asarray(strike, dtype=float)
    if np.any(strike_a <= 0.0):
        raise ValueError("strike must be strictly positive")
    one_minus_beta = 1.0 - beta
    fk = forward * strike_a
    fk_beta = fk ** (one_minus_beta / 2.0)
    log_fk = np.log(forward / strike_a)
    z = (nu / alpha) * fk_beta * log_fk
    disc = np.sqrt(np.maximum(1.0 - 2.0 * rho * z + z * z, 0.0))
    x_z = np.log(np.maximum(disc + z - rho, 1e-16) / (1.0 - rho))
    z_over_x = np.ones_like(z)
    np.divide(z, x_z, out=z_over_x, where=np.abs(z) >= 1e-8)

    pref_denom = fk_beta * (
        1.0
        + one_minus_beta**2 / 24.0 * log_fk**2
        + one_minus_beta**4 / 1920.0 * log_fk**4
    )
    pref = alpha / pref_denom
    correction = 1.0 + (
        one_minus_beta**2 / 24.0 * alpha**2 / fk**one_minus_beta
        + 0.25 * rho * beta * nu * alpha / fk_beta
        + (2.0 - 3.0 * rho**2) / 24.0 * nu**2
    ) * maturity
    vol = pref * z_over_x * correction
    if np.ndim(strike) == 0:
        return vol.reshape(())
    return vol


def fit_sabr(
    forward: float,
    strike: np.ndarray,
    maturity: float,
    implied_vol: np.ndarray,
    beta: float = 0.5,
    weights: np.ndarray | None = None,
) -> SABRParams:
    """Calibrate alpha, rho, and nu to a single smile. Beta stays fixed."""
    strikes = np.asarray(strike, dtype=float)
    market = np.asarray(implied_vol, dtype=float)
    if strikes.shape != market.shape:
        raise ValueError("strike and implied_vol must have the same shape")
    if strikes.size < 4:
        raise ValueError("at least four strikes are required to fit SABR")
    if weights is None:
        weight = np.ones_like(market)
    else:
        weight = np.asarray(weights, dtype=float)
    scale = np.sqrt(np.maximum(weight, 0.0))
    atm = float(market[np.argmin(np.abs(np.log(strikes / forward)))])
    alpha0 = max(atm * forward ** (1.0 - beta), 1e-3)

    def residuals(theta: np.ndarray) -> np.ndarray:
        alpha = np.exp(theta[0])
        rho = float(np.clip(np.tanh(theta[1]), -0.999, 0.999))
        nu = np.exp(theta[2])
        model = sabr_implied_vol(forward, strikes, maturity, float(alpha), beta, rho, float(nu))
        return scale * (model - market)

    start = np.array([np.log(alpha0), np.arctanh(-0.3), np.log(0.4)])
    fitted = least_squares(residuals, start, method="trf", max_nfev=300)
    alpha = float(np.exp(fitted.x[0]))
    rho = float(np.clip(np.tanh(fitted.x[1]), -0.999, 0.999))
    nu = float(np.exp(fitted.x[2]))
    model = sabr_implied_vol(forward, strikes, maturity, alpha, beta, rho, nu)
    return SABRParams(
        alpha=alpha,
        beta=beta,
        rho=rho,
        nu=nu,
        rmse=weighted_rmse(market, np.asarray(model, dtype=float), weight),
    )
