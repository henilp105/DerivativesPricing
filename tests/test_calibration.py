import numpy as np

from derivatives_pricing_engine.calibration import (
    calendar_spread_arbitrage,
    fit_sabr,
    fit_svi,
    sabr_implied_vol,
    svi_butterfly_g,
    svi_total_variance,
)


def test_svi_exact_smile_recovery_and_arbitrage_checks() -> None:
    params = (0.04, 0.1, -0.4, 0.0, 0.2)
    k = np.linspace(-0.4, 0.4, 25)
    total_variance = svi_total_variance(k, *params)
    fitted = fit_svi(k, total_variance)
    recovered = svi_total_variance(k, fitted.a, fitted.b, fitted.rho, fitted.m, fitted.sigma)
    assert fitted.rmse < 1e-8
    assert np.max(np.abs(recovered - total_variance)) < 1e-8
    assert np.min(svi_butterfly_g(k, *params)) > -1e-8
    assert fitted.min_butterfly_g > -1e-6
    assert calendar_spread_arbitrage(total_variance, total_variance + 0.01) is False
    assert calendar_spread_arbitrage(total_variance, total_variance - 0.01) is True


def test_sabr_smile_calibration_accuracy() -> None:
    forward = 100.0
    maturity = 1.0
    beta = 0.5
    alpha = 0.25
    rho = -0.35
    nu = 0.45
    strikes = np.linspace(70.0, 130.0, 13)
    market = sabr_implied_vol(forward, strikes, maturity, alpha, beta, rho, nu)
    fitted = fit_sabr(forward, strikes, maturity, np.asarray(market, dtype=float), beta=beta)
    model = sabr_implied_vol(forward, strikes, maturity, fitted.alpha, beta, fitted.rho, fitted.nu)
    assert fitted.rmse < 1e-4
    assert np.max(np.abs(model - market)) < 5e-4


def test_sabr_atm_limit_matches_the_expansion() -> None:
    forward = 100.0
    maturity = 0.5
    alpha = 0.2
    beta = 1.0
    rho = -0.2
    nu = 0.5
    atm = float(sabr_implied_vol(forward, forward, maturity, alpha, beta, rho, nu))
    correction = (
        (rho * beta * nu * alpha) / 4.0 + (2.0 - 3.0 * rho * rho) / 24.0 * nu * nu
    ) * maturity
    expected = alpha * (1.0 + correction)
    assert abs(atm - expected) < 1e-10
