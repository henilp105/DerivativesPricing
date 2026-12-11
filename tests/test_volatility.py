import numpy as np
import pandas as pd

from derivatives_pricing_engine.volatility import (
    compare_garch_models,
    forecast_variance_term_structure,
    forecast_volatility,
    gjr_next_variance,
    realized_volatility,
)


def test_gjr_leverage_raises_variance_after_a_negative_shock() -> None:
    omega, alpha, gamma, beta = 0.01, 0.05, 0.08, 0.90
    variance = 0.04
    shock = 0.02
    down = gjr_next_variance(-shock, variance, omega, alpha, gamma, beta)
    up = gjr_next_variance(shock, variance, omega, alpha, gamma, beta)
    assert down > up
    assert abs(down - up - gamma * shock * shock) < 1e-12


def test_garch_and_gjr_forecasts_are_positive() -> None:
    rng = np.random.default_rng(7)
    returns = pd.Series(rng.normal(0.0, 0.01, 400))
    symmetric = forecast_volatility(returns, horizon_days=5)
    assert symmetric.daily_vol > 0.0
    assert symmetric.annualized_vol > symmetric.daily_vol
    comparison = compare_garch_models(returns)
    assert set(comparison["model"]) == {"GARCH(1,1)", "GJR-GARCH(1,1,1)"}
    assert np.isfinite(comparison["aic"]).all()
    term = forecast_variance_term_structure(returns, horizon_days=10, asymmetric=True)
    assert len(term) == 10
    assert (term["annualized_vol"] > 0.0).all()


def test_parkinson_and_yang_zhang_on_a_constant_range() -> None:
    n = 40
    frame = pd.DataFrame(
        {
            "Open": np.full(n, 100.0),
            "High": np.full(n, 110.0),
            "Low": np.full(n, 90.0),
            "Close": np.full(n, 100.0),
        }
    )
    estimates = realized_volatility(frame)
    log_hl = np.log(110.0 / 90.0)
    expected = np.sqrt(log_hl**2 / (4.0 * np.log(2.0)) * 252.0)
    assert abs(estimates.parkinson - expected) < 1e-10
    assert estimates.close_to_close == 0.0
    assert estimates.yang_zhang > 0.0
    assert estimates.garman_klass > 0.0
