"""GARCH volatility forecasting utilities.

Implements GARCH(1,1) fitting and one-step-ahead volatility forecasting.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from arch import arch_model


@dataclass(frozen=True)
class GarchForecast:
    daily_vol: float
    annualized_vol: float


def fit_garch_11(returns: pd.Series):
    if returns.isna().any():
        returns = returns.dropna()
    if len(returns) < 250:
        raise ValueError("at least 250 observations are recommended for stable GARCH fitting")

    model = arch_model(returns * 100.0, vol="Garch", p=1, q=1, mean="Zero", dist="normal")
    return model.fit(disp="off")


def forecast_volatility(returns: pd.Series, horizon_days: int = 1) -> GarchForecast:
    fitted = fit_garch_11(returns)
    forecast = fitted.forecast(horizon=horizon_days, reindex=False)

    variance_pct2 = float(forecast.variance.values[-1, -1])
    daily_vol = np.sqrt(variance_pct2) / 100.0
    annualized_vol = daily_vol * np.sqrt(252.0)

    return GarchForecast(daily_vol=daily_vol, annualized_vol=annualized_vol)
