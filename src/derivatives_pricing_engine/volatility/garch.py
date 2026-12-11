"""GARCH(1,1) and asymmetric GJR-GARCH(1,1,1) forecasts.

The leverage recursion is available without fitting so the sign of the
asymmetry term can be tested directly. Quasi-maximum likelihood uses the
optional ``arch`` package.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GarchForecast:
    daily_vol: float
    annualized_vol: float


@dataclass(frozen=True)
class GarchFit:
    model: str
    omega: float
    alpha: float
    gamma: float
    beta: float
    aic: float
    bic: float
    persistence: float


def gjr_next_variance(
    residual: float,
    variance: float,
    omega: float,
    alpha: float,
    gamma: float,
    beta: float,
) -> float:
    """One-step GJR-GARCH variance.

    ``h_t = omega + (alpha + gamma * 1_{eps < 0}) eps^2 + beta h_{t-1}``.
    ``gamma > 0`` raises variance after a negative shock.
    """
    leverage = gamma if residual < 0.0 else 0.0
    return float(omega + (alpha + leverage) * residual * residual + beta * variance)


def _require_arch():
    try:
        from arch import arch_model
    except ImportError as exc:
        raise ImportError(
            "GARCH fitting requires the arch package. Install it with pip install -e \".[econometrics]\"."
        ) from exc
    return arch_model


def _clean_returns(returns: pd.Series) -> pd.Series:
    cleaned = pd.Series(returns, dtype=float).dropna()
    if len(cleaned) < 250:
        raise ValueError("at least 250 observations are recommended for stable GARCH fitting")
    return cleaned


def _fit_model(returns: pd.Series, asymmetric: bool):
    arch_model = _require_arch()
    scaled = _clean_returns(returns) * 100.0
    model = arch_model(
        scaled,
        mean="Zero",
        vol="GARCH",
        p=1,
        o=1 if asymmetric else 0,
        q=1,
        dist="normal",
        rescale=False,
    )
    return model.fit(disp="off")


def _pack_fit(fitted, asymmetric: bool) -> GarchFit:
    params = fitted.params
    omega = float(params["omega"])
    alpha = float(params["alpha[1]"])
    beta = float(params["beta[1]"])
    gamma = float(params["gamma[1]"]) if asymmetric else 0.0
    # Persistence of a GJR model uses half the leverage term under a symmetric shock.
    persistence = alpha + beta + (0.5 * gamma if asymmetric else 0.0)
    return GarchFit(
        model="GJR-GARCH(1,1,1)" if asymmetric else "GARCH(1,1)",
        omega=omega,
        alpha=alpha,
        gamma=gamma,
        beta=beta,
        aic=float(fitted.aic),
        bic=float(fitted.bic),
        persistence=float(persistence),
    )


def fit_garch_11(returns: pd.Series):
    """Fit a zero-mean Gaussian GARCH(1,1) on percent returns."""
    return _fit_model(returns, asymmetric=False)


def fit_gjr_garch(returns: pd.Series) -> GarchFit:
    """Fit a zero-mean Gaussian GJR-GARCH(1,1,1)."""
    return _pack_fit(_fit_model(returns, asymmetric=True), asymmetric=True)


def compare_garch_models(returns: pd.Series) -> pd.DataFrame:
    """AIC and BIC for symmetric GARCH(1,1) and GJR-GARCH(1,1,1)."""
    rows = []
    for asymmetric in (False, True):
        packed = _pack_fit(_fit_model(returns, asymmetric=asymmetric), asymmetric=asymmetric)
        rows.append(
            {
                "model": packed.model,
                "omega": packed.omega,
                "alpha": packed.alpha,
                "gamma": packed.gamma,
                "beta": packed.beta,
                "aic": packed.aic,
                "bic": packed.bic,
                "persistence": packed.persistence,
            }
        )
    return pd.DataFrame(rows)


def _forecast_decimal_variance(returns: pd.Series, horizon_days: int, asymmetric: bool) -> np.ndarray:
    if horizon_days < 1:
        raise ValueError("horizon_days must be >= 1")
    fitted = _fit_model(returns, asymmetric=asymmetric)
    forecast = fitted.forecast(horizon=horizon_days, reindex=False)
    percent_variance = np.asarray(forecast.variance.iloc[-1], dtype=float)
    return percent_variance / 10_000.0


def forecast_volatility(returns: pd.Series, horizon_days: int = 1) -> GarchForecast:
    """Annualized GARCH(1,1) volatility at the requested horizon step."""
    variance = _forecast_decimal_variance(returns, horizon_days, asymmetric=False)
    daily_vol = float(np.sqrt(variance[-1]))
    return GarchForecast(daily_vol=daily_vol, annualized_vol=daily_vol * np.sqrt(252.0))


def forecast_variance_term_structure(
    returns: pd.Series,
    horizon_days: int = 63,
    asymmetric: bool = True,
) -> pd.DataFrame:
    """Integrated annualized volatility from step 1 through ``horizon_days``.

    Step variances are the GARCH (or GJR-GARCH) forecast path. The horizon-h
    column is ``sqrt(mean(h_1, ..., h_h) * 252)``.
    """
    variance = _forecast_decimal_variance(returns, horizon_days, asymmetric=asymmetric)
    cumulative = np.cumsum(variance)
    steps = np.arange(1, variance.size + 1)
    integrated = np.sqrt(cumulative / steps * 252.0)
    return pd.DataFrame(
        {
            "horizon_days": steps,
            "variance": variance,
            "annualized_vol": integrated,
        }
    )
