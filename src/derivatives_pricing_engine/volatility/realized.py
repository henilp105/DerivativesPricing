"""OHLC realized-volatility estimators.

Close-to-close, Parkinson, Garman-Klass, and Yang-Zhang. The Yang-Zhang
estimator is the historical variance used for the volatility risk premium.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RealizedVolEstimates:
    close_to_close: float
    parkinson: float
    garman_klass: float
    yang_zhang: float


def _ohlc(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lookup = {column.lower(): column for column in frame.columns}
    required = ("open", "high", "low", "close")
    missing = [name for name in required if name not in lookup]
    if missing:
        raise ValueError(f"OHLC frame is missing columns: {missing}")
    arrays = []
    for name in required:
        values = pd.to_numeric(frame[lookup[name]], errors="coerce").to_numpy(dtype=float)
        arrays.append(values)
    open_, high, low, close = arrays
    valid = np.isfinite(open_) & np.isfinite(high) & np.isfinite(low) & np.isfinite(close)
    valid &= (open_ > 0.0) & (high > 0.0) & (low > 0.0) & (close > 0.0)
    if int(np.sum(valid)) < 3:
        raise ValueError("at least three strictly positive OHLC rows are required")
    return open_[valid], high[valid], low[valid], close[valid]


def _annualize(variance_per_period: float, periods_per_year: float) -> float:
    if variance_per_period < 0.0:
        raise ValueError("variance estimate is negative")
    return float(np.sqrt(variance_per_period * periods_per_year))


def realized_volatility(ohlc: pd.DataFrame, periods_per_year: float = 252.0) -> RealizedVolEstimates:
    """Annualized realized volatility from an OHLC window."""
    if periods_per_year <= 0.0:
        raise ValueError("periods_per_year must be strictly positive")
    open_, high, low, close = _ohlc(ohlc)
    log_hl = np.log(high / low)
    log_co = np.log(close / open_)
    log_cc = np.log(close[1:] / close[:-1])

    close_to_close_var = float(np.var(log_cc, ddof=1))
    parkinson_var = float(np.sum(log_hl**2) / (4.0 * len(log_hl) * np.log(2.0)))
    garman_klass_var = float(np.mean(0.5 * log_hl**2 - (2.0 * np.log(2.0) - 1.0) * log_co**2))

    log_oc = np.log(open_[1:] / close[:-1])
    log_cc_open = np.log(close[1:] / open_[1:])
    high_r = high[1:]
    low_r = low[1:]
    open_r = open_[1:]
    close_r = close[1:]
    rs = np.log(high_r / close_r) * np.log(high_r / open_r) + np.log(low_r / close_r) * np.log(low_r / open_r)
    n = log_oc.size
    k = 0.34 / (1.34 + (n + 1.0) / (n - 1.0))
    overnight_var = float(np.var(log_oc, ddof=1))
    open_close_var = float(np.var(log_cc_open, ddof=1))
    rs_var = float(np.mean(rs))
    yang_zhang_var = overnight_var + k * open_close_var + (1.0 - k) * rs_var

    return RealizedVolEstimates(
        close_to_close=_annualize(close_to_close_var, periods_per_year),
        parkinson=_annualize(parkinson_var, periods_per_year),
        garman_klass=_annualize(max(garman_klass_var, 0.0), periods_per_year),
        yang_zhang=_annualize(max(yang_zhang_var, 0.0), periods_per_year),
    )
