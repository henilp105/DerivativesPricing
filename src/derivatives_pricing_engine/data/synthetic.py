"""Deterministic offline market snapshot for tests and the research pipeline.

Option mids are exact BSM prices, so Put-Call Parity recovers the planted
forward and dividend yield. A handful of stale quotes are injected and
should be removed by ``clean_option_chain``.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from derivatives_pricing_engine.data.ingest import MarketSnapshot
from derivatives_pricing_engine.pricing.bsm import bsm_price

_DEFAULT_SPOTS = {
    "SPY": 550.0,
    "AAPL": 190.0,
    "MSFT": 420.0,
    "^SPX": 5500.0,
}


def generate_synthetic_market_snapshot(
    symbol: str = "SPY",
    spot: float | None = None,
    seed: int = 11,
    asof: str = "2026-12-11",
    rate: float = 0.04,
    dividend_yield: float = 0.015,
    base_vol: float = 0.18,
    n_days: int = 504,
) -> MarketSnapshot:
    """Build a two-year OHLC history, a flat yield curve, and four expiries."""
    if spot is None:
        spot = _DEFAULT_SPOTS.get(symbol, 100.0)
    rng = np.random.default_rng(seed)
    history = _ohlc_history(symbol, spot, n_days, asof, base_vol, rate, dividend_yield, rng)
    yield_curve = pd.DataFrame(
        {
            "tenor_years": [0.25, 5.0, 10.0],
            "rate": [rate, rate, rate],
            "source": ["synthetic", "synthetic", "synthetic"],
        }
    )
    chains = _option_chains(
        symbol=symbol,
        spot=spot,
        asof=asof,
        rate=rate,
        dividend_yield=dividend_yield,
        base_vol=base_vol,
        rng=rng,
    )
    return MarketSnapshot(
        symbol=symbol,
        asof=asof,
        spot=float(spot),
        history=history,
        yield_curve=yield_curve,
        option_chains=chains,
    )


def _ohlc_history(
    symbol: str,
    spot: float,
    n_days: int,
    asof: str,
    vol: float,
    rate: float,
    dividend_yield: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    dt = 1.0 / 252.0
    shocks = rng.normal((rate - dividend_yield - 0.5 * vol * vol) * dt, vol * math_sqrt(dt), n_days)
    log_start = np.log(spot) - np.sum(shocks)
    close = np.exp(log_start + np.cumsum(shocks))
    close[-1] = spot
    previous = np.empty_like(close)
    previous[0] = close[0]
    previous[1:] = close[:-1]
    open_noise = rng.normal(0.0, 0.0015, n_days)
    open_ = previous * np.exp(open_noise)
    open_[0] = close[0]
    wick = np.abs(rng.normal(0.004, 0.002, n_days))
    high = np.maximum(open_, close) * np.exp(wick)
    low = np.minimum(open_, close) * np.exp(-wick)
    dates = pd.bdate_range(end=pd.Timestamp(asof), periods=n_days)
    return pd.DataFrame(
        {
            "Date": dates,
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": rng.integers(1_000_000, 5_000_000, n_days),
            "symbol": symbol,
        }
    )


def math_sqrt(value: float) -> float:
    return float(np.sqrt(value))


def _smile_vol(strike: float, forward: float, base_vol: float) -> float:
    log_m = np.log(strike / forward)
    return float(base_vol + 0.35 * log_m * log_m - 0.12 * log_m)


def _option_chains(
    symbol: str,
    spot: float,
    asof: str,
    rate: float,
    dividend_yield: float,
    base_vol: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    asof_ts = pd.Timestamp(asof)
    rows: list[dict[str, object]] = []
    strikes = spot * np.linspace(0.75, 1.25, 21)
    for days in (21, 49, 91, 140):
        expiry = (asof_ts + timedelta(days=int(days))).date().isoformat()
        maturity = max(days, 1) / 365.25
        forward = spot * np.exp((rate - dividend_yield) * maturity)
        for strike in strikes:
            vol = _smile_vol(float(strike), float(forward), base_vol)
            for option_type in ("call", "put"):
                mid = float(
                    bsm_price(spot, float(strike), maturity, rate, vol, option_type, dividend_yield)
                )
                mid = max(mid, 0.02)
                half_spread = max(0.01 * mid, 0.01)
                rows.append(
                    {
                        "symbol": symbol,
                        "expiry": expiry,
                        "snapshot_date": asof,
                        "option_type": option_type,
                        "strike": float(strike),
                        "bid": mid - half_spread,
                        "ask": mid + half_spread,
                        "openInterest": int(rng.integers(50, 500)),
                        "volume": int(rng.integers(10, 200)),
                    }
                )
        stale_strike = float(strikes[0])
        rows.append(
            {
                "symbol": symbol,
                "expiry": expiry,
                "snapshot_date": asof,
                "option_type": "call",
                "strike": stale_strike,
                "bid": 0.0,
                "ask": 1.0,
                "openInterest": 100,
                "volume": 0,
            }
        )
        rows.append(
            {
                "symbol": symbol,
                "expiry": expiry,
                "snapshot_date": asof,
                "option_type": "put",
                "strike": float(strikes[-1]),
                "bid": 0.05,
                "ask": 2.00,
                "openInterest": 1,
                "volume": 0,
            }
        )
    return pd.DataFrame(rows)
