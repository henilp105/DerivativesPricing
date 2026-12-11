"""Market data ingestion from Yahoo Finance and the FRED CSV endpoint.

Timestamps are timezone-aware. Treasury yields come from the CBOE Yahoo
indexes ``^IRX``, ``^FVX``, and ``^TNX``, with a direct FRED CSV fallback.
``pandas-datareader`` is not used.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf


@dataclass(frozen=True)
class MarketSnapshot:
    symbol: str
    asof: str
    spot: float
    history: pd.DataFrame
    yield_curve: pd.DataFrame
    option_chains: pd.DataFrame


def _utc_today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def cboe_quote_to_continuous(raw: float) -> float:
    """Convert a CBOE yield index print into a continuously compounded decimal rate.

    Yahoo's CBOE indexes are yield times 10 (a print of 42.5 is 4.25 percent).
    Prints already quoted in percent, such as 4.25, are left on that scale.
    The bond-equivalent percent yield ``y`` becomes ``ln(1 + y/100)``.
    """
    if not np.isfinite(raw):
        raise ValueError("yield quote must be finite")
    y_pct = raw / 10.0 if raw > 20.0 else raw
    if y_pct <= -100.0:
        raise ValueError("yield percent must exceed -100")
    return float(np.log1p(y_pct / 100.0))


def download_underlying_history(symbol: str, start: str, end: str | None = None) -> pd.DataFrame:
    ticker = yf.Ticker(symbol)
    hist = ticker.history(start=start, end=end, auto_adjust=False)
    if hist.empty:
        raise ValueError(f"no historical data returned for {symbol}")
    hist = hist.reset_index()
    hist["symbol"] = symbol
    return hist


def download_option_chain_snapshot(symbol: str, expiry: str) -> pd.DataFrame:
    ticker = yf.Ticker(symbol)
    chain = ticker.option_chain(expiry)
    calls = chain.calls.copy()
    calls["option_type"] = "call"
    puts = chain.puts.copy()
    puts["option_type"] = "put"
    df = pd.concat([calls, puts], axis=0, ignore_index=True)
    df["symbol"] = symbol
    df["expiry"] = expiry
    df["snapshot_date"] = _utc_today()
    return df


def download_fred_series(series_id: str, start: str, end: str) -> pd.DataFrame:
    """Download one FRED series from the public fredgraph CSV endpoint."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    df = pd.read_csv(url)
    if df.empty:
        raise ValueError(f"no data returned for FRED series {series_id}")
    date_col = "DATE" if "DATE" in df.columns else "observation_date"
    if date_col not in df.columns:
        date_col = df.columns[0]
    df = df.rename(columns={date_col: "DATE"})
    df["DATE"] = pd.to_datetime(df["DATE"], errors="coerce")
    value_cols = [col for col in df.columns if col != "DATE"]
    for col in value_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["DATE"])
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    df = df[(df["DATE"] >= start_ts) & (df["DATE"] <= end_ts)]
    df = df.dropna(subset=value_cols, how="all")
    if df.empty:
        raise ValueError(f"no data returned for FRED series {series_id}")
    return df.reset_index(drop=True)


def _yield_row_from_yahoo(symbol: str, tenor_years: float) -> dict[str, float | str] | None:
    history = yf.Ticker(symbol).history(period="10d")
    if history.empty or "Close" not in history.columns:
        return None
    closes = history["Close"].dropna()
    if closes.empty:
        return None
    raw = float(closes.iloc[-1])
    return {
        "tenor_years": tenor_years,
        "rate": cboe_quote_to_continuous(raw),
        "source": symbol,
        "raw_quote": raw,
    }


def _yield_curve_from_fred() -> pd.DataFrame:
    today = _utc_today()
    start = "2000-01-01"
    mapping = (("DGS3MO", 0.25), ("DGS5", 5.0), ("DGS10", 10.0))
    rows: list[dict[str, float | str]] = []
    for series_id, tenor in mapping:
        frame = download_fred_series(series_id, start, today)
        value_col = [col for col in frame.columns if col != "DATE"][0]
        raw_percent = float(frame[value_col].dropna().iloc[-1])
        rows.append(
            {
                "tenor_years": tenor,
                "rate": float(np.log1p(raw_percent / 100.0)),
                "source": series_id,
                "raw_quote": raw_percent,
            }
        )
    return pd.DataFrame(rows)


def download_treasury_yield_curve() -> pd.DataFrame:
    """Continuously compounded Treasury curve from Yahoo, then FRED.

    Tenors are 13-week (``^IRX``), 5-year (``^FVX``), and 10-year (``^TNX``).
    """
    specs = (("^IRX", 0.25), ("^FVX", 5.0), ("^TNX", 10.0))
    rows = []
    for symbol, tenor in specs:
        try:
            row = _yield_row_from_yahoo(symbol, tenor)
        except Exception:
            row = None
        if row is not None:
            rows.append(row)
    if len(rows) == len(specs):
        return pd.DataFrame(rows)
    return _yield_curve_from_fred()


def download_market_snapshot(
    symbol: str,
    history_start: str | None = None,
    history_end: str | None = None,
    max_expiries: int = 6,
) -> MarketSnapshot:
    """Synchronized spot, two-year history, Treasury curve, and option chains."""
    if history_start is None:
        history_start = (pd.Timestamp(_utc_today()) - pd.DateOffset(years=2)).date().isoformat()
    history = download_underlying_history(symbol, history_start, history_end)
    close_col = "Close" if "Close" in history.columns else "close"
    spot = float(history[close_col].iloc[-1])
    ticker = yf.Ticker(symbol)
    expiries = list(ticker.options)[:max_expiries]
    if not expiries:
        raise ValueError(f"no listed option expiries returned for {symbol}")
    chains = pd.concat(
        [download_option_chain_snapshot(symbol, expiry) for expiry in expiries],
        ignore_index=True,
    )
    return MarketSnapshot(
        symbol=symbol,
        asof=_utc_today(),
        spot=spot,
        history=history,
        yield_curve=download_treasury_yield_curve(),
        option_chains=chains,
    )


def write_dataframe(df: pd.DataFrame, output_path: str | Path) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
