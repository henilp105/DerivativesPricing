"""Data ingestion for Yahoo Finance and FRED.

Provides utilities for downloading historical price data, option chains,
and FRED economic indicators.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import yfinance as yf
from pandas_datareader import data as pdr


def download_underlying_history(symbol: str, start: str, end: str) -> pd.DataFrame:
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
    df["snapshot_date"] = datetime.utcnow().date().isoformat()

    return df


def download_fred_series(series_id: str, start: str, end: str) -> pd.DataFrame:
    df = pdr.DataReader(series_id, "fred", start, end)
    if df.empty:
        raise ValueError(f"no data returned for FRED series {series_id}")
    return df.reset_index()


def write_dataframe(df: pd.DataFrame, output_path: str | Path) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
