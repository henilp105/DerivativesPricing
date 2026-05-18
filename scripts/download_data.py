"""Download baseline market data from Yahoo Finance and FRED.

Downloads historical price data, option chains, and FRED economic indicators.
"""

from __future__ import annotations

from pathlib import Path

from derivatives_pricing_engine.data import (
    download_fred_series,
    download_option_chain_snapshot,
    download_underlying_history,
    write_dataframe,
)


def main() -> None:
    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)

    symbols = ["AAPL", "MSFT", "SPY", "^SPX"]
    start = "2018-01-01"
    end = "2026-01-01"

    for symbol in symbols:
        hist = download_underlying_history(symbol, start, end)
        out = raw_dir / f"{symbol.replace('^', '')}_history.csv"
        write_dataframe(hist, out)

    # 3-Month Treasury Bill: proxy for short risk-free rate.
    tbill = download_fred_series("DTB3", start, end)
    write_dataframe(tbill, raw_dir / "fred_dtb3.csv")

    # Option chain snapshots for a few liquid underlyings.
    for symbol in ["AAPL", "MSFT", "SPY"]:
        expiries = __import__("yfinance").Ticker(symbol).options
        if not expiries:
            continue
        for expiry in expiries[:3]:
            chain = download_option_chain_snapshot(symbol, expiry)
            clean_expiry = expiry.replace("-", "")
            write_dataframe(chain, raw_dir / f"{symbol}_options_{clean_expiry}.csv")

    print("Data download complete. Files stored in data/raw/")


if __name__ == "__main__":
    main()
