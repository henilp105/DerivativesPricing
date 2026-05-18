"""Derivatives pricing engine - Data ingestion module.

Provides utilities for downloading market data from Yahoo Finance and FRED.
"""

from derivatives_pricing_engine.data.ingest import (
    download_fred_series,
    download_option_chain_snapshot,
    download_underlying_history,
    write_dataframe,
)

__all__ = [
    "download_underlying_history",
    "download_option_chain_snapshot",
    "download_fred_series",
    "write_dataframe",
]
