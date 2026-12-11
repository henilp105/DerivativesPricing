"""Download underlying history, a Treasury curve, and option-chain snapshots."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from derivatives_pricing_engine.data import (
    download_fred_series,
    download_market_snapshot,
    write_dataframe,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Yahoo Finance and FRED market data.")
    parser.add_argument("--symbols", nargs="+", default=["SPY", "AAPL", "MSFT"])
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--max-expiries", type=int, default=4)
    parser.add_argument("--out-dir", default="data/raw")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for symbol in args.symbols:
        snapshot = download_market_snapshot(
            symbol,
            history_start=args.start,
            history_end=args.end,
            max_expiries=args.max_expiries,
        )
        stem = symbol.replace("^", "")
        write_dataframe(snapshot.history, out_dir / f"{stem}_history.csv")
        write_dataframe(snapshot.option_chains, out_dir / f"{stem}_options.csv")
        write_dataframe(snapshot.yield_curve, out_dir / f"{stem}_yield_curve.csv")
        print(f"{symbol}: spot={snapshot.spot:.4f} rows={len(snapshot.option_chains)} asof={snapshot.asof}")

    tbill = download_fred_series("DGS3MO", args.start, args.end or snapshot.asof)
    write_dataframe(tbill, out_dir / "fred_dgs3mo.csv")
    print(f"Data download complete. Files stored in {out_dir}/")


if __name__ == "__main__":
    main()
