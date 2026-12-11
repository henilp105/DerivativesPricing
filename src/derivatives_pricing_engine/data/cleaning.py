"""Option-chain microstructure cleaning and Put-Call Parity forwards.

Quotes are marked at the bid-ask midpoint. Zero bids, crossed markets, thin
open interest, and wide spreads are dropped. Each expiry then gets an
implied forward and dividend yield from liquid near-ATM pairs, and quotes
outside European static bounds are removed.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ForwardImpliedResult:
    expiry: str
    maturity: float
    risk_free_rate: float
    implied_forward: float
    implied_dividend_yield: float
    matched_strikes: int
    parity_rmse: float


@dataclass(frozen=True)
class CleanedOptionChain:
    options: pd.DataFrame
    forwards: dict[str, ForwardImpliedResult]
    dropped_rows: int


def year_fraction(asof: str, expiry: str) -> float:
    start = pd.Timestamp(asof)
    end = pd.Timestamp(expiry)
    days = (end - start).days
    return max(days, 1) / 365.25


def continuous_rate(yield_curve: pd.DataFrame, maturity: float) -> float:
    """Linearly interpolate a continuously compounded zero rate."""
    if yield_curve is None or yield_curve.empty:
        return 0.0
    tenors = yield_curve["tenor_years"].to_numpy(dtype=float)
    rates = yield_curve["rate"].to_numpy(dtype=float)
    order = np.argsort(tenors)
    return float(np.interp(maturity, tenors[order], rates[order]))


def _require_columns(frame: pd.DataFrame, columns: set[str]) -> None:
    missing = columns.difference(frame.columns)
    if missing:
        raise ValueError(f"option chain is missing columns: {sorted(missing)}")


def prepare_mid_quotes(
    chain: pd.DataFrame,
    min_open_interest: int = 10,
    max_relative_spread: float = 0.40,
) -> pd.DataFrame:
    """Build midpoint marks and drop quotes that fail liquidity screens."""
    _require_columns(chain, {"bid", "ask", "strike", "option_type", "expiry"})
    frame = chain.copy()
    frame["bid"] = pd.to_numeric(frame["bid"], errors="coerce")
    frame["ask"] = pd.to_numeric(frame["ask"], errors="coerce")
    frame["strike"] = pd.to_numeric(frame["strike"], errors="coerce")
    frame["option_type"] = frame["option_type"].astype(str).str.lower()
    valid = (
        frame["bid"].notna()
        & frame["ask"].notna()
        & frame["strike"].notna()
        & (frame["bid"] > 0.0)
        & (frame["ask"] >= frame["bid"])
        & (frame["strike"] > 0.0)
        & frame["option_type"].isin(["call", "put"])
    )
    if "openInterest" in frame.columns:
        frame["openInterest"] = pd.to_numeric(frame["openInterest"], errors="coerce").fillna(0.0)
        valid = valid & (frame["openInterest"] >= min_open_interest)
    frame = frame.loc[valid].copy()
    frame["mid_price"] = 0.5 * (frame["bid"] + frame["ask"])
    frame["rel_spread"] = (frame["ask"] - frame["bid"]) / frame["mid_price"]
    frame = frame.loc[frame["rel_spread"] <= max_relative_spread].copy()
    return frame.reset_index(drop=True)


def infer_forward_and_dividend_yield(
    slice_df: pd.DataFrame,
    spot: float,
    maturity: float,
    risk_free_rate: float,
    expiry: str = "",
    moneyness_band: tuple[float, float] = (0.94, 1.06),
    min_bid: float = 0.15,
) -> ForwardImpliedResult:
    """Inverse-spread weighted Put-Call Parity forward and dividend yield.

    ``F = K + exp(rT) (C - P)`` and ``q = r - ln(F / S) / T``.
    Pairs are restricted to ``K / S`` inside ``moneyness_band`` and ``bid >= min_bid``.
    """
    if maturity <= 0.0 or spot <= 0.0:
        raise ValueError("spot and maturity must be strictly positive")

    calls = slice_df[(slice_df["option_type"] == "call") & (slice_df["bid"] >= min_bid)][
        ["strike", "mid_price", "rel_spread"]
    ].rename(columns={"mid_price": "call_mid", "rel_spread": "call_spread"})
    puts = slice_df[(slice_df["option_type"] == "put") & (slice_df["bid"] >= min_bid)][
        ["strike", "mid_price", "rel_spread"]
    ].rename(columns={"mid_price": "put_mid", "rel_spread": "put_spread"})
    paired = pd.merge(calls, puts, on="strike", how="inner")
    paired = paired[
        (paired["strike"] >= spot * moneyness_band[0])
        & (paired["strike"] <= spot * moneyness_band[1])
    ]
    if paired.empty:
        forward = float(spot * np.exp(risk_free_rate * maturity))
        return ForwardImpliedResult(
            expiry=expiry,
            maturity=maturity,
            risk_free_rate=risk_free_rate,
            implied_forward=forward,
            implied_dividend_yield=0.0,
            matched_strikes=0,
            parity_rmse=float("nan"),
        )

    growth = float(np.exp(risk_free_rate * maturity))
    implied_fwds = paired["strike"] + growth * (paired["call_mid"] - paired["put_mid"])
    weights = 1.0 / np.maximum(paired["call_spread"] + paired["put_spread"], 1e-4)
    forward = float(np.sum(weights * implied_fwds) / np.sum(weights))
    dividend = float(risk_free_rate - np.log(max(forward, 1e-8) / spot) / maturity)
    residuals = (paired["call_mid"] - paired["put_mid"]) - (forward - paired["strike"]) / growth
    rmse = float(np.sqrt(np.mean(np.square(residuals))))
    return ForwardImpliedResult(
        expiry=expiry,
        maturity=maturity,
        risk_free_rate=risk_free_rate,
        implied_forward=forward,
        implied_dividend_yield=dividend,
        matched_strikes=int(len(paired)),
        parity_rmse=rmse,
    )


def _static_bound_mask(
    frame: pd.DataFrame,
    spot: float,
    maturity: float,
    rate: float,
    dividend_yield: float,
) -> pd.Series:
    discount_r = float(np.exp(-rate * maturity))
    discount_q = float(np.exp(-dividend_yield * maturity))
    intrinsic_call = np.maximum(0.0, spot * discount_q - frame["strike"] * discount_r)
    intrinsic_put = np.maximum(0.0, frame["strike"] * discount_r - spot * discount_q)
    is_call = frame["option_type"] == "call"
    lower = np.where(is_call, intrinsic_call, intrinsic_put)
    upper = np.where(is_call, spot * discount_q, frame["strike"] * discount_r)
    tolerance = 1e-8
    return (frame["mid_price"] > lower - tolerance) & (frame["mid_price"] < upper + tolerance)


def clean_option_chain(
    chain: pd.DataFrame,
    spot: float,
    yield_curve: pd.DataFrame,
    asof: str | None = None,
    min_open_interest: int = 10,
    max_relative_spread: float = 0.40,
) -> CleanedOptionChain:
    """Liquidity filters, parity forwards, and static no-arbitrage bounds."""
    if spot <= 0.0:
        raise ValueError("spot must be strictly positive")
    raw_rows = len(chain)
    prepared = prepare_mid_quotes(
        chain,
        min_open_interest=min_open_interest,
        max_relative_spread=max_relative_spread,
    )
    if asof is None:
        if "snapshot_date" in prepared.columns and not prepared.empty:
            asof = str(prepared["snapshot_date"].iloc[0])
        else:
            asof = datetime.now(timezone.utc).date().isoformat()

    forwards: dict[str, ForwardImpliedResult] = {}
    kept: list[pd.DataFrame] = []
    for expiry, slice_df in prepared.groupby("expiry", sort=True):
        expiry_str = str(expiry)
        maturity = year_fraction(asof, expiry_str)
        rate = continuous_rate(yield_curve, maturity)
        forward = infer_forward_and_dividend_yield(
            slice_df,
            spot=spot,
            maturity=maturity,
            risk_free_rate=rate,
            expiry=expiry_str,
        )
        forwards[expiry_str] = forward
        mask = _static_bound_mask(
            slice_df,
            spot=spot,
            maturity=maturity,
            rate=rate,
            dividend_yield=forward.implied_dividend_yield,
        )
        kept_slice = slice_df.loc[mask].copy()
        kept_slice["maturity"] = maturity
        kept_slice["risk_free_rate"] = rate
        kept_slice["implied_forward"] = forward.implied_forward
        kept_slice["implied_dividend_yield"] = forward.implied_dividend_yield
        kept.append(kept_slice)

    if kept:
        options = pd.concat(kept, ignore_index=True)
    else:
        options = prepared.iloc[0:0].copy()
    return CleanedOptionChain(
        options=options,
        forwards=forwards,
        dropped_rows=raw_rows - len(options),
    )
