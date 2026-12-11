"""End-to-end research pipeline: clean chains, smiles, VRP, and a delta hedge.

Use ``--offline`` to run on the deterministic synthetic snapshot. Live mode
downloads Yahoo Finance history, Treasury yields, and option chains.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

os.environ.setdefault("MPLCONFIGDIR", str(Path(".mplconfig").resolve()))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from derivatives_pricing_engine.backtest import delta_hedge_short_option
from derivatives_pricing_engine.calibration import (
    calendar_spread_arbitrage,
    fit_sabr,
    fit_svi,
    sabr_implied_vol,
    svi_total_variance,
)
from derivatives_pricing_engine.data import (
    clean_option_chain,
    download_market_snapshot,
    generate_synthetic_market_snapshot,
)
from derivatives_pricing_engine.iv import compute_chain_implied_vols
from derivatives_pricing_engine.volatility import (
    forecast_variance_term_structure,
    realized_volatility,
)


def _otm_slice(frame: pd.DataFrame) -> pd.DataFrame:
    forward = float(frame["implied_forward"].iloc[0])
    calls = frame[(frame["option_type"] == "call") & (frame["strike"] >= forward)]
    puts = frame[(frame["option_type"] == "put") & (frame["strike"] < forward)]
    return pd.concat([puts, calls], ignore_index=True)


def _fit_slices(chain: pd.DataFrame) -> tuple[dict, dict, list[str]]:
    svi_fits = {}
    sabr_fits = {}
    notes: list[str] = []
    ordered = sorted(chain["expiry"].unique(), key=lambda expiry: float(chain.loc[chain["expiry"] == expiry, "maturity"].iloc[0]))
    previous_variance: tuple[np.ndarray, np.ndarray] | None = None
    for expiry in ordered:
        slice_df = _otm_slice(chain[chain["expiry"] == expiry])
        slice_df = slice_df[slice_df["iv_converged"]].copy()
        if len(slice_df) < 5:
            notes.append(f"{expiry}: skipped, only {len(slice_df)} converged OTM quotes")
            continue
        maturity = float(slice_df["maturity"].iloc[0])
        forward = float(slice_df["implied_forward"].iloc[0])
        k = np.log(slice_df["strike"].to_numpy() / forward)
        total_var = slice_df["implied_vol"].to_numpy() ** 2 * maturity
        weights = 1.0 / np.maximum(slice_df["rel_spread"].to_numpy(), 1e-4)
        svi = fit_svi(k, total_var, weights)
        svi_fits[expiry] = svi
        sabr = fit_sabr(
            forward,
            slice_df["strike"].to_numpy(),
            maturity,
            slice_df["implied_vol"].to_numpy(),
            weights=weights,
        )
        sabr_fits[expiry] = sabr
        grid = np.linspace(float(k.min()), float(k.max()), 40)
        model_var = svi_total_variance(grid, svi.a, svi.b, svi.rho, svi.m, svi.sigma)
        if previous_variance is not None:
            near_k, near_w = previous_variance
            near_on_grid = np.interp(grid, near_k, near_w)
            arbitrage = calendar_spread_arbitrage(near_on_grid, model_var)
        else:
            arbitrage = False
        previous_variance = (grid, model_var)
        notes.append(
            f"{expiry}: SVI rmse={svi.rmse:.6f} min_g={svi.min_butterfly_g:.4f} "
            f"SABR rmse={sabr.rmse:.6f} calendar_arbitrage={arbitrage}"
        )
    return svi_fits, sabr_fits, notes


def _front_atm_iv(chain: pd.DataFrame) -> tuple[str, float, float, float, float]:
    expiries = sorted(chain["expiry"].unique(), key=lambda expiry: float(chain.loc[chain["expiry"] == expiry, "maturity"].iloc[0]))
    expiry = expiries[0]
    slice_df = chain[(chain["expiry"] == expiry) & chain["iv_converged"]]
    forward = float(slice_df["implied_forward"].iloc[0])
    slice_df = slice_df.assign(distance=(slice_df["strike"] - forward).abs())
    nearest = float(slice_df["distance"].min())
    atm = slice_df[np.isclose(slice_df["distance"], nearest)]
    iv = float(atm["implied_vol"].mean())
    rate = float(slice_df["risk_free_rate"].iloc[0])
    dividend = float(slice_df["implied_dividend_yield"].iloc[0])
    maturity = float(slice_df["maturity"].iloc[0])
    return expiry, iv, rate, dividend, maturity


def _plot(path: Path, chain: pd.DataFrame, svi_fits: dict, sabr_fits: dict, hedge, realized, gjr_vol: float, atm_iv: float) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    expiry = next(iter(svi_fits))
    smile = _otm_slice(chain[(chain["expiry"] == expiry) & chain["iv_converged"]])
    forward = float(smile["implied_forward"].iloc[0])
    maturity = float(smile["maturity"].iloc[0])
    order = np.argsort(smile["strike"].to_numpy())
    strikes = smile["strike"].to_numpy()[order]
    market = smile["implied_vol"].to_numpy()[order]
    k = np.log(strikes / forward)
    svi = svi_fits[expiry]
    svi_vol = np.sqrt(np.maximum(svi_total_variance(k, svi.a, svi.b, svi.rho, svi.m, svi.sigma) / maturity, 0.0))
    sabr = sabr_fits[expiry]
    sabr_vol = sabr_implied_vol(forward, strikes, maturity, sabr.alpha, sabr.beta, sabr.rho, sabr.nu)
    ax = axes[0, 0]
    ax.plot(strikes, market, "o", label="OTM mid IV")
    ax.plot(strikes, svi_vol, label="SVI")
    ax.plot(strikes, sabr_vol, label="SABR")
    ax.set_title(f"Smile {expiry}")
    ax.set_xlabel("Strike")
    ax.set_ylabel("Implied vol")
    ax.legend()

    term_rows = []
    converged = chain[chain["iv_converged"]]
    for expiry, frame in converged.groupby("expiry"):
        location = (frame["strike"] - frame["implied_forward"]).abs().idxmin()
        term_rows.append(
            {
                "expiry": expiry,
                "maturity": float(frame["maturity"].iloc[0]),
                "atm_iv": float(frame.loc[location, "implied_vol"]),
            }
        )
    term = pd.DataFrame(term_rows).sort_values("maturity")
    ax = axes[0, 1]
    ax.plot(term["maturity"], term["atm_iv"], "o-", label="ATM IV")
    ax.axhline(realized.yang_zhang, color="C1", linestyle="--", label="Yang-Zhang")
    ax.axhline(gjr_vol, color="C2", linestyle=":", label="GJR-GARCH")
    ax.set_title("Term structure and realized vol")
    ax.set_xlabel("Maturity (years)")
    ax.set_ylabel("Volatility")
    ax.legend()

    forwards = (
        chain.groupby("expiry", as_index=False)
        .agg(
            maturity=("maturity", "first"),
            forward=("implied_forward", "first"),
            dividend=("implied_dividend_yield", "first"),
        )
        .sort_values("maturity")
    )
    ax = axes[1, 0]
    ax.plot(forwards["maturity"], forwards["forward"], "o-", label="F0(T)")
    ax2 = ax.twinx()
    dividend_pct = forwards["dividend"] * 100.0
    ax2.plot(forwards["maturity"], dividend_pct, "s--", color="C3", label="q(T)")
    pad = max(0.25, float(dividend_pct.max() - dividend_pct.min()) * 2.0)
    mid = float(dividend_pct.mean())
    ax2.set_ylim(mid - pad, mid + pad)
    ax.set_title("Put-Call Parity forward and dividend")
    ax.set_xlabel("Maturity (years)")
    ax.set_ylabel("Forward")
    ax2.set_ylabel("Dividend yield (%)")

    ax = axes[1, 1]
    pnl = hedge.pnl_path
    ax.plot(pnl["step"], pnl["equity"], label="Total")
    ax.plot(pnl["step"], pnl["gamma_pnl"], label="Gamma")
    ax.plot(pnl["step"], pnl["theta_pnl"], label="Theta")
    ax.plot(pnl["step"], pnl["carry_pnl"], label="Carry")
    ax.plot(pnl["step"], -pnl["transaction_cost"], label="-Costs")
    ax.set_title("Short-option delta-hedge PnL")
    ax.set_xlabel("Rebalance")
    ax.set_ylabel("PnL")
    ax.legend(fontsize=8)
    ax.axhline(0.0, color="black", linewidth=0.6)

    fig.suptitle(f"ATM IV {atm_iv:.2%} vs Yang-Zhang {realized.yang_zhang:.2%}")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the quantitative research pipeline.")
    parser.add_argument("--ticker", default="SPY")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--out-dir", default="reports")
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    if args.offline:
        snapshot = generate_synthetic_market_snapshot(symbol=args.ticker, seed=args.seed)
    else:
        snapshot = download_market_snapshot(args.ticker)

    cleaned = clean_option_chain(snapshot.option_chains, snapshot.spot, snapshot.yield_curve, snapshot.asof)
    chain = compute_chain_implied_vols(cleaned.options, snapshot.spot, cleaned.forwards)
    svi_fits, sabr_fits, notes = _fit_slices(chain)
    if not svi_fits:
        raise RuntimeError("no expiry had enough converged OTM quotes to fit a smile")

    realized = realized_volatility(snapshot.history.tail(252))
    returns = np.log(snapshot.history["Close"]).diff().dropna()
    expiry, atm_iv, rate, dividend, maturity = _front_atm_iv(chain)
    horizon = max(int(round(maturity * 252.0)), 1)
    term = forecast_variance_term_structure(returns, horizon_days=horizon, asymmetric=True)
    gjr_vol = float(term["annualized_vol"].iloc[-1])
    vrp = atm_iv - realized.yang_zhang

    window = snapshot.history["Close"].to_numpy(dtype=float)[-64:]
    hedge_maturity = (len(window) - 1) / 252.0
    hedge = delta_hedge_short_option(
        window,
        strike=float(window[0]),
        maturity=hedge_maturity,
        rate=rate,
        volatility=atm_iv,
        option_type="call",
        dividend_yield=dividend,
        transaction_cost_bps=1.0,
    )

    out_dir = Path(args.out_dir)
    figure = out_dir / f"{args.ticker.replace('^', '')}_research_dashboard.png"
    _plot(figure, chain, svi_fits, sabr_fits, hedge, realized, gjr_vol, atm_iv)

    print(f"symbol={snapshot.symbol} asof={snapshot.asof} spot={snapshot.spot:.4f}")
    print(f"quotes kept={len(chain)} dropped={cleaned.dropped_rows}")
    for item in cleaned.forwards.values():
        print(
            f"forward {item.expiry}: F={item.implied_forward:.4f} q={item.implied_dividend_yield:.4%} "
            f"pairs={item.matched_strikes} rmse={item.parity_rmse:.6f}"
        )
    for note in notes:
        print(note)
    print(
        f"front {expiry}: ATM IV={atm_iv:.4%} Yang-Zhang={realized.yang_zhang:.4%} "
        f"GJR={gjr_vol:.4%} VRP={vrp:.4%}"
    )
    print(
        "delta hedge: "
        f"total={hedge.total_pnl:.4f} gamma={hedge.gamma_pnl:.4f} "
        f"theta={hedge.theta_pnl:.4f} carry={hedge.carry_pnl:.4f} "
        f"costs={hedge.transaction_cost:.4f} residual={hedge.residual_pnl:.4f}"
    )
    print(f"dashboard={figure}")


if __name__ == "__main__":
    main()
