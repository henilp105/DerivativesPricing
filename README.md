# Derivatives Pricing Engine

A research-oriented library for European and American equity options: closed-form prices, trees, Monte Carlo, implied volatility, smile calibration, and delta-hedge attribution on cleaned option chains.

## Features

- **Black-Scholes-Merton and Black-76**, vectorized with `scipy.special.ndtr`, including Vanna, Volga, and Charm
- **CRR binomial tree** with American early exercise and Richardson extrapolation
- **Monte Carlo** with pair-correct antithetic standard errors, a control variate, arithmetic Asians, and barriers
- **Implied volatility** with no-arbitrage bounds, a Brenner-Subrahmanyam start, Newton, Brent, and bisection
- **Chain cleaning** that marks bid-ask midpoints, drops illiquid quotes, and solves Put-Call Parity for \(F_0(T)\) and \(q(T)\)
- **Gatheral SVI and Hagan SABR**, with Durrleman butterfly and calendar-spread checks
- **GJR-GARCH(1,1,1)** and Yang-Zhang realized volatility for the volatility risk premium
- **Daily delta-hedge PnL** split into gamma, theta, carry, transaction costs, and residual

## Installation

Core pricing:

```bash
pip install -e .
```

Tests, plots, and GARCH fitting. Quote the extras so `zsh` does not treat the brackets as a glob:

```bash
pip install -e ".[dev,econometrics]"
```

This environment is developed against conda's `base` interpreter when that environment already has NumPy, SciPy, pandas, yfinance, matplotlib, pytest, and arch.

## Quick start

```bash
python scripts/run_demo.py
python scripts/run_quant_research_pipeline.py --ticker SPY --offline
```

`--offline` prices a deterministic snapshot and writes `reports/SPY_research_dashboard.png`. Omit `--offline` to download Yahoo Finance history, the Treasury curve (`^IRX`, `^FVX`, `^TNX`, with a FRED CSV fallback), and listed option chains.

## Project structure

```
src/derivatives_pricing_engine/
  pricing/        BSM, Black-76, CRR, Monte Carlo
  greeks/         scale-aware finite differences
  iv/             implied volatility
  data/           ingestion, cleaning, synthetic snapshot
  calibration/    SVI, SABR, weighted RMSE
  volatility/     GJR-GARCH and OHLC realized vol
  backtest/       delta-hedge attribution
scripts/
  run_demo.py
  run_quant_research_pipeline.py
  download_data.py
tests/
docs/technical_report.md
```

## Tests

```bash
pytest -v
```

## Mathematical sketch

Under the pricing measure,

\[
\frac{dS_t}{S_t} = (r(T) - q(T))\,dt + \sigma\,dW_t
\]

\(r(T)\) comes from the Treasury curve and \(q(T)\) from liquid near-ATM put-call parity,

\[
\hat F_0(T) = K + e^{r(T)T}(C-P), \qquad \hat q(T) = r(T) - \frac{1}{T}\ln\frac{\hat F_0(T)}{S_0}.
\]

Single-stock listed options are American. The tree takes the maximum of continuation and exercise at each node. Antithetic Monte Carlo standard errors use the \(M\) pair averages \(\bar Y_i = (Y_i^+ + Y_i^-)/2\).

Details and the interview walkthrough are in `docs/technical_report.md`.

## License

MIT
