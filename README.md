# Derivatives Pricing Engine

A quant-grade Python project for pricing and risk analytics of European equity and index options.

## Scope

- Black-Scholes-Merton (BSM) closed-form pricing
- Binomial tree pricing (CRR)
- Monte Carlo pricing with confidence intervals and antithetic variates
- Greeks: Delta, Gamma, Theta, Vega, Rho
- Implied volatility inversion (Newton-Raphson + bisection fallback)
- GARCH-based volatility forecasting
- Market data ingestion from Yahoo Finance and FRED

## Why this project matters

This repository is designed to demonstrate mathematical rigor, numerical stability, and production-quality engineering for quant analyst interviews. The code emphasizes:

- defensible assumptions,
- reproducibility,
- robust optimization and fallback logic,
- model benchmarking and model-risk awareness.

## Environment (Conda base)

This project is intentionally run from conda base per workflow requirement.

```bash
conda activate base
pip install -r requirements.txt
```

or

```bash
conda activate base
conda env update --name base --file environment.yml --prune
```

## Quick start

```bash
conda activate base
python scripts/run_demo.py
```

## Tests

```bash
conda activate base
pytest -q
```

## Repository layout

- `src/derivatives_pricing_engine/`: pricing library
- `tests/`: mathematical and numerical checks
- `docs/technical_report.md`: rigorous methodology and theory narrative
- `scripts/run_demo.py`: small executable demonstration

## Mathematical assumptions (baseline)

For BSM, the underlying follows geometric Brownian motion under risk-neutral measure:

$$
\frac{dS_t}{S_t} = (r-q)dt + \sigma dW_t
$$

European call/put prices are computed in closed form with continuous dividend yield $q$.

## Important limitations

- Baseline focuses on European options only.
- GARCH forecasting uses historical returns and does not fully capture jump risk.
- No transaction costs, slippage, or execution microstructure are included.

These are planned extensions in `docs/technical_report.md`.
