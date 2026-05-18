# Derivatives Pricing Engine

A quant-grade Python library for pricing and risk analytics of European equity and index options.

## Features

- **Black-Scholes-Merton (BSM)**: Closed-form pricing with analytical Greeks (Delta, Gamma, Theta, Vega, Rho)
- **Cox-Ross-Rubinstein Binomial Tree**: Lattice-based pricing with configurable steps
- **Monte Carlo Simulation**: GBM paths with antithetic variates and confidence intervals
- **Implied Volatility Inversion**: Newton-Raphson with bisection fallback for robust recovery
- **GARCH(1,1) Volatility Forecasting**: Historical volatility modeling and forecasting
- **Numerical Greeks**: Central finite-difference validation of analytical Greeks
- **Market Data Ingestion**: Yahoo Finance and FRED data download utilities

## Installation

```bash
pip install -e .
```

## Quick Start

```bash
python scripts/run_demo.py
```

## Project Structure

```
src/
  derivatives_pricing_engine/
    pricing/
      bsm.py              # Black-Scholes-Merton pricing and Greeks
      binomial.py          # CRR binomial tree pricer
      monte_carlo.py       # Monte Carlo pricer
    greeks/
      finite_diff.py       # Numerical Greeks via finite differences
    iv/
      solvers.py           # Implied volatility solvers
    volatility/
      garch.py             # GARCH volatility forecasting
    data/
      ingest.py            # Market data ingestion
    calibration/
      objectives.py        # Calibration objectives

tests/                     # Mathematical and numerical validation
scripts/
  run_demo.py              # Executable demonstration
  download_data.py         # Market data downloader
docs/
  technical_report.md      # Detailed methodology and theory
```

## Mathematical Framework

Under the risk-neutral measure, the underlying with continuous dividend yield $q$ follows:

$$\frac{dS_t}{S_t} = (r-q)dt + \sigma dW_t$$

European option prices are computed via:

- **BSM closed-form**: $C = S_0 e^{-qT}N(d_1) - Ke^{-rT}N(d_2)$
- **Binomial lattice**: CRR model with $N$ time steps converging to BSM
- **Monte Carlo**: $\hat{V}_0 = e^{-rT}\frac{1}{M}\sum_{i=1}^M \Phi(S_T^{(i)})$

Implied volatility is recovered by solving $V_{\text{BSM}}(\sigma) - V_{\text{mkt}} = 0$ using Newton-Raphson with bisection fallback.

## Tests

```bash
pytest -v
```

Test coverage includes put-call parity, volatility monotonicity, binomial-BSM convergence, Monte Carlo confidence intervals, implied volatility recovery, and analytical-numerical Greeks consistency.

## Requirements

- numpy>=1.26
- pandas>=2.2
- scipy>=1.12
- yfinance>=0.2.58
- pandas-datareader>=0.10
- arch>=7.0
- matplotlib>=3.8
- pytest>=8.1

## License

MIT
