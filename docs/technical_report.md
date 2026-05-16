# Technical Report: Derivatives Pricing Engine

## 1. Problem statement

The objective of this project is to build a pricing and risk engine for European options that is mathematically transparent, numerically stable, and empirically testable on real market data. The implementation combines three model classes:

- Black-Scholes-Merton closed-form valuation,
- binomial lattice valuation (CRR),
- Monte Carlo valuation under geometric Brownian motion.

The broader purpose is to create a defensible quant workflow where assumptions, model limits, and implementation trade-offs are visible and auditable.

## 2. Mathematical framework

### 2.1 Risk-neutral dynamics

Under the risk-neutral measure, the underlying with continuous dividend yield $q$ follows:

$$
\frac{dS_t}{S_t} = (r-q)dt + \sigma dW_t.
$$

For a European payoff $\Phi(S_T)$, valuation is:

$$
V_0 = e^{-rT}\,\mathbb{E}^{\mathbb{Q}}[\Phi(S_T)].
$$

### 2.2 Closed-form BSM

For calls and puts:

$$
C = S_0 e^{-qT}N(d_1) - K e^{-rT}N(d_2),
$$
$$
P = K e^{-rT}N(-d_2) - S_0 e^{-qT}N(-d_1),
$$

with

$$
d_1 = \frac{\ln(S_0/K) + (r-q+\tfrac{1}{2}\sigma^2)T}{\sigma\sqrt{T}},
\quad d_2 = d_1 - \sigma\sqrt{T}.
$$

Greeks are computed analytically where available and cross-validated numerically with central finite differences.

### 2.3 Binomial lattice (CRR)

The CRR model discretizes time with $\Delta t=T/N$, up/down moves

$$
u = e^{\sigma\sqrt{\Delta t}}, \quad d = 1/u,
$$

and risk-neutral probability

$$
p = \frac{e^{(r-q)\Delta t}-d}{u-d}.
$$

As $N\to\infty$, the lattice price converges to BSM under regularity conditions. This convergence is used as a numerical verification target.

### 2.4 Monte Carlo valuation

Terminal paths are simulated via exact GBM discretization:

$$
S_T = S_0\exp\left((r-q-\tfrac{1}{2}\sigma^2)T + \sigma\sqrt{T}Z\right), \quad Z\sim\mathcal{N}(0,1).
$$

Estimator:

$$
\hat{V}_0 = e^{-rT}\frac{1}{M}\sum_{i=1}^M \Phi(S_T^{(i)}).
$$

Antithetic variates reduce variance. Confidence intervals are computed from the standard error, and the expected contraction rate of estimator noise is $O(M^{-1/2})$.

## 3. Implied volatility inversion

Observed option prices are mapped into implied volatility $\hat{\sigma}$ by solving

$$
V_{\text{BSM}}(\sigma) - V_{\text{mkt}} = 0.
$$

Two-stage solver:

- Newton-Raphson for fast local convergence,
- bisection fallback for global robustness when Vega is too small or Newton diverges.

The fallback policy prevents unstable behavior in low-Vega regimes such as deep ITM/OTM or near-expiry options.

## 4. Volatility forecasting

Historical return series are modeled via GARCH(1,1):

$$
\sigma_t^2 = \omega + \alpha\epsilon_{t-1}^2 + \beta\sigma_{t-1}^2.
$$

One-step-ahead conditional variance forecasts are converted to annualized volatility and used as a candidate input for pricing. This allows empirical comparison between:

- implied-vol based pricing,
- historical-vol based pricing,
- GARCH-forecast-vol based pricing.

## 5. Data methodology

- Underlyings: large-cap equities and index proxy instruments from Yahoo Finance.
- Risk-free proxy: FRED short-rate series (e.g., DTB3).
- Option chains: Yahoo option snapshots for selected expiries.

Cleaning and filtering (next implementation stage) should include:

- bid/ask midpoint construction,
- stale quote filters,
- liquidity thresholds by open interest/volume,
- maturity and moneyness bucketing,
- no-arbitrage sanity checks.

## 6. Verification design

Current test suite validates:

- put-call parity with dividends,
- monotonicity in volatility,
- binomial closeness to BSM for large step counts,
- Monte Carlo confidence interval coverage,
- implied-volatility recovery from synthetic prices,
- analytical-vs-numerical Greeks consistency.

This test philosophy is intentionally mathematical first: every implementation block is paired with a theorem-level property or known asymptotic behavior.

## 7. Engineering choices

- Package-first architecture (`src/` layout) for clean imports and testability.
- Typed APIs and explicit parameter validation for safety.
- Reproducibility emphasis: conda base runtime, deterministic seeds in MC, and script-level execution paths.

## 8. Limitations and extension path

Current baseline excludes:

- American options and early-exercise features,
- stochastic volatility (Heston/SABR) calibration,
- jump diffusion,
- transaction cost-aware hedging and execution effects.

Natural next extensions are local/stochastic volatility calibration, robust surface smoothing, and hedging PnL attribution under model misspecification.

## 9. Interview defense narrative

From a hiring perspective, the strongest signal of this project is not that it prices vanilla options, but that it demonstrates disciplined quant practice:

- model assumptions are explicit,
- numerical failure modes are handled,
- outputs are tested against theoretical identities,
- volatility modeling is connected to data and forecasting,
- implementation quality supports reproducibility and extension.

This makes the project suitable as a technical interview deep dive for quant analyst and quantitative research-adjacent roles.
