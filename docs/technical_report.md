# Technical report

This note records the pricing identities used in the library and the empirical checks around a cleaned option chain.

## Risk-neutral inputs

The spot follows

\[
\frac{dS_t}{S_t} = (r(T)-q(T))\,dt + \sigma\,dW_t^{\mathbb Q}.
\]

\(r(T)\) is interpolated from continuously compounded Treasury yields. CBOE Yahoo prints at `^IRX`, `^FVX`, and `^TNX` are converted with \(r = \ln(1 + y)\), treating a quote above 20 as a yield times ten. If those prints are missing, the same tenors are read from the FRED CSV endpoint (`DGS3MO`, `DGS5`, `DGS10`).

For each expiry, liquid pairs with \(K/S_0 \in [0.94, 1.06]\) and bid at least 0.15 give

\[
\hat F_0(T) = K + e^{r(T)T}\big(C_{\mathrm{mid}}(K) - P_{\mathrm{mid}}(K)\big),
\]

\[
\hat q(T) = r(T) - \frac{1}{T}\ln\frac{\hat F_0(T)}{S_0}.
\]

Weights are the inverse of the summed relative bid-ask spreads. Trailing dividend yield is not used: the forward absorbs discrete dividends, repo, and borrow so that calls and puts share one implied-volatility curve.

Quotes are the bid-ask midpoint. Rows with a non-positive bid, a crossed market, open interest below 10, or relative spread above 40 percent are dropped. After \(q(T)\) is known, a mid outside the European static bounds is dropped as well.

## Cross-Greeks

With \(\phi\) the standard normal density and \(\mathcal V\) vega,

\[
\mathrm{Vanna} = -e^{-qT}\phi(d_1)\frac{d_2}{\sigma}, \qquad
\mathrm{Volga} = \mathcal V \frac{d_1 d_2}{\sigma}, \qquad
\mathrm{Charm} = -\frac{\partial \Delta}{\partial T}.
\]

Theta in the code is calendar theta \(\partial V/\partial t = -\partial V/\partial T\). Numerical theta is a central difference when maturity exceeds two time steps. The spot bump is \(\max(10^{-4} S, 10^{-4})\), so a 0.01 bump is not applied to an index level near 5500.

## Trees and simulation

The CRR tree is vectorized. American exercise replaces the continuation value with the intrinsic value when that is larger. Richardson extrapolation is \(2V(2N) - V(N)\).

Antithetic Monte Carlo averages each pair before estimating the standard error:

\[
\hat\mu = \frac{1}{M}\sum_{i=1}^{M}\bar Y_i, \qquad
\mathrm{SE} = s_{\bar Y}/\sqrt{M}, \qquad
\bar Y_i = \tfrac12(Y_i^+ + Y_i^-).
\]

A control variate subtracts a multiple of a quantity with a known mean: the discounted terminal spot for vanillas, and the Kemna-Vorst geometric Asian for the arithmetic Asian. The variance reduction factor is the ratio of sample variances before and after that subtraction. Barrier prices in closed form cover the down-and-out call with barrier at or below the strike; the Monte Carlo barrier pricer is discretely monitored.

## Smiles, variance, and hedging

Raw SVI total variance is

\[
w(k) = a + b\left(\rho(k-m) + \sqrt{(k-m)^2 + \sigma^2}\right), \quad k = \ln(K/F_0).
\]

Butterfly arbitrage is a negative Durrleman density \(g(k)\). Calendar arbitrage is \(w(k, T_2) < w(k, T_1)\) for \(T_2 > T_1\). SABR uses Hagan's 2002 expansion with beta fixed.

GJR-GARCH(1,1,1) is

\[
h_t = \omega + (\alpha + \gamma 1_{\{\epsilon_{t-1}<0\}})\epsilon_{t-1}^2 + \beta h_{t-1}.
\]

The volatility risk premium reported by the pipeline is front-month ATM implied volatility minus Yang-Zhang realized volatility on the trailing OHLC window. Close-to-close, Parkinson, and Garman-Klass estimators are available beside it.

A short option hedged with \(\Delta\) shares has incremental profit, before costs,

\[
\Delta \mathrm{PnL} \approx -\tfrac12 \Gamma (\Delta S)^2 - \Theta\,\Delta t + \text{carry},
\]

where \(\Theta\) is calendar theta of the long option. The backtest accounts for cash interest, dividend yield, and proportional transaction costs. The residual is the gap between that decomposition and the mark-to-market of the cash, stock, and option.

## How to defend the design

Infer \(F_0\) and \(q\) from put-call parity because a trailing dividend yield misses ex-dividend dates, index financing, and borrow. The antithetic standard error has to be computed on pair averages; treating the two correlated draws as independent misstates the interval that the negative covariance was meant to shrink. Listed single-stock options are American, so a European implied volatility on a deep in-the-money put absorbs early-exercise value into volatility. Before treating a fitted smile as tradable, check \(g(k) \ge 0\) inside the slice and check that total variance does not fall in maturity.
