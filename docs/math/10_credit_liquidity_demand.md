# 10. Latent credit risk, liquidity and demand

## Credit risk: Merton's model observed through noisy equity

The firm's assets $V_t$ are not traded. Equity is a call option on the assets with the debt $D$ as strike
(Merton 1974). With $v_t = \log V_t$ following geometric Brownian motion and a trading-noise term $\delta$:

$$v_t = v_{t-1} + (\mu - \tfrac12 \sigma_A^2) \Delta + \sigma_A \sqrt{\Delta} \, \varepsilon_t, \qquad \log E_t = \log C(e^{v_t}; D_t, r_t, \tau, \sigma_A) + \delta \eta_t,$$

$$C(V) = V \Phi(d_1) - D e^{-r\tau} \Phi(d_2), \qquad d_1 = \frac{\log(V/D) + (r + \sigma_A^2/2)\tau}{\sigma_A \sqrt{\tau}}, \quad d_2 = d_1 - \sigma_A \sqrt\tau.$$

The observation is convex in the state and flattens toward zero as $V$ approaches $D$: a nonlinear filtering
problem (Duan and Fulop 2009 estimated it with a particle filter). Credit risk is a functional of the posterior:

$$DD_t = \frac{v_t - \log D_t + (\mu - \sigma_A^2/2)\tau}{\sigma_A \sqrt\tau}, \qquad PD_t = \Phi(-DD_t),$$

so the filter reports $\widehat{PD}_t = \sum_i W_t^i \Phi(-DD_t^i)$ with credible intervals instead of a point estimate.

**Numerics.** $\log C$ is computed as $\log V + \log\Phi(d_1) + \log(1 - D e^{-r\tau}\Phi(d_2) / (V \Phi(d_1)))$ with
`log_ndtr`, which stays accurate deep out of the money where both terms are tiny.

**Estimating $\sigma_A$ and $\delta$ by the filter's own likelihood.** Experiment E9 profiles the particle
log-likelihood $\log \widehat p(y_{0:T-1} \mid \sigma_A, \delta)$ over a grid with common random numbers on Wolfspeed's
2018-2021 equity values, then filters 2018-2025 with the maximizing values. Compared with the textbook deterministic
inversion (solve $E_t = C(V_t)$ week by week), the filter adds a posterior band to the default probability: equity is
a tiny call on the assets when the firm is distressed, so small equity moves imply large moves in $V$. It is a
single-company case study with a known outcome, not a test of default prediction.

## Liquidity as a latent factor

Market liquidity has no single measure. A latent log-liquidity $\lambda_t$ (AR(1)) can be observed through several
channels at once: log quoted spread, log Amihud illiquidity $|r_t| / \text{dollar volume}_t$ and log turnover, each
$y_{k,t} = a_k + b_k \lambda_t + e_{k,t}$ with heavy-tailed errors (single days are noisy, some days missing). It is a
direct instance of the multi-channel model of section 8.

## Demand strength

The demand application (E8) uses a weekly state $d_t$, the year-on-year log growth of underlying demand, AR(1)
around a company mean, observed through six channels:

| channel | measurement | timing |
|---|---|---|
| reported revenue growth | average of $d$ over the 13 weeks of the fiscal quarter | first-reported value at the 10-Q/10-K acceptance (SEC), 1-16 weeks after the quarter |
| industry production growth | $a + b \cdot$ (average of $d$ over the month) | ALFRED first release, ~2-3 weeks after the month |
| peers' revenue growth | $a + b \cdot$ (average of $d$ over their quarter) | peers' filing times |
| EPS-consensus revisions / price | $b (d_t - d_{t-4})$ | monthly I/B/E/S snapshot |
| Wikipedia attention growth | $a + b \cdot$ (average of $d$ over the month) | month end + 2 days |
| weekly excess stock return | $b (d_t - d_{t-1})$ | weekly close |

Loadings and noise scales come from regressions on a training window only. The nowcast of a quarter's revenue
growth is the posterior mean of the revenue channel's signal at the step before the number's first public
disclosure: the earnings announcement when it precedes the filing (it usually does, by a median of about six
days and up to several weeks), otherwise the filing. If the delay from quarter end to that step is $L$ weeks, the
quarter's 13 weeks sit at lags $L-1, \dots, L+11$ of the state at the origin, so the nowcast is
$\tfrac{1}{13}\sum_{l=L-1}^{L+11} \mathbb{E}[d_{o-l} \mid y_{1:o}]$, a smoothing quantity that the Kalman filter
computes exactly through the augmented state and the particle filter only through its particles' ancestry.

**Code:** `src/marketpf/models/credit.py`, `models/multichannel.py`, `apps/demand.py`, `experiments/e8_demand.py`.
