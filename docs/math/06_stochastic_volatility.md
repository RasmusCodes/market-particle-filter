# 6. Latent volatility: stochastic volatility, its Kalman approximation and GARCH

**Intuition.** Returns are observed; how risky the market is at each moment is not. Stochastic volatility lets the
log-variance wander as its own random process, so it is a hidden state seen through the size of returns. The
observation is nonlinear in the state (the state sets the *variance* of the observation), which is why no Kalman
filter is exact here.

## The model

$$h_t = \mu + \phi (h_{t-1} - \mu) + \sigma \eta_t, \qquad r_t = e^{h_t/2} \varepsilon_t, \qquad h_0 \sim \mathcal{N}\!\left(\mu, \frac{\sigma^2}{1-\phi^2}\right),$$

with $\eta_t, \varepsilon_t$ independent standard normal, or $\varepsilon_t$ a Student-t scaled to unit variance,
$\varepsilon_t = \sqrt{(\nu-2)/\nu} \, T_\nu$. The particle filter only needs to simulate $h_t$ and evaluate

$$\log g(r_t \mid h_t) = -\tfrac12 \left( \log 2\pi + h_t + r_t^2 e^{-h_t} \right).$$

## The Kalman workaround and why it is only approximate

Square and take logs: $\log r_t^2 = h_t + \log \varepsilon_t^2$. This *is* linear in $h_t$, but the noise is a
log-chi-square variable. Its moments follow from $\mathbb{E}[\log \chi^2_1] = \psi(1/2) + \log 2$ and
$\mathrm{Var}[\log \chi^2_1] = \psi'(1/2) = \pi^2/2$:

$$\mathbb{E}[\log \varepsilon^2] = -1.2704, \qquad \mathrm{Var}[\log \varepsilon^2] = \pi^2/2 = 4.9348.$$

Harvey, Ruiz and Shephard (1994) run a Kalman filter that treats this noise as Gaussian with those moments
(quasi-maximum likelihood). The log-chi-square density has a long left tail: a near-zero return produces a hugely
negative $\log r^2$ that the Gaussian approximation reads as a strong signal of low volatility. A small offset,
$\log(r^2 + c)$ with $c = 10^{-4} \mathrm{Var}(r)$, keeps zero returns finite. The QML likelihood is the likelihood of
$\log r^2$ under the wrong noise law, not the model's likelihood.

## GARCH(1,1), the baseline to beat

$$s^2_{t+1} = \omega + \alpha r_t^2 + \beta s_t^2, \qquad r_t \mid \mathcal{F}_{t-1} \sim \mathcal{N}(0, s_t^2).$$

Volatility is a deterministic function of past returns, so the likelihood is available exactly and fitting is a
small optimization; SV adds a second source of randomness and needs filtering. EWMA is GARCH with $\omega = 0$,
$\alpha = 1 - \lambda$, $\beta = \lambda$.

## How the forecasts are judged

- **Log score:** $\log p(r_{t+1} \mid r_{0:t})$, the density each model assigned to what happened. For the particle
  filter this is exactly the likelihood increment; for the QML filter it is
  $\int \mathcal{N}(r; 0, e^h) \, \mathcal{N}(h; m^-, P^-) \, dh$ by Gauss-Hermite quadrature.
- **QLIKE:** $r^2 / \hat s^2 - \log(r^2/\hat s^2) - 1$. Patton (2011) shows it ranks variance forecasts correctly even
  though $r^2$ is a noisy proxy of the true variance.
- **PIT:** $u_t = F(r_t \mid r_{0:t-1})$ should be uniform; coverage of 90% intervals checks the tails.
- **Diebold-Mariano:** a t-test on the time series of loss differences with a Newey-West variance.

E6 runs all of these on 63 years of daily US market returns, parameters estimated on 1963-2004 and frozen, scored
one day ahead on 2005-2026.

**Code:** `src/marketpf/models/stochastic_vol.py`, `src/marketpf/models/garch.py`, `src/marketpf/experiments/e6_volatility.py`.
