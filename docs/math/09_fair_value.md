# 9. A probabilistic fair-value estimator (and what it is not)

**Intuition.** Instead of one price target, keep a distribution over a latent value that price, analysts and
fundamentals all point at, each with its own noise and bias. Report the median, credible intervals, the probability
that the price is below it, and how the answer moves when a channel is removed. The value is only as meaningful
as the assumptions that tie the channels to it, which is why those assumptions are written out and tested.

## State and measurement equations (weekly)

States: log fair value $v_t$, a persistent analyst-target error $u_t$, a persistent anchor error $a_t$:

$$v_t = v_{t-1} + g + \sigma_v \varepsilon_t \;(+\text{jumps}), \qquad u_t = \psi u_{t-1} + \sigma_u \omega_t, \qquad a_t = \psi_a a_{t-1} + \sigma_a \zeta_t.$$

**Price.** The log price is $p_t = v_t + m_t$ with mean-reverting mispricing $m_t = \phi m_{t-1} + \sigma_m \eta_t$, $|\phi| < 1$.
Substituting $m = p - v$:

$$p_t - \phi p_{t-1} = v_t - \phi v_{t-1} + \sigma_m \eta_t .$$

Given the previous price (data), this is a linear channel in $(v_t, v_{t-1})$: taps $(0, 1)$ and $(1, -\phi)$ on $v$. The
first price is $p_0 = v_0 + m_0$ with $m_0$ at its stationary variance $\sigma_m^2/(1 - \phi^2)$. The shift by $\phi p_{t-1}$
has unit Jacobian, so the likelihood of the transformed data equals that of the prices.

**Analyst targets.** $\log TP_t = v_t + u_t + b_T + s_T \epsilon_t$: consensus 12-month targets are optimistic on
average ($b_T$) and their errors persist ($u_t$).

**Fundamental anchors.** $\log A_{k,t} = v_t + a_t + b_k + s_k \xi_{k,t}$ where
$A_{k,t}$ = (sales or earnings per share) times the company's own trailing five-year median multiple, observed only
at report dates. Algebraically $\log A = \log p + \mathrm{median}(\log \text{multiple}) - \log \text{multiple}_t$: the
price at which the stock would trade at its normal multiple.

## Identification: where the information comes from

With price alone, $v$ is identified only through the assumption that $m$ mean-reverts; if $\phi \to 1$ price says
nothing about $v$. Targets and anchors add information *only* through their assumed relation to $v$, and their
persistent errors limit how much (section 8). Change these assumptions and $v$ changes: $v$ is a model-implied
consensus value, not intrinsic value, and $p - v$ is not by itself a forecast.

## Outputs

From the weighted particles at date $t$:

- posterior median and 50/80/95% credible intervals of $e^{v_t}$;
- $P(p_t < V_t) = \sum_i W_t^i \, \mathbf{1}[v_t^i > p_t]$;
- scenario probabilities: simulate $v$ forward and decay $m$ at rate $\phi$ for 13, 26 and 52 weeks,
  $P(\text{price falls more than } d)$;
- channel sensitivity: leave-one-channel-out and noise-scale variants.

## Estimation and testing

The scales, persistences and biases are estimated by maximizing the exact Kalman likelihood of the Gaussian version,
pooled over companies, on 2008-2015 only. The particle filter then runs the heavy-tailed version (Student-t
mispricing, target and anchor errors) with those scales.

The optimizer matters here. Nelder-Mead on the 13 transformed parameters creeps along a long ridge in which the
mispricing persistence $\phi$ trades off against the fair-value and mispricing scales $\sigma_v$, $\sigma_m$: one
900-iteration pass on the first-reported data stopped 134 log-likelihood units short of where restarting the
simplex from its end point leads, with a different $\phi$. E7 therefore restarts the simplex from the best point
(600 iterations each) until a restart gains less than one unit, caches every pass, and evaluates the companies'
likelihoods in parallel processes whose per-company values are summed in a fixed order, so the optimization path is
identical to the serial one. The persistence decides what the model predicts: the forecast pulls the price toward
$\mathbb{E}[v_t]$ at rate $1 - \phi^h$, so a half-life of 32 weeks and one of 9 weeks give very different
13-week forecasts from the same posterior.

What the data say about $\phi$ depends on the anchors. On 2008-2015, Compustat's history (3,060 anchor observations)
puts the half-life at 32 weeks and the SEC first prints (1,357 anchors, because XBRL filing starts in 2009-2011) at
9 weeks, and each data set prefers its own estimate by more than 200 log-likelihood units. Under the slow estimate the
extra channels clearly improve the model's 13-week forecasts (t = -9.6); under the fast one they do not (nominally
worse, t = +2.2, but not significant once the 24 variant-horizon comparisons are Holm-adjusted), whichever data
source supplies the anchors in the test window (E7, table `parameter_sensitivity`). One channel at a time, the anchors
are what flips: they worsen the forecasts under the fast estimate (t = +7.9) and improve them under the slow one
(t = -3.9), while the targets make no significant difference under the fast estimate and, under the slow one, do as
well alone as both channels together (t = -9.7). The channel value is therefore a property of the fitted dynamics,
not of the data's quality, and neither version beats a random walk.

The *testable* implication of the model is its price forecast: $\mathbb{E}[p_{t+h}] = (1 - \phi^h)\,\mathbb{E}[v_t] + \phi^h p_t + g h$
with variance $(1-\phi^h)^2 \mathrm{Var}(v_t) + h \sigma_v^2 + \sigma_m^2 (1 - \phi^{2h})/(1 - \phi^2)$. E7 scores it out of
sample (2019-2026) against a random walk, and checks whether the value gap ranks future returns. Read the showcase
posteriors in the terminal together with those results.

**Code:** `src/marketpf/apps/fair_value.py`, `src/marketpf/apps/panel.py`, `src/marketpf/experiments/e7_fair_value.py`.
