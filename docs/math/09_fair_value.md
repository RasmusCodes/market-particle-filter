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

The *testable* implication of the model is its price forecast: $\mathbb{E}[p_{t+h}] = (1 - \phi^h)\,\mathbb{E}[v_t] + \phi^h p_t + g h$
with variance $(1-\phi^h)^2 \mathrm{Var}(v_t) + h \sigma_v^2 + \sigma_m^2 (1 - \phi^{2h})/(1 - \phi^2)$. E7 scores it out of
sample (2019-2026) against a random walk, and checks whether the value gap ranks future returns. Read the showcase
posteriors in the terminal together with those results.

**Code:** `src/marketpf/apps/fair_value.py`, `src/marketpf/apps/panel.py`, `src/marketpf/experiments/e7_fair_value.py`.
