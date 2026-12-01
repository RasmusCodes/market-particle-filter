# 4. The bootstrap particle filter and its likelihood estimate

**Intuition.** Keep a cloud of $N$ guesses ("particles") of the hidden state. Move every guess forward with the
model's own dynamics, score it by how well it explains the new observation, and occasionally replace the cloud by a
fresh one drawn in proportion to the scores. The cloud *is* the posterior; the average score is the likelihood.

## Algorithm (with adaptive resampling)

At $t = 0$: draw $X_0^i \sim p_0$, weight $w_0^i = g_0(y_0 \mid X_0^i)$, normalize.
For $t = 1, \dots, T-1$:

1. If $\mathrm{ESS}(W_{t-1}) < \tau N$: draw ancestors $A^i$ by resampling, set $X_{t-1}^i \leftarrow X_{t-1}^{A^i}$ and $W_{t-1}^i \leftarrow 1/N$.
2. Propagate: $X_t^i \sim f_t(\cdot \mid X_{t-1}^i)$.
3. Reweight: $w_t^i = W_{t-1}^i \, g_t(y_t \mid X_t^i)$, then normalize $W_t^i = w_t^i / \sum_j w_t^j$.

Posterior summaries are weighted averages, $\widehat{\mathbb{E}}[\varphi(x_t) \mid y_{0:t}] = \sum_i W_t^i \varphi(X_t^i)$;
quantiles come from the weighted empirical CDF.

## Why it works: the prediction is a sample, the update is importance sampling

After step 2 the particles are (approximately) a sample from the predictive $p(x_t \mid y_{0:t-1})$, because each
was moved by the true transition density from a sample of the previous filtering distribution: this is the
Chapman-Kolmogorov integral done by Monte Carlo. Step 3 is importance sampling with the prediction as proposal and
the posterior as target: by Bayes' rule the ratio target/proposal is proportional to $g_t(y_t \mid x_t)$.

## The likelihood estimate

The predictive likelihood is an expectation under the prediction,
$p(y_t \mid y_{0:t-1}) = \int g_t(y_t \mid x_t) \, p(x_t \mid y_{0:t-1}) \, dx_t$, so its estimate is the weighted average score:

$$\widehat{p}(y_t \mid y_{0:t-1}) = \sum_{i=1}^N W_{t-1}^i \, g_t(y_t \mid X_t^i), \qquad \widehat{p}(y_{0:T-1}) = \prod_{t=0}^{T-1} \widehat{p}(y_t \mid y_{0:t-1}).$$

In log space, $\log \widehat{p}(y_t \mid y_{0:t-1}) = \log \sum_i \exp(\log W_{t-1}^i + \log g_t(y_t \mid X_t^i))$, computed
with the max-shift of section 2.

**Unbiasedness (Del Moral 2004).** For any $N \ge 1$ and fixed resampling times, $\mathbb{E}[\widehat{p}(y_{0:T-1})] = p(y_{0:T-1})$.
Sketch: condition on the particles at $t-1$; the expected score of a propagated particle is the predictive
likelihood times the incoming weight, and resampling preserves weights in expectation, so the expectations telescope
through the product. The logarithm is concave, so by Jensen $\mathbb{E}[\log \widehat{p}] \le \log p$; with
$\log \widehat{p} \approx \mathcal{N}(\log p - \sigma^2/2, \sigma^2)$ (a CLT result) the bias is about $-\sigma^2/2$.
E1 measures $\sigma$ against the exact Kalman likelihood: it grows like $\sqrt{T/N}$, so keeping $\sigma \approx 1$
requires $N$ proportional to $T$.

## Monte Carlo error

For fixed $t$, $\sqrt{N}\,(\widehat{\mathbb{E}}[\varphi] - \mathbb{E}[\varphi]) \to \mathcal{N}(0, \sigma_t^2(\varphi))$
(Chopin 2004). Under mixing conditions on the dynamics $\sigma_t^2$ stays bounded in $t$: the filter forgets its
past errors. E1 confirms the $N^{-1/2}$ rate (fitted slope about $-0.5$) against the exact answer.

## Path degeneracy and delayed observations

Each particle has a unique ancestry. Store the ancestor indices and today's particles can be traced back: their
lineages coalesce, so the particle approximation of $p(x_{t-L} \mid y_{0:t})$ uses few distinct values when $L$ is
large. This implementation handles a delayed observation $y_t$ about $x_{t-L}$ by keeping each particle's last $L$
ancestral states in a buffer that is resampled together with the particles, and weighting by
$g_t(y_t \mid x_{t-L}^{(i)})$ evaluated on the particle's own ancestor. It is exact in the limit $N \to \infty$; at
finite $N$ its accuracy decays with $L$ (E2: a precise channel delayed 40 steps gives about six times the error of
the same channel without delay; E8: a quarterly revenue figure that averages 13 weeks and arrives up to 16 weeks
late is filtered worse by particles than by the exact state-augmented Kalman filter).

## In this repository

- `src/marketpf/core/bootstrap.py` (`BootstrapFilter`): ESS-triggered resampling with any of the four schemes,
  log-space weights, likelihood increments, weighted quantiles, posterior functionals, genealogy and snapshots.
- `web/js/engine.js` is a line-by-line JavaScript port; with the shared counter-based random generator it reproduces
  the Python log-likelihood to about $10^{-13}$ (`web/tests.html`, 34 checks).
- Comparison with production code: `tests/test_against_libraries.py` runs the `particles` library's bootstrap filter
  on the same model and compares likelihood estimates statistically, and both against the exact Kalman likelihood.
