# 11. Sequential likelihood estimation and honest evaluation

## Parameters from the filter's likelihood

Every filter here returns $\log \widehat{p}(y_{0:T-1} \mid \theta)$ as a sum of predictive log-likelihoods.

- **Linear Gaussian (or Gaussian version of a model):** the Kalman likelihood is exact and smooth in $\theta$;
  maximize it with Nelder-Mead on a transformed scale (log for variances, logit for persistences). The fair-value
  model is fitted this way, pooled over 53 companies.
- **Nonlinear models:** the particle estimate is noisy and, because of resampling, not even continuous in $\theta$.
  Fixing the random numbers across evaluations (*common random numbers*: the same seed for every $\theta$) removes
  most of the noise between nearby $\theta$, which is enough for a derivative-free optimizer started at a good point
  (E6 starts the stochastic-volatility fit at the QML Kalman estimate). For full Bayesian inference the unbiased
  likelihood estimate can be used inside Metropolis-Hastings (particle marginal MH, Andrieu, Doucet and Holenstein
  2010), which needs $\mathrm{sd}(\log \widehat p) \approx 1$, hence $N \propto T$ (E1).

## Rules every experiment follows

1. **Chronological splits.** Parameters are estimated on an early window and frozen; scores are computed only on a
   later window (E6: 1963-2004 vs 2005-2026; E7: 2008-2015 vs 2019-2026; E8: 2005-2016 vs 2019-2026).
2. **Point-in-time inputs.** Every real observation enters at its availability timestamp (section 1); vintages
   (ALFRED) are first releases, not today's revised values; company fundamentals are the values first filed with
   the SEC, from the filing's acceptance time, not a vendor's restated history; universes are formed at a fixed past
   date and keep the companies that were later acquired or delisted. A forecast of a number is made before the
   number's *first* public disclosure (an earnings announcement can precede the filing by weeks).
3. **Simple baselines.** Random walk, AR(1), GARCH(1,1), EWMA: a model that cannot beat these out of sample has not
   earned its complexity.
4. **Uncertainty.** Diebold-Mariano tests with Newey-West variances on date-averaged loss differences (losses of
   companies on the same date are correlated); replicate runs for Monte Carlo error; 90% or 80% interval coverage.
   When several configurations are tested against the same baseline, Holm's step-down adjustment controls the
   chance of any false "beats the baseline": sort the $m$ p-values, multiply the $k$-th smallest by $m-k+1$, keep
   the running maximum (E8 tests ten configurations, so one p below 0.05 is roughly what chance alone delivers).
5. **Costs.** Where a trading rule is evaluated (E7's value-gap quintile spread) it is reported gross and after 40 bp
   per rebalance.
6. **Failures are results.** Each experiment lists what did not work and any model revision made after a
   development run, together with the original specification's results.

## Scoring rules

For a predictive distribution $F$ and outcome $y$:

$$\text{CRPS}(F, y) = \mathbb{E}_F |X - y| - \tfrac12 \mathbb{E}_F |X - X'|, \qquad \text{CRPS}(\mathcal{N}(\mu, s^2), y) = s \left[ z (2\Phi(z) - 1) + 2 \varphi(z) - \tfrac{1}{\sqrt\pi} \right],$$

with $z = (y - \mu)/s$ (Gneiting and Raftery 2007). For a weighted particle sample the first term is a weighted
mean and the second is computed in $O(N \log N)$ from the sorted sample. The log score is
$\log f(y)$; both are proper (the true distribution minimizes the expected score).

**Code:** `src/marketpf/core/diagnostics.py` (PIT test, coverage, weighted CRPS, Gaussian CRPS, Diebold-Mariano),
`src/marketpf/apps/fair_value.py` (`fit_gaussian_mle`), `src/marketpf/experiments/common.py` (provenance and
standardized result files).
