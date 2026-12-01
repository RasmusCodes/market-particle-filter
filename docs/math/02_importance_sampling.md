# 2. Importance sampling, weights and effective sample size

**Intuition.** We cannot sample from the posterior directly, but we can sample from something else (the prior, or
the prediction) and correct each sample by how much more or less likely the posterior makes it. The correction
factor is the importance weight. If a few samples carry all the weight, the sample is effectively tiny: the
effective sample size measures that.

## The identity

For a target density $\pi$ and a proposal $q$ with $q(x) > 0$ wherever $\pi(x) > 0$:

$$\mathbb{E}_{\pi}[\varphi(X)] = \int \varphi(x) \frac{\pi(x)}{q(x)} q(x) \, dx = \mathbb{E}_{q}[\varphi(X) \, w(X)], \qquad w(x) = \frac{\pi(x)}{q(x)}.$$

With $X^1, \dots, X^N \sim q$ independently, $\frac{1}{N} \sum_i \varphi(X^i) w(X^i)$ is unbiased.

## Self-normalized importance sampling

In filtering, $\pi$ is a posterior known only up to its normalizing constant: $\pi(x) = \gamma(x) / Z$ with
$Z = \int \gamma$ unknown. Then use unnormalized weights $w^i = \gamma(X^i) / q(X^i)$ and normalize:

$$W^i = \frac{w^i}{\sum_{j=1}^N w^j}, \qquad \widehat{\mathbb{E}}_\pi[\varphi] = \sum_{i=1}^N W^i \varphi(X^i), \qquad \widehat{Z} = \frac{1}{N} \sum_{i=1}^N w^i.$$

$\widehat{Z}$ is unbiased for $Z$; the ratio estimator is biased by $O(1/N)$ but consistent, with asymptotic
variance (delta method)

$$\mathrm{Var}\big(\widehat{\mathbb{E}}_\pi[\varphi]\big) \approx \frac{1}{N} \mathbb{E}_q\!\left[ \bar w(X)^2 \, (\varphi(X) - \mathbb{E}_\pi \varphi)^2 \right], \qquad \bar w = \pi / q.$$

## Effective sample size

Compare that variance with the variance $\mathrm{Var}_\pi(\varphi)/N_{\mathrm{eff}}$ of $N_{\mathrm{eff}}$ direct
draws from $\pi$. Kong (1992) approximates, for slowly varying $\varphi$,
$\mathbb{E}_q[\bar w^2 (\varphi - \mathbb{E}\varphi)^2] \approx \mathbb{E}_q[\bar w^2] \mathrm{Var}_\pi(\varphi)$, so

$$N_{\mathrm{eff}} \approx \frac{N}{\mathbb{E}_q[\bar w^2]} = \frac{N}{1 + \mathrm{Var}_q(\bar w)} \quad \Longrightarrow \quad \widehat{\mathrm{ESS}} = \frac{\left(\sum_i w^i\right)^2}{\sum_i (w^i)^2} = \frac{1}{\sum_i (W^i)^2}.$$

ESS runs from 1 (one particle carries everything) to $N$ (equal weights). $N/\mathrm{ESS} - 1$ is the squared
coefficient of variation of the weights. The terminal's laboratory plots ESS/N at every step.

## How many samples does importance sampling need?

Chatterjee and Diaconis (2018): the sample size needed is roughly $N \approx \exp(D_{\mathrm{KL}}(\pi \Vert q))$.
In filtering the proposal is the prediction and the target the posterior, so the KL divergence measures how much
one observation teaches. Experiment E1 measures it exactly in the Gaussian case: with observation noise 1/30 of the
state noise each observation carries 3.5 nats, and the particle count needed for a 5% error explodes.

## Numerical stability: work in logs

Likelihoods of informative observations underflow: a Gaussian with standard deviation 0.01 evaluated 0.5 away is
$e^{-1250}$, zero in double precision, for *every* particle, and $w / \sum w$ becomes $0/0$. Subtracting the
largest log-weight first is exact algebra and cannot overflow:

$$W^i = \frac{\exp(\ell^i - m)}{\sum_j \exp(\ell^j - m)}, \qquad m = \max_j \ell^j, \qquad \log \sum_j e^{\ell^j} = m + \log \sum_j e^{\ell^j - m}.$$

At least one term of the denominator is exactly 1. The particle filter also keeps the normalized log-weights
$\ell^i - \log \sum_j e^{\ell^j}$ rather than $\log W^i$, so weights that underflow to 0 keep their (very negative)
log value.

## Known answer to test against

For $\pi = \mathcal{N}(\mu, s^2)$ and $q = \mathcal{N}(0, 1)$ the normalized weights, the IS mean and the exact ESS
limit $N / \mathbb{E}_q[\bar w^2]$ are available in closed form; `tests/test_weights.py` checks the implementation,
including the underflow case with log-weights near $-10^4$.

**Code:** `src/marketpf/core/weights.py` (`log_normalize`, `ess`, `ess_from_log`, `weight_diagnostics`).
