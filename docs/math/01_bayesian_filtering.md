# 1. Bayesian filtering

**Intuition.** A hidden quantity (fair value, volatility, demand) moves over time; we see only noisy readings of
it. Filtering means carrying a full probability distribution over the hidden quantity forward in time: *predict*
where it has moved, then *correct* the prediction with each new reading. Everything else in this project is a way
of computing these two steps when they have no closed form.

## The model

A state-space model has a hidden Markov state $x_t$ and observations $y_t$:

$$x_0 \sim p_0(x_0), \qquad x_t \mid x_{t-1} \sim f_t(x_t \mid x_{t-1}), \qquad y_t \mid x_t \sim g_t(y_t \mid x_t).$$

Two conditional-independence assumptions do all the work: given $x_{t-1}$, the new state does not depend on older
states or observations, and given $x_t$, the observation $y_t$ does not depend on anything else.

## Deriving the recursion

Write $y_{0:t} = (y_0, \dots, y_t)$. Suppose we know the filtering distribution $p(x_{t-1} \mid y_{0:t-1})$.

**Step 1, predict (Chapman-Kolmogorov).** Marginalize the previous state out of the joint distribution and use
the Markov property $p(x_t \mid x_{t-1}, y_{0:t-1}) = f_t(x_t \mid x_{t-1})$:

$$p(x_t \mid y_{0:t-1}) = \int f_t(x_t \mid x_{t-1}) \, p(x_{t-1} \mid y_{0:t-1}) \, dx_{t-1}.$$

**Step 2, update (Bayes' rule).** Condition on the new observation, using $p(y_t \mid x_t, y_{0:t-1}) = g_t(y_t \mid x_t)$:

$$p(x_t \mid y_{0:t}) = \frac{g_t(y_t \mid x_t) \, p(x_t \mid y_{0:t-1})}{p(y_t \mid y_{0:t-1})}.$$

**Step 3, the normalizing constant is the predictive likelihood.**

$$p(y_t \mid y_{0:t-1}) = \int g_t(y_t \mid x_t) \, p(x_t \mid y_{0:t-1}) \, dx_t.$$

Multiplying these over time gives the likelihood of the whole series by the chain rule of probability:

$$p(y_{0:T-1}) = p(y_0) \prod_{t=1}^{T-1} p(y_t \mid y_{0:t-1}), \qquad \log p(y_{0:T-1}) = \sum_{t=0}^{T-1} \log p(y_t \mid y_{0:t-1}).$$

This "prediction-error decomposition" is what makes parameter estimation possible: a filter that computes the
predictive likelihood at every step also computes the likelihood of the parameters.

## When can the integrals be computed?

| Model | Filtering distribution | Algorithm |
|---|---|---|
| linear dynamics, Gaussian noise | Gaussian, exactly | Kalman filter (section 5) |
| finite number of states | a probability vector | hidden-Markov-model forward recursion |
| anything else | no closed form | approximations: EKF/UKF (local Gaussian), particle filters (Monte Carlo) |

Nonlinear observation functions (a stock price that is a call option on firm assets), heavy-tailed noise (outliers),
jumps and regime changes all fall in the last row. The particle filter replaces the distributions by weighted
samples and the integrals by sums: sections 2 to 4.

## Missing and delayed observations

*Missing.* If $y_t$ is not observed, the update multiplies by a constant ($g_t \equiv 1$): the filter only predicts.
This is the exact Bayesian answer when the missingness does not depend on the hidden value.

*Delayed.* A figure about period $s$ that is published at $t > s$ is an observation of a *lagged* state,
$g_t(y_t \mid x_{t-L})$ with $L = t - s$. The recursion stays valid if the state is augmented with its own past,
$z_t = (x_t, x_{t-1}, \dots, x_{t-L})$, which is exactly what the Kalman filter does here; the particle filter keeps
each particle's ancestral states instead (section 4).

## In this repository

- Interface every filter uses: `src/marketpf/core/ssm.py` (`sample_initial`, `sample_transition`, `log_likelihood`).
- Observation timing: `src/marketpf/data/schema.py` stores each value with `source_time` (what it refers to) and
  `available_time` (when it became public); the weekly panels (`apps/panel.py`) place it at its availability step.
