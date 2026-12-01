# 7. Heavy tails, outliers and jumps

**Intuition.** A Gaussian model believes a 10-standard-deviation reading is practically impossible, so when one
arrives it concludes the hidden value must have moved: the filter jumps toward the outlier. A heavy-tailed model
keeps "the reading is wrong" as a live possibility and moves only a bounded amount. Jumps are the mirror image: the
*state* sometimes moves a lot, and the filter has to be able to believe it quickly.

## Influence of one observation

For the update of the mean with observation density $g(y \mid x) = s^{-1} \rho((y - x)/s)$, the posterior mean moves in
the direction of the score $-\partial \log g / \partial x \propto \psi(z) = -\rho'(z)/\rho(z)$, $z = (y - x)/s$:

| noise | $\psi(z)$ | effect of a huge residual |
|---|---|---|
| Gaussian | $z$ | unbounded: the Kalman update is linear in $y$ |
| Laplace | $\mathrm{sign}(z)$ | bounded |
| Student-t($\nu$) | $(\nu+1) z / (\nu + z^2)$ | *redescending*: tends to 0, the outlier is ignored |

## The Student-t as a scale mixture

$y = x + s \, \varepsilon / \sqrt{\lambda}$ with $\varepsilon \sim \mathcal{N}(0,1)$ and $\lambda \sim \mathrm{Gamma}(\nu/2, \nu/2)$
integrates to a Student-t: an observation is Gaussian with a random precision, and an outlier is explained by a
small $\lambda$. Its log density, used by every heavy-tailed channel here, is

$$\log g = \log \Gamma\!\left(\tfrac{\nu+1}{2}\right) - \log \Gamma\!\left(\tfrac{\nu}{2}\right) - \tfrac12 \log(\nu \pi) - \log s - \tfrac{\nu+1}{2} \log\!\left(1 + \tfrac{z^2}{\nu}\right).$$

The explicit outlier model $(1 - \epsilon) \mathcal{N}(0, s^2) + \epsilon \, \mathcal{N}(0, (k s)^2)$ is evaluated with the
log-sum-exp of its two components.

## Particles do not buy robustness; the likelihood does

E3 runs a Kalman filter, a Gaussian particle filter, a Student-t particle filter and a mixture particle filter on
identical contaminated data. The Gaussian particle filter targets the same (wrong) posterior as the Kalman filter.
Where it seems to do better, its weights have collapsed onto the few particles nearest the outlier: a Monte Carlo
failure that happens to look robust. Persistent contradictions (a broken feed for 15 steps) are eventually believed
by every model; heavy tails only delay it.

## Jump diffusion

$$x_t = x_{t-1} + \mu + \sigma \varepsilon_t + B_t J_t, \qquad B_t \sim \mathrm{Bernoulli}(p), \quad J_t \sim \mathcal{N}(\mu_J, \sigma_J^2).$$

The transition density is a two-component mixture. The particle filter just simulates it (three random draws per
particle and step) and carries $B_t$ in the state, so $\widehat{P}(B_t = 1 \mid y_{0:t}) = \sum_i W_t^i B_t^i$ is the
filtered jump probability. A Kalman filter can only match the increment's first two moments,

$$\mathbb{E}[\Delta x] = \mu + p \mu_J, \qquad \mathrm{Var}[\Delta x] = \sigma^2 + p (\sigma_J^2 + \mu_J^2) - p^2 \mu_J^2,$$

which spreads the jump variance over every step: slow after real jumps, jumpy on calm days. E4 sweeps $p$ and
measures the cost.

**Code:** `src/marketpf/models/densities.py`, `models/heavy_tailed.py`, `models/jump_diffusion.py`;
experiments E3 and E4.
