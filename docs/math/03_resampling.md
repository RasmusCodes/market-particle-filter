# 3. Sequential importance sampling and resampling

**Intuition.** Apply importance sampling one observation at a time and the weights multiply up. After a few dozen
steps one particle holds almost all the weight: the others are spending computer time on regions the data ruled out.
Resampling throws the hopeless particles away and duplicates the promising ones, at the price of some extra noise.

## Sequential importance sampling (SIS)

Take the whole path $x_{0:t}$ as the object to sample, with target $\pi_t(x_{0:t}) \propto p(x_{0:t}, y_{0:t})$
and a proposal built step by step, $q_t(x_{0:t}) = q_{t-1}(x_{0:t-1}) \, q(x_t \mid x_{t-1})$. Because the joint density
factorizes as $p(x_{0:t}, y_{0:t}) = p(x_{0:t-1}, y_{0:t-1}) f_t(x_t \mid x_{t-1}) g_t(y_t \mid x_t)$, the weight updates
recursively:

$$w_t^i = w_{t-1}^i \cdot \frac{f_t(x_t^i \mid x_{t-1}^i) \, g_t(y_t \mid x_t^i)}{q(x_t^i \mid x_{t-1}^i)}.$$

With the dynamics as proposal ($q = f_t$, the *bootstrap* choice) this is simply $w_t^i = w_{t-1}^i \, g_t(y_t \mid x_t^i)$.

**Degeneracy.** The weights are a product of $t$ random factors, so their variance grows (typically
exponentially) with $t$, and ESS collapses toward 1. Experiment E2 shows it: never resampling with informative
observations gives a filter error of more than 25 posterior standard deviations.

## Resampling

Replace the weighted sample $\{(X^i, W^i)\}$ by $N$ equally weighted copies $X^{A^1}, \dots, X^{A^N}$, with ancestor
indices $A^n$ chosen so that the number of offspring $N^i = \#\{n : A^n = i\}$ satisfies

$$\mathbb{E}[N^i] = N W^i \qquad \text{(unbiasedness: weighted averages are preserved in expectation).}$$

All four schemes below are one inverse-CDF lookup on sorted uniforms $U_{(1)} \le \dots \le U_{(N)}$:

$$A^n = \min\{ i : C_i > U_{(n)} \}, \qquad C_i = W^1 + \dots + W^i,$$

computed in a single merge pass in $O(N)$ (or by binary search). They differ only in how the uniforms are drawn:

| scheme | uniforms | offspring variance |
|---|---|---|
| multinomial | order statistics of $N$ iid $U(0,1)$ | $N W^i (1 - W^i)$ |
| stratified | $U_{(n)} = (n - 1 + V_n)/N$, $V_n$ iid $U(0,1)$ | at most multinomial |
| systematic | $U_{(n)} = (n - 1 + V)/N$, one $V$ | $N^i \in \{\lfloor N W^i \rfloor, \lceil N W^i \rceil\}$ |
| residual | keep $\lfloor N W^i \rfloor$ copies, draw the rest multinomially | at most multinomial |

**Derivation for multinomial.** Each of the $N$ draws picks parent $i$ with probability $W^i$, so
$N^i \sim \mathrm{Binomial}(N, W^i)$, $\mathbb{E} N^i = N W^i$ and $\mathrm{Var} N^i = N W^i (1 - W^i)$.

**Derivation for systematic.** Parent $i$ owns the interval $[C_{i-1}, C_i)$ of length $W^i$. The points
$(n - 1 + V)/N$ form a grid with spacing $1/N$, so an interval of length $W^i$ contains either
$\lfloor N W^i \rfloor$ or $\lceil N W^i \rceil$ grid points, and since $V$ is uniform the expected count is exactly
$N W^i$. The variance is the smallest possible for an integer count with that mean, but the counts of different
parents are strongly dependent, which can hurt for some orderings of the particles.

**Sorted uniforms in O(N).** Sorting $N$ uniforms costs $O(N \log N)$. Instead: if $E_1, \dots, E_{N+1}$ are iid
$\mathrm{Exp}(1)$ and $S_k = E_1 + \dots + E_k$, then $(S_1/S_{N+1}, \dots, S_N / S_{N+1})$ has exactly the law of the
order statistics of $N$ uniforms (normalized exponential spacings).

## The price: added noise and lost paths

Resampling adds conditional variance. For an estimate of $\mathbb{E}[\varphi]$, multinomial resampling adds
exactly $\mathrm{Var}_W(\varphi)/N$, the variance of $N$ fresh draws, *even when the weights are equal* (E2 measures
0.97x by simulation), while systematic resampling adds nothing when the weights are equal (0.00x). Hence **adaptive resampling**: only
resample when ESS falls below $\tau N$ (default $\tau = 1/2$). With noisy observations and nearly equal weights,
resampling every step makes the filter worse (E2).

The second price is *path degeneracy*: following today's particles back through their ancestors, the lineages
coalesce; tens of steps back they descend from a handful of particles. The filter is unaffected, but anything that
needs past states (smoothing, delayed observations) is estimated from very few distinct values (E2 part C, and the
quarterly revenue channel in E8).

**Code:** `src/marketpf/core/resampling.py`; `tests/test_resampling.py` checks unbiasedness by simulation, the
systematic floor/ceil property exactly, and index-for-index agreement with the `particles` library given the same
uniforms.
