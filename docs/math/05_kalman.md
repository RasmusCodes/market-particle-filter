# 5. The Kalman filter, its smoother and its nonlinear cousins

**Intuition.** If the dynamics are linear and every noise is Gaussian, the posterior stays Gaussian forever, so a
mean vector and a covariance matrix carry it exactly. The Kalman filter is the particle filter with infinitely many
particles in that special case: the yardstick every particle-filter result here is measured against.

## Gaussian conditioning (the one lemma needed)

If $\begin{pmatrix} a \\ b \end{pmatrix} \sim \mathcal{N}\!\left( \begin{pmatrix} \mu_a \\ \mu_b \end{pmatrix}, \begin{pmatrix} \Sigma_{aa} & \Sigma_{ab} \\ \Sigma_{ba} & \Sigma_{bb} \end{pmatrix} \right)$ then

$$a \mid b \sim \mathcal{N}\!\left( \mu_a + \Sigma_{ab} \Sigma_{bb}^{-1} (b - \mu_b), \; \Sigma_{aa} - \Sigma_{ab} \Sigma_{bb}^{-1} \Sigma_{ba} \right).$$

## Derivation

Model: $x_t = F x_{t-1} + d + w_t$, $w_t \sim \mathcal{N}(0, Q)$; $y_t = H x_t + c + v_t$, $v_t \sim \mathcal{N}(0, R)$.
Suppose $x_{t-1} \mid y_{0:t-1} \sim \mathcal{N}(m_{t-1}, P_{t-1})$.

**Predict.** A linear map of a Gaussian plus independent Gaussian noise is Gaussian:
$m_t^- = F m_{t-1} + d$, $P_t^- = F P_{t-1} F^\top + Q$.

**Joint of state and observation.** $\mathrm{Cov}(x_t, y_t) = P_t^- H^\top$, $\mathrm{Var}(y_t) = S_t = H P_t^- H^\top + R$,
$\mathbb{E} y_t = H m_t^- + c$.

**Update by the lemma.** With innovation $v_t = y_t - H m_t^- - c$ and gain $K_t = P_t^- H^\top S_t^{-1}$:

$$m_t = m_t^- + K_t v_t, \qquad P_t = (I - K_t H) P_t^-.$$

**Likelihood.** $y_t \mid y_{0:t-1} \sim \mathcal{N}(H m_t^- + c, S_t)$, so

$$\log p(y_t \mid y_{0:t-1}) = -\tfrac12 \left( k \log 2\pi + \log \det S_t + v_t^\top S_t^{-1} v_t \right).$$

## Numerical choices

- **Joseph form** $P_t = (I - K_t H) P_t^- (I - K_t H)^\top + K_t R K_t^\top$: algebraically equal to the short form for
  the optimal gain, but stays symmetric positive semi-definite under rounding.
- $S_t$ is factorized by Cholesky, $S_t = L L^\top$; the quadratic form is $\lVert L^{-1} v_t \rVert^2$ and
  $\log \det S_t = 2 \sum_i \log L_{ii}$. No explicit inverse is ever formed.
- **Missing data:** drop the unobserved rows of $H$, $c$ and $R$ for that step (exact).
- **Delays and temporal aggregation:** augment the state, $z_t = (x_t, x_{t-1}, \dots, x_{t-L})$, with a shift-matrix
  transition. A quarterly revenue figure averaging 13 weekly states and published $L$ weeks late is the row
  $\tfrac{1}{13}(e_{L} + \dots + e_{L+12})$ of $H$ (used in E8).

## The RTS smoother

Running backwards over the filter output gives $p(x_t \mid y_{0:T-1})$:
$G_t = P_t F^\top (P_{t+1}^-)^{-1}$, $m_t^s = m_t + G_t (m_{t+1}^s - m_{t+1}^-)$,
$P_t^s = P_t + G_t (P_{t+1}^s - P_{t+1}^-) G_t^\top$.

## Extended and unscented Kalman filters

For $x_t = f(x_{t-1}) + w_t$, $y_t = h(x_t) + v_t$:

- **EKF:** linearize, $F_t = \partial f / \partial x$ at $m_{t-1}$ and $H_t = \partial h / \partial x$ at $m_t^-$, then
  run the Kalman recursion. First-order Taylor: wrong when the function curves over the posterior's width.
- **UKF:** choose $2n+1$ sigma points $m$, $m \pm (\sqrt{(n+\lambda) P})_j$ with $\lambda = \alpha^2 (n+\kappa) - n$, weights
  $W_0^{(m)} = \lambda/(n+\lambda)$, $W_0^{(c)} = W_0^{(m)} + 1 - \alpha^2 + \beta$, others $1/(2(n+\lambda))$. They match the
  mean and covariance of $\mathcal{N}(m, P)$ exactly; pushing them through $f$ or $h$ captures the transformed mean
  and covariance to second order without derivatives.

Both keep a single Gaussian, so both fail when the posterior has two modes. On the UNGM benchmark
($y = x^2/20 + v$: the observation reveals $|x|$ but not its sign) E4 measures the EKF at several times the particle
filter's error and the UKF in between.

## Checks against production libraries

`tests/test_against_libraries.py`: the filtered means, covariances and log-likelihood match `statsmodels`'
state-space Kalman filter and `filterpy`'s `KalmanFilter` to $10^{-8}$; the UKF matches `filterpy`'s
`UnscentedKalmanFilter` with the same sigma-point parameters; the bootstrap particle filter converges to the
Kalman answer at the $N^{-1/2}$ rate (E1).

**Code:** `src/marketpf/core/kalman.py` (`kalman_filter`, `rts_smoother`, `extended_kalman_filter`,
`unscented_kalman_filter`); state augmentation in `models/multichannel.py` (`linear_gaussian`).
