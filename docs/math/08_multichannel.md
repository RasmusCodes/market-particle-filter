# 8. Fusing many noisy, delayed, contradictory channels

**Intuition.** Price, analyst targets, reported results, industry statistics and alternative data are different
noisy windows on the same hidden quantity. If their errors are independent, each one adds information; the filter
weighs them by their precision. If their errors are shared or persistent, treating them as independent counts the
same evidence several times and makes the filter confidently wrong.

## Channels as linear functionals of the state path

Channel $c$ turns the state path into a signal with loading $a_c$ and temporal taps:

$$s_c(t) = b_c + \sum_{(l, w) \in \mathcal{T}_c} w \, a_c^\top x_{t-l}, \qquad y_{t,j} = s_{c_j}(t - L_j) + e_{t,j}, \quad e \sim \text{family}_c(\text{scale}_c).$$

One weekly state can thus be seen through a quarterly average (13 taps of 1/13), a monthly average, a difference
(news: taps $(0, 1), (1, -1)$) or the fair-value mispricing recursion (taps $(0, 1), (1, -\phi)$); each column $j$
carries its own publication delay $L_j$.

## Conditional independence makes fusion a sum

If channel errors are independent given the state,
$g_t(y_t \mid x) = \prod_j g_{t,j}(y_{t,j} \mid x)$, so $\log g_t = \sum_j \log g_{t,j}$ over the observed columns.
Missing values simply drop out of the sum.

**Gaussian case: precisions add.** With $K$ channels $y_k = x + e_k$, $e_k \sim \mathcal{N}(0, \sigma_k^2)$, and prior
$\mathcal{N}(m, P)$:

$$\frac{1}{P_{\text{post}}} = \frac{1}{P} + \sum_{k=1}^K \frac{1}{\sigma_k^2}, \qquad m_{\text{post}} = P_{\text{post}} \left( \frac{m}{P} + \sum_k \frac{y_k}{\sigma_k^2} \right).$$

## What correlated errors do

Let the $K$ channels share a common error: $e_k = c + u_k$, $\mathrm{Var}(c) = \rho \sigma^2$, $\mathrm{Var}(u_k) = (1-\rho) \sigma^2$.
The average of the channels has error variance $\sigma^2 (\rho + (1 - \rho)/K) \to \rho \sigma^2$ as $K \to \infty$: no amount
of channels removes the common part. A filter that assumes independence believes the variance is $\sigma^2 / K$.
Its intervals are too narrow by the factor $\sqrt{(\rho + (1-\rho)/K) K}$, which for $K = 4$, $\rho = 0.9$ is 1.9:
nominal 90% intervals then cover far less. E5 measures this coverage loss in simulation; E7 shows the same failure
on real anchors, and E8 on peer reports that share a quarter's shock.

**Remedies used here.** (1) Model the shared or persistent part as a state (the analyst-target error $u_t$ and the
anchor error $a_t$ of the fair-value model are AR(1) states). (2) When several readings share one shock and there is
no state for it (three monthly readings of an overlapping 12-month growth rate; several peers reporting in one
quarter), inflate each reading's noise by $\sqrt{n}$ so that together they carry the information of one.

## Delays, mixed frequencies and repeated information

- A value about period $s$ published at $t$ is a column with delay $L = t - s$, evaluated on the particle's own
  ancestral state $x_{t-L}$ (section 4) or on the augmented Kalman state (section 5).
- A slowly changing number must not be fed in every week (the same quarterly figure 13 times would be 13
  "independent" observations). Fundamental anchors enter only at report dates; consensus targets enter when a new
  monthly snapshot is published.
- Every real observation enters at its availability time from the data store; nothing is used before it was public.

## Sensitivity to each channel

The fair-value application reports (a) leave-one-channel-out posteriors and (b) the posterior when one channel's
noise scale is halved or doubled. In the Gaussian case the influence of channel $k$ on the mean is its share of the
total precision, $(1/\sigma_k^2) \, P_{\text{post}}$.

**Code:** `src/marketpf/models/multichannel.py` (`Channel`, `Column`, `LatentProcess`, `MultiChannelModel`);
experiments E5 (known truth), E7 and E8 (real data).
