"""Heavy-tailed observation models and outlier generators.

    x_t = x_{t-1} + drift + sigma_x eps_t                       (latent level, e.g. log fair value)
    y_t = x_t + noise_t,   noise_t ~ family(scale)               (Gaussian, Student-t, Laplace or contaminated)

With ``family='gaussian'`` this is the local-level model and the Kalman filter is exact.  With Student-t noise the
filtering distribution is no longer Gaussian: after an outlier it becomes a two-component-looking mixture ("the
observation is right and the level jumped" versus "the observation is an outlier"), and the posterior mean moves
only a bounded distance however wild the outlier.  The Kalman filter's update is linear in y, so its error grows
without bound in the size of the outlier.

``contaminate`` produces the synthetic test sets for the robustness study: known truth, known outlier positions.
"""
from __future__ import annotations

import math

import numpy as np

from marketpf.core.ssm import LinearGaussianSpec, StateSpaceModel
from marketpf.models import densities


class HeavyTailedLevel(StateSpaceModel):
    name = "local level with heavy-tailed observations"
    state_names = ("level",)

    def __init__(self, sigma_x=0.1, scale_y=0.2, family="student_t", nu=4.0, m0=0.0, s0=1.0, drift=0.0,
                 eps=0.05, k=10.0):
        self.sigma_x, self.scale_y, self.family, self.nu = float(sigma_x), float(scale_y), family, float(nu)
        self.m0, self.s0, self.drift, self.eps, self.k = float(m0), float(s0), float(drift), float(eps), float(k)

    def sample_initial(self, N, rng):
        return self.m0 + self.s0 * rng.standard_normal((N, 1))

    def sample_transition(self, t, x_prev, rng):
        return x_prev + self.drift + self.sigma_x * rng.standard_normal(x_prev.shape)

    def log_likelihood(self, t, x, y_t, hist=None):
        if y_t is None or np.isnan(y_t):
            return np.zeros(x.shape[0])
        return densities.logpdf(self.family, y_t - x[:, 0], self.scale_y, self.nu, self.eps, self.k)

    def obs_cdf(self, t, x, y_t, hist=None):
        return densities.cdf(self.family, y_t - x[:, 0], self.scale_y, self.nu, self.eps, self.k)

    def sample_observation(self, t, x, rng, hist=None):
        return float(x[0, 0] + densities.sample(self.family, rng, 1, self.scale_y, self.nu, self.eps, self.k)[0])

    def linear_gaussian(self) -> LinearGaussianSpec:
        """Gaussian version with the same observation *variance* (moment matching) - what a Kalman filter assumes."""
        v = densities.variance(self.family, self.scale_y, self.nu, self.eps, self.k)
        return LinearGaussianSpec(F=np.eye(1), Q=np.array([[self.sigma_x ** 2]]), H=np.eye(1), R=np.array([[v]]),
                                  m0=np.array([self.m0]), P0=np.array([[self.s0 ** 2]]), d=np.array([self.drift]),
                                  state_names=self.state_names)

    def params(self):
        return {"sigma_x": self.sigma_x, "scale_y": self.scale_y, "family": self.family, "nu": self.nu}


def contaminate(y: np.ndarray, rng, rate: float = 0.02, size: float = 8.0, scale: float = 1.0,
                mode: str = "random") -> tuple[np.ndarray, np.ndarray]:
    """Replace a fraction ``rate`` of observations by outliers ``size * scale`` away (random sign).

    mode='random' places them uniformly; mode='burst' places them in one consecutive block (a stale or broken feed,
    the "contradictory observations" case).  Returns (contaminated copy, boolean mask of outliers).
    """
    y = np.asarray(y, dtype=float).copy()
    T = y.size
    n_out = max(1, int(round(rate * T)))
    mask = np.zeros(T, dtype=bool)
    if mode == "random":
        idx = rng.choice(np.arange(5, T), size=n_out, replace=False)
    elif mode == "burst":
        start = int(rng.integers(T // 4, max(T // 4 + 1, T - n_out - 1)))
        idx = np.arange(start, start + n_out)
    else:
        raise ValueError(mode)
    mask[idx] = True
    sign = np.where(rng.random(n_out) < 0.5, -1.0, 1.0) if mode == "random" else np.ones(n_out)
    y[idx] = y[idx] + sign * size * scale
    return y, mask
