"""Stochastic volatility: the canonical latent-state model of finance.

    h_0 ~ N(mu, sigma^2 / (1 - phi^2))                        (stationary start)
    h_t = mu + phi (h_{t-1} - mu) + sigma eta_t               log-variance, AR(1)
    r_t = exp(h_t / 2) eps_t,  eps_t ~ N(0, 1)  or  standardized Student-t(nu)

Returns are observed; volatility exp(h_t / 2) is not.  The observation density is Gaussian in r but *nonlinear in the
state* (h enters through the variance), so no Kalman filter is exact.

The classic Kalman workaround (Harvey, Ruiz & Shephard 1994) linearizes by taking logs of squared returns:

    log r_t^2 = h_t + log eps_t^2,    E[log eps^2] = psi(1/2) + log 2 = -1.2704,   Var[log eps^2] = pi^2 / 2

and runs a Kalman filter that *pretends* log eps^2 is Gaussian (quasi-maximum likelihood, QML).  log eps^2 is in fact
a log-chi-square variable with a long left tail (tiny returns), so the QML filter over-reacts to near-zero returns
and its likelihood is not the model's likelihood.  ``qml_spec`` and ``qml_transform`` implement that comparison.

Random draws: ``sample_initial`` (N, 1) normals; ``sample_transition`` (N, 1) normals; observation 1 normal
(Gaussian errors) or gamma + normal (Student-t errors).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import special, stats

from marketpf.core.ssm import LinearGaussianSpec, StateSpaceModel
from marketpf.models import densities

LOG_EPS2_MEAN = float(special.digamma(0.5) + math.log(2.0))     # -1.27036...
LOG_EPS2_VAR = math.pi ** 2 / 2.0                               # 4.9348...


class StochasticVolatility(StateSpaceModel):
    name = "stochastic volatility"
    state_names = ("h",)

    def __init__(self, mu=-9.0, phi=0.97, sigma=0.15, nu=None):
        self.mu, self.phi, self.sigma = float(mu), float(phi), float(sigma)
        self.nu = None if nu is None else float(nu)
        if self.nu is not None and self.nu <= 2:
            raise ValueError("nu must exceed 2 for unit-variance Student-t returns")
        self._tc = None if self.nu is None else densities.t_logconst(self.nu)

    @property
    def stationary_sd(self) -> float:
        return self.sigma / math.sqrt(1.0 - self.phi ** 2)

    def sample_initial(self, N, rng):
        return self.mu + self.stationary_sd * rng.standard_normal((N, 1))

    def sample_transition(self, t, x_prev, rng):
        return self.mu + self.phi * (x_prev - self.mu) + self.sigma * rng.standard_normal(x_prev.shape)

    def log_likelihood(self, t, x, y_t, hist=None):
        if y_t is None or np.isnan(y_t):
            return np.zeros(x.shape[0])
        h = x[:, 0]
        if self.nu is None:
            return -0.5 * (math.log(2 * math.pi) + h + y_t * y_t * np.exp(-h))
        nu = self.nu
        s = np.exp(0.5 * h) * math.sqrt((nu - 2.0) / nu)      # scale so that Var(r | h) = exp(h)
        z2 = (y_t / s) ** 2
        return self._tc - np.log(s) - 0.5 * (nu + 1.0) * np.log1p(z2 / nu)

    def obs_cdf(self, t, x, y_t, hist=None):
        h = x[:, 0]
        if self.nu is None:
            return special.ndtr(y_t * np.exp(-0.5 * h))
        s = np.exp(0.5 * h) * math.sqrt((self.nu - 2.0) / self.nu)
        return stats.t.cdf(y_t / s, self.nu)

    def sample_observation(self, t, x, rng, hist=None):
        h = x[0, 0]
        if self.nu is None:
            return float(math.exp(0.5 * h) * rng.standard_normal(1)[0])
        z = densities.sample("student_t", rng, 1, 1.0, self.nu)[0] * math.sqrt((self.nu - 2.0) / self.nu)
        return float(math.exp(0.5 * h) * z)

    # ---------------------------------------------------------------------------- Kalman (QML) approximation
    def qml_spec(self) -> LinearGaussianSpec:
        """Kalman filter for y*_t = log(r_t^2 + c): y* = h + LOG_EPS2_MEAN + noise with variance pi^2/2."""
        return LinearGaussianSpec(F=np.array([[self.phi]]), Q=np.array([[self.sigma ** 2]]), H=np.eye(1),
                                  R=np.array([[LOG_EPS2_VAR]]), m0=np.array([self.mu]),
                                  P0=np.array([[self.stationary_sd ** 2]]), d=np.array([self.mu * (1 - self.phi)]),
                                  c=np.array([LOG_EPS2_MEAN]), state_names=self.state_names)

    @staticmethod
    def qml_transform(r: np.ndarray, offset: float | None = None) -> np.ndarray:
        """log(r^2 + c) with the 'Fuller offset' c = 1e-4 * Var(r) by default, to keep zero returns finite."""
        r = np.asarray(r, dtype=float)
        c = 1e-4 * np.nanvar(r) if offset is None else offset
        return np.log(r * r + c)

    def params(self):
        return {"mu": self.mu, "phi": self.phi, "sigma": self.sigma, "nu": self.nu}
