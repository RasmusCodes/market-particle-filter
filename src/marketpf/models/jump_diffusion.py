"""Jump-diffusion latent state: a level that mostly diffuses but occasionally jumps.

    x_t = x_{t-1} + mu + sigma eps_t + B_t J_t,    B_t ~ Bernoulli(p),  J_t ~ N(mu_J, sigma_J^2)
    y_t = x_t + noise_t                            (Gaussian or Student-t)

This is the discrete-time Merton (1976) jump-diffusion for a latent log value (fair value that re-rates on news,
an earnings guidance cut, an acquisition).  The state carries the jump indicator B_t as a second component, so
the particle filter reports P(B_t = 1 | y_{0:t}), the filtered probability that a jump happened at step t.

The transition density is a two-component Gaussian mixture; a Kalman filter can only match its first two moments
(``linear_gaussian`` does exactly that).  Moment matching spreads the jump variance over *every* step: the Kalman
filter reacts to a real jump slowly (it believes large moves are rare and small) and over-reacts to noise on calm
days (it believes every step might be a jump).  The particle filter does neither.

Random draws per transition, in order: (N,) normals for the diffusion, (N,) uniforms for B, (N,) normals for J.
"""
from __future__ import annotations

import math

import numpy as np

from marketpf.core.ssm import LinearGaussianSpec, StateSpaceModel
from marketpf.models import densities


class JumpDiffusionLevel(StateSpaceModel):
    name = "jump-diffusion level"
    state_names = ("level", "jump")

    def __init__(self, mu=0.0, sigma=0.01, jump_prob=0.02, jump_mean=0.0, jump_sd=0.1, obs_scale=0.01,
                 obs_family="gaussian", nu=5.0, m0=0.0, s0=0.1):
        self.mu, self.sigma, self.jump_prob = float(mu), float(sigma), float(jump_prob)
        self.jump_mean, self.jump_sd = float(jump_mean), float(jump_sd)
        self.obs_scale, self.obs_family, self.nu = float(obs_scale), obs_family, float(nu)
        self.m0, self.s0 = float(m0), float(s0)

    def sample_initial(self, N, rng):
        x = np.zeros((N, 2))
        x[:, 0] = self.m0 + self.s0 * rng.standard_normal(N)
        return x

    def sample_transition(self, t, x_prev, rng):
        N = x_prev.shape[0]
        z = rng.standard_normal(N)
        u = rng.random(N)
        zj = rng.standard_normal(N)
        b = (u < self.jump_prob).astype(float)
        out = np.empty_like(x_prev)
        out[:, 0] = x_prev[:, 0] + self.mu + self.sigma * z + b * (self.jump_mean + self.jump_sd * zj)
        out[:, 1] = b
        return out

    def log_likelihood(self, t, x, y_t, hist=None):
        if y_t is None or np.isnan(y_t):
            return np.zeros(x.shape[0])
        return densities.logpdf(self.obs_family, y_t - x[:, 0], self.obs_scale, self.nu)

    def obs_cdf(self, t, x, y_t, hist=None):
        return densities.cdf(self.obs_family, y_t - x[:, 0], self.obs_scale, self.nu)

    def sample_observation(self, t, x, rng, hist=None):
        return float(x[0, 0] + densities.sample(self.obs_family, rng, 1, self.obs_scale, self.nu)[0])

    def step_moments(self) -> tuple[float, float]:
        """Mean and variance of one step's increment (diffusion + jump), used for moment matching."""
        p, mj, sj = self.jump_prob, self.jump_mean, self.jump_sd
        mean = self.mu + p * mj
        var = self.sigma ** 2 + p * (sj ** 2 + mj ** 2) - (p * mj) ** 2
        return mean, var

    def linear_gaussian(self) -> LinearGaussianSpec:
        """Moment-matched Gaussian approximation of the level component only (what a Kalman filter can represent)."""
        mean, var = self.step_moments()
        R = densities.variance(self.obs_family, self.obs_scale, self.nu)
        return LinearGaussianSpec(F=np.eye(1), Q=np.array([[var]]), H=np.eye(1), R=np.array([[R]]),
                                  m0=np.array([self.m0]), P0=np.array([[self.s0 ** 2]]), d=np.array([mean]),
                                  state_names=("level",))

    def params(self):
        return {"mu": self.mu, "sigma": self.sigma, "jump_prob": self.jump_prob, "jump_mean": self.jump_mean,
                "jump_sd": self.jump_sd, "obs_scale": self.obs_scale, "obs_family": self.obs_family}
