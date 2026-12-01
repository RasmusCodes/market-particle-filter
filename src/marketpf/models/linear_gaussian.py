"""Linear Gaussian state-space models: the case where the Kalman filter is exact.

    x_0 ~ N(m0, P0)
    x_t = F x_{t-1} + d + w_t,        w_t ~ N(0, Q)
    y_t = H x_t + c + v_t,            v_t ~ N(0, R)

They are the yardstick of the laboratory: the particle filter's estimates of means, variances and the likelihood
can be compared with exact numbers, so its Monte Carlo error is measured rather than guessed.

Random draws (order matters for the browser parity tests): ``sample_initial`` draws an (N, n) normal block,
``sample_transition`` one (N, n) block per step, ``sample_observation`` one k-vector.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy import special

from marketpf.core.ssm import LinearGaussianSpec, StateSpaceModel


def _chol(M: np.ndarray) -> np.ndarray:
    M = np.atleast_2d(np.asarray(M, dtype=float))
    if np.allclose(M, 0):
        return np.zeros_like(M)
    try:
        return np.linalg.cholesky(M)
    except np.linalg.LinAlgError:            # positive semi-definite: use the symmetric square root
        w, V = np.linalg.eigh(M)
        return V @ np.diag(np.sqrt(np.clip(w, 0, None)))


class LinearGaussianModel(StateSpaceModel):
    name = "linear Gaussian"

    def __init__(self, F, Q, H, R, m0, P0, d=None, c=None, state_names=None):
        self.F = np.atleast_2d(np.asarray(F, dtype=float))
        self.Q = np.atleast_2d(np.asarray(Q, dtype=float))
        self.H = np.atleast_2d(np.asarray(H, dtype=float))
        self.R = np.atleast_2d(np.asarray(R, dtype=float))
        self.m0 = np.atleast_1d(np.asarray(m0, dtype=float))
        self.P0 = np.atleast_2d(np.asarray(P0, dtype=float))
        n = self.F.shape[0]
        self.d = np.zeros(n) if d is None else np.atleast_1d(np.asarray(d, dtype=float))
        self.c = np.zeros(self.H.shape[0]) if c is None else np.atleast_1d(np.asarray(c, dtype=float))
        self.state_names = tuple(state_names) if state_names else tuple(f"x{i}" for i in range(n))
        self._LQ = _chol(self.Q)
        self._L0 = _chol(self.P0)
        self._LR = _chol(self.R)

    def sample_initial(self, N, rng):
        z = rng.standard_normal((N, self.dim))
        return self.m0 + z @ self._L0.T

    def sample_transition(self, t, x_prev, rng):
        z = rng.standard_normal((x_prev.shape[0], self.dim))
        return x_prev @ self.F.T + self.d + z @ self._LQ.T

    def log_likelihood(self, t, x, y_t, hist=None):
        y_t = np.atleast_1d(np.asarray(y_t, dtype=float))
        obs = ~np.isnan(y_t)
        if not obs.any():
            return np.zeros(x.shape[0])
        H = self.H[obs]
        R = self.R[np.ix_(obs, obs)]
        resid = y_t[obs] - (x @ H.T + self.c[obs])          # (N, k_obs)
        if resid.shape[1] == 1:
            s2 = R[0, 0]
            return -0.5 * resid[:, 0] ** 2 / s2 - 0.5 * math.log(2 * math.pi * s2)
        Lr = np.linalg.cholesky(R)
        z = np.linalg.solve(Lr, resid.T)                     # (k, N)
        logdet = 2 * np.sum(np.log(np.diag(Lr)))
        return -0.5 * np.sum(z * z, axis=0) - 0.5 * (obs.sum() * math.log(2 * math.pi) + logdet)

    def obs_cdf(self, t, x, y_t, hist=None):
        y_t = np.atleast_1d(np.asarray(y_t, dtype=float))
        if y_t.size != 1 or np.isnan(y_t[0]):
            return None
        mu = x @ self.H[0] + self.c[0]
        return special.ndtr((y_t[0] - mu) / math.sqrt(self.R[0, 0]))

    def sample_observation(self, t, x, rng, hist=None):
        v = rng.standard_normal(self.H.shape[0])
        return self.H @ x[0] + self.c + self._LR @ v

    def stack_observations(self, ys):
        arr = np.asarray(ys, dtype=float)
        return arr[:, 0] if arr.ndim == 2 and arr.shape[1] == 1 else arr

    def linear_gaussian(self) -> Optional[LinearGaussianSpec]:
        return LinearGaussianSpec(self.F, self.Q, self.H, self.R, self.m0, self.P0, self.d, self.c, self.state_names)

    def params(self):
        return {"n": self.dim, "k": self.H.shape[0]}


class LocalLevelModel(LinearGaussianModel):
    """Random walk observed with noise: x_t = x_{t-1} + sigma_x eps_t,  y_t = x_t + sigma_y eta_t.

    The simplest model of a latent "fair value" seen through a noisy price.  Its steady-state Kalman gain
    K = P^- / (P^- + sigma_y^2) depends only on the signal-to-noise ratio q = sigma_x^2 / sigma_y^2:
    K = (-q + sqrt(q^2 + 4 q)) / 2, so the filter is an exponentially weighted moving average with weight K.
    """
    name = "local level"

    def __init__(self, sigma_x=1.0, sigma_y=1.0, m0=0.0, s0=1.0, drift=0.0):
        self.sigma_x, self.sigma_y, self.s0, self.drift = float(sigma_x), float(sigma_y), float(s0), float(drift)
        super().__init__(F=[[1.0]], Q=[[sigma_x ** 2]], H=[[1.0]], R=[[sigma_y ** 2]], m0=[m0], P0=[[s0 ** 2]],
                         d=[drift], state_names=("level",))

    def steady_state_gain(self) -> float:
        q = self.sigma_x ** 2 / self.sigma_y ** 2
        return (-q + math.sqrt(q * q + 4 * q)) / 2.0

    def params(self):
        return {"sigma_x": self.sigma_x, "sigma_y": self.sigma_y, "s0": self.s0, "drift": self.drift}


class AR1PlusNoise(LinearGaussianModel):
    """Stationary AR(1) state observed with noise: x_t = mu + phi (x_{t-1} - mu) + sigma eps,  y = x + tau eta."""
    name = "AR(1) plus noise"

    def __init__(self, mu=0.0, phi=0.9, sigma=1.0, tau=1.0):
        self.mu, self.phi, self.sigma, self.tau = float(mu), float(phi), float(sigma), float(tau)
        sx = sigma / math.sqrt(1 - phi ** 2)
        super().__init__(F=[[phi]], Q=[[sigma ** 2]], H=[[1.0]], R=[[tau ** 2]], m0=[mu], P0=[[sx ** 2]],
                         d=[mu * (1 - phi)], state_names=("x",))

    def params(self):
        return {"mu": self.mu, "phi": self.phi, "sigma": self.sigma, "tau": self.tau}
