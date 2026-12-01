"""Nonlinear state-space models where Kalman-type filters break down.

Univariate nonlinear growth model (UNGM; Kitagawa 1987, Gordon, Salmond & Smith 1993):

    x_t = a x_{t-1} + b x_{t-1} / (1 + x_{t-1}^2) + c cos(1.2 t) + sigma_x eps_t
    y_t = x_t^2 / 20 + sigma_y eta_t
    x_0 ~ N(0, s0^2)

The observation is symmetric in x: y says |x| is about sqrt(20 y) but nothing about the sign, so the filtering
distribution is often *bimodal*.  The EKF linearizes h(x) = x^2/20 around one mean and follows one mode (often the
wrong one); the UKF does the same with better-chosen points; the particle filter carries both modes.  It is the
standard benchmark for exactly the question "when do nonlinear filters beat the Kalman filter?".

Random draws: ``sample_initial`` (N, 1) normals, ``sample_transition`` (N, 1) normals, observation 1 normal.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import special

from marketpf.core.kalman import NonlinearGaussianSpec
from marketpf.core.ssm import StateSpaceModel


class UNGM(StateSpaceModel):
    name = "univariate nonlinear growth model"
    state_names = ("x",)

    def __init__(self, a=0.5, b=25.0, c=8.0, sigma_x=math.sqrt(10.0), sigma_y=1.0, s0=math.sqrt(5.0), omega=1.2):
        self.a, self.b, self.c = float(a), float(b), float(c)
        self.sigma_x, self.sigma_y, self.s0, self.omega = float(sigma_x), float(sigma_y), float(s0), float(omega)

    def drift(self, t, x):
        return self.a * x + self.b * x / (1.0 + x * x) + self.c * np.cos(self.omega * t)

    def sample_initial(self, N, rng):
        return self.s0 * rng.standard_normal((N, 1))

    def sample_transition(self, t, x_prev, rng):
        return self.drift(t, x_prev) + self.sigma_x * rng.standard_normal(x_prev.shape)

    def log_likelihood(self, t, x, y_t, hist=None):
        if y_t is None or np.isnan(y_t):
            return np.zeros(x.shape[0])
        r = (y_t - x[:, 0] ** 2 / 20.0) / self.sigma_y
        return -0.5 * r * r - math.log(self.sigma_y) - 0.5 * math.log(2 * math.pi)

    def obs_cdf(self, t, x, y_t, hist=None):
        return special.ndtr((y_t - x[:, 0] ** 2 / 20.0) / self.sigma_y)

    def sample_observation(self, t, x, rng, hist=None):
        return float(x[0, 0] ** 2 / 20.0 + self.sigma_y * rng.standard_normal(1)[0])

    def nonlinear_gaussian(self) -> NonlinearGaussianSpec:
        a, b, c, om = self.a, self.b, self.c, self.omega
        return NonlinearGaussianSpec(
            f=lambda t, x: np.array([a * x[0] + b * x[0] / (1 + x[0] ** 2) + c * math.cos(om * t)]),
            h=lambda t, x: np.array([x[0] ** 2 / 20.0]),
            Q=np.array([[self.sigma_x ** 2]]), R=np.array([[self.sigma_y ** 2]]),
            m0=np.array([0.0]), P0=np.array([[self.s0 ** 2]]),
            F_jac=lambda t, x: np.array([[a + b * (1 - x[0] ** 2) / (1 + x[0] ** 2) ** 2]]),
            H_jac=lambda t, x: np.array([[x[0] / 10.0]]),
            state_names=self.state_names,
        )

    def params(self):
        return {"a": self.a, "b": self.b, "c": self.c, "sigma_x": self.sigma_x, "sigma_y": self.sigma_y}


class NonlinearityFamily(StateSpaceModel):
    """A dial between linear and strongly nonlinear: y_t = x_t + kappa * x_t^2 / 2 + sigma_y eta_t,
    x_t = phi x_{t-1} + sigma_x eps_t.  kappa = 0 is linear Gaussian (Kalman exact); as kappa grows the observation
    becomes non-monotone over the state's range and the posterior skews, then splits.  Used by the research question
    'when do nonlinear models outperform Kalman filters?' to sweep the degree of nonlinearity."""
    name = "nonlinearity dial"
    state_names = ("x",)

    def __init__(self, kappa=0.0, phi=0.9, sigma_x=1.0, sigma_y=0.5):
        self.kappa, self.phi, self.sigma_x, self.sigma_y = float(kappa), float(phi), float(sigma_x), float(sigma_y)
        self.s0 = sigma_x / math.sqrt(1 - phi ** 2)

    def h(self, x):
        return x + 0.5 * self.kappa * x * x

    def sample_initial(self, N, rng):
        return self.s0 * rng.standard_normal((N, 1))

    def sample_transition(self, t, x_prev, rng):
        return self.phi * x_prev + self.sigma_x * rng.standard_normal(x_prev.shape)

    def log_likelihood(self, t, x, y_t, hist=None):
        if np.isnan(y_t):
            return np.zeros(x.shape[0])
        r = (y_t - self.h(x[:, 0])) / self.sigma_y
        return -0.5 * r * r - math.log(self.sigma_y) - 0.5 * math.log(2 * math.pi)

    def obs_cdf(self, t, x, y_t, hist=None):
        return special.ndtr((y_t - self.h(x[:, 0])) / self.sigma_y)

    def sample_observation(self, t, x, rng, hist=None):
        return float(self.h(x[0, 0]) + self.sigma_y * rng.standard_normal(1)[0])

    def nonlinear_gaussian(self) -> NonlinearGaussianSpec:
        k, phi = self.kappa, self.phi
        return NonlinearGaussianSpec(
            f=lambda t, x: np.array([phi * x[0]]), h=lambda t, x: np.array([x[0] + 0.5 * k * x[0] ** 2]),
            Q=np.array([[self.sigma_x ** 2]]), R=np.array([[self.sigma_y ** 2]]), m0=np.array([0.0]),
            P0=np.array([[self.s0 ** 2]]), F_jac=lambda t, x: np.array([[phi]]),
            H_jac=lambda t, x: np.array([[1.0 + k * x[0]]]), state_names=self.state_names)

    def params(self):
        return {"kappa": self.kappa, "phi": self.phi, "sigma_x": self.sigma_x, "sigma_y": self.sigma_y}
