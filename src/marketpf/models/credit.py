"""Latent credit risk: Merton's structural model observed through noisy equity prices.

The firm's assets V_t are not traded, so the asset value is a hidden state; equity is a call option on the assets
with the debt D as strike (Merton 1974).  With log asset value v_t = log V_t:

    v_t = v_{t-1} + (mu - sigma_A^2 / 2) dt + sigma_A sqrt(dt) eps_t                  (GBM, one step = dt years)
    log E_t = log C(e^{v_t}; D_t, r_t, tau, sigma_A) + delta eta_t                      (equity = call + trading noise)
    C(V) = V Phi(d1) - D e^{-r tau} Phi(d2),  d1 = [log(V/D) + (r + sigma_A^2/2) tau] / (sigma_A sqrt(tau)),
    d2 = d1 - sigma_A sqrt(tau)

The observation is a *nonlinear* function of the state (convex, flattening to zero as V falls toward D), and the
trading-noise term delta makes the model a genuine filtering problem rather than a deterministic inversion: this is
Duan & Fulop (2009, Journal of Econometrics), who estimated it with a particle filter.  Credit risk comes out as a
functional of the posterior:

    distance to default  DD_t = [v_t - log D_t + (mu - sigma_A^2/2) tau] / (sigma_A sqrt(tau))
    default probability  PD_t = Phi(-DD_t)        (physical measure, horizon tau)

Inputs D_t (a default point, e.g. short-term debt + half of long-term debt, KMV's convention) and r_t are data with
their own timestamps; the model receives them as arrays aligned to the filter's time grid.

Random draws: ``sample_initial`` (N, 1) normals; ``sample_transition`` (N, 1) normals.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import special

from marketpf.core.ssm import StateSpaceModel
from marketpf.models import densities


def merton_log_call(v: np.ndarray, log_D: float, r: float, tau: float, sigma: float) -> np.ndarray:
    """log C computed stably: log V + log Phi(d1) + log(1 - D e^{-r tau} Phi(d2) / (V Phi(d1)))."""
    srt = sigma * math.sqrt(tau)
    d1 = (v - log_D + (r + 0.5 * sigma * sigma) * tau) / srt
    d2 = d1 - srt
    l1 = v + special.log_ndtr(d1)
    l2 = log_D - r * tau + special.log_ndtr(d2)
    diff = np.clip(l2 - l1, None, -1e-15)               # C > 0 always, so l2 < l1
    return l1 + np.log1p(-np.exp(diff))


class MertonCreditModel(StateSpaceModel):
    name = "Merton structural credit model with trading noise"
    state_names = ("log_assets",)

    def __init__(self, log_D, r, mu=0.05, sigma_A=0.25, dt=1 / 52, tau=1.0, delta=0.01, family="gaussian",
                 nu=5.0, v0_mean=None, v0_sd=0.2):
        self.log_D = np.asarray(log_D, dtype=float)
        self.r = np.asarray(r, dtype=float)
        self.mu, self.sigma_A, self.dt, self.tau = float(mu), float(sigma_A), float(dt), float(tau)
        self.delta, self.family, self.nu = float(delta), family, float(nu)
        self.v0_mean = float(self.log_D[0] + 0.5) if v0_mean is None else float(v0_mean)
        self.v0_sd = float(v0_sd)

    def _at(self, arr, t):
        return float(arr[min(t, arr.size - 1)]) if arr.ndim else float(arr)

    def sample_initial(self, N, rng):
        return self.v0_mean + self.v0_sd * rng.standard_normal((N, 1))

    def sample_transition(self, t, x_prev, rng):
        s = self.sigma_A
        return x_prev + (self.mu - 0.5 * s * s) * self.dt + s * math.sqrt(self.dt) * rng.standard_normal(x_prev.shape)

    def log_equity(self, t, x):
        return merton_log_call(x[:, 0], self._at(self.log_D, t), self._at(self.r, t), self.tau, self.sigma_A)

    def log_likelihood(self, t, x, y_t, hist=None):
        if y_t is None or np.isnan(y_t):
            return np.zeros(x.shape[0])
        return densities.logpdf(self.family, y_t - self.log_equity(t, x), self.delta, self.nu)

    def obs_cdf(self, t, x, y_t, hist=None):
        return densities.cdf(self.family, y_t - self.log_equity(t, x), self.delta, self.nu)

    def sample_observation(self, t, x, rng, hist=None):
        return float(self.log_equity(t, x)[0] + densities.sample(self.family, rng, 1, self.delta, self.nu)[0])

    def distance_to_default(self, t, x) -> np.ndarray:
        s = self.sigma_A
        return (x[:, 0] - self._at(self.log_D, t) + (self.mu - 0.5 * s * s) * self.tau) / (s * math.sqrt(self.tau))

    def default_probability(self, t, x) -> np.ndarray:
        return special.ndtr(-self.distance_to_default(t, x))

    def params(self):
        return {"mu": self.mu, "sigma_A": self.sigma_A, "dt": self.dt, "tau": self.tau, "delta": self.delta,
                "family": self.family}
