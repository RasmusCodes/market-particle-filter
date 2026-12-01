"""The state-space model interface every filter in the package works with.

A (discrete-time, Markov) state-space model is three densities:

    x_0 ~ p_0(x_0)                         initial distribution          sample_initial
    x_t | x_{t-1} ~ f_t(x_t | x_{t-1})     transition (state dynamics)   sample_transition
    y_t | x_{t-L:t} ~ g_t(y_t | ...)       observation density           log_likelihood

The bootstrap particle filter needs only to *sample* from p_0 and f_t and to *evaluate* g_t.  That asymmetry is the
whole appeal of the method: the dynamics can be any simulator (jumps, regime switches, nonlinear drift), while the
observation density can be any likelihood we can write down (Student-t, mixtures, nonlinear pricing formulas).

Observations may depend on lagged states (``max_lag`` > 0).  This is how a *delayed* observation is handled: a
quarterly revenue figure that becomes public six weeks after the quarter ends is an observation, made at time t,
of the state at time t - L.  The filter keeps the last ``max_lag`` ancestral states of every particle in a buffer
``hist`` (hist[0] = x_t, hist[l] = x_{t-l}) that is resampled together with the particles.

Models that are linear and Gaussian (possibly after state augmentation) also expose ``linear_gaussian()``, which
returns the matrices the exact Kalman filter needs; tests and experiments use it to compare the particle filter
with the exact answer.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np


@dataclass
class LinearGaussianSpec:
    """x_t = F x_{t-1} + d + w_t, w ~ N(0, Q);  y_t = H x_t + c + v_t, v ~ N(0, R);  x_0 ~ N(m0, P0).

    Matrices may be constant (2-D) or time-varying (3-D with a leading time axis).  NaN entries of y are missing.
    """
    F: np.ndarray
    Q: np.ndarray
    H: np.ndarray
    R: np.ndarray
    m0: np.ndarray
    P0: np.ndarray
    d: Optional[np.ndarray] = None
    c: Optional[np.ndarray] = None
    state_names: Sequence[str] = field(default_factory=tuple)

    def at(self, name: str, t: int) -> np.ndarray:
        M = getattr(self, name)
        if M is None:
            return None
        M = np.asarray(M, dtype=float)
        base_ndim = {"F": 2, "Q": 2, "H": 2, "R": 2, "d": 1, "c": 1}[name]
        return M[t] if M.ndim == base_ndim + 1 else M


class StateSpaceModel:
    """Base class.  Subclasses set ``state_names`` and implement the three methods marked below."""

    name: str = "state-space model"
    state_names: tuple[str, ...] = ("x",)
    max_lag: int = 0

    # ---------------------------------------------------------------------------------------------- required
    def sample_initial(self, N: int, rng) -> np.ndarray:
        """N draws of x_0, shape (N, dim)."""
        raise NotImplementedError

    def sample_transition(self, t: int, x_prev: np.ndarray, rng) -> np.ndarray:
        """One draw of x_t given each row of x_prev, shape (N, dim)."""
        raise NotImplementedError

    def log_likelihood(self, t: int, x: np.ndarray, y_t: Any, hist: Optional[np.ndarray] = None) -> np.ndarray:
        """log g_t(y_t | x_t[, lags]) for each particle, shape (N,).  Return zeros when y_t is missing."""
        raise NotImplementedError

    # ---------------------------------------------------------------------------------------------- optional
    def simulate(self, T: int, rng) -> tuple[np.ndarray, Any]:
        """Simulate (x_{0:T-1}, y_{0:T-1}) from the model; subclasses provide ``sample_observation``."""
        x = np.empty((T, self.dim))
        xt = self.sample_initial(1, rng)
        hist = np.repeat(xt[None], self.max_lag + 1, axis=0)
        ys = []
        for t in range(T):
            if t > 0:
                xt = self.sample_transition(t, xt, rng)
                hist = np.concatenate([xt[None], hist[:-1]], axis=0)
            x[t] = xt[0]
            ys.append(self.sample_observation(t, xt, rng, hist))
        return x, self.stack_observations(ys)

    def sample_observation(self, t: int, x: np.ndarray, rng, hist: Optional[np.ndarray] = None):
        raise NotImplementedError(f"{type(self).__name__} cannot simulate observations")

    def stack_observations(self, ys: list):
        return np.asarray(ys, dtype=float)

    def obs_cdf(self, t: int, x: np.ndarray, y_t: Any, hist: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """P(Y_t <= y_t | x) per particle, for probability-integral-transform calibration checks (scalar y only)."""
        return None

    def linear_gaussian(self) -> Optional[LinearGaussianSpec]:
        """Exact Kalman representation, if the model has one."""
        return None

    def params(self) -> dict:
        return {k: v for k, v in vars(self).items() if not k.startswith("_") and np.isscalar(v)}

    # ---------------------------------------------------------------------------------------------- helpers
    @property
    def dim(self) -> int:
        return len(self.state_names)

    def __repr__(self) -> str:
        p = ", ".join(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}" for k, v in self.params().items())
        return f"{type(self).__name__}({p})"


def gaussian_logpdf(y, mean, sd):
    """log N(y; mean, sd^2), vectorized."""
    z = (y - mean) / sd
    return -0.5 * z * z - np.log(sd) - 0.5 * np.log(2.0 * np.pi)
