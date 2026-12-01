"""Multi-channel state-space models: one latent process, many noisy, missing, delayed and contradictory channels.

The latent process (a vector x_t, e.g. log fair value plus a persistent analyst-error term) follows

    x_t = F x_{t-1} + d + w_t,   w_t Gaussian or multivariate Student-t with covariance Q,
                                  plus optional compound-Poisson jumps on chosen components.

Channel c turns the state *path* into a signal through a loading vector a_c and temporal "taps":

    s_c(t) = b_c + sum_{(l, w) in taps_c} w * a_c' x_{t-l}

so a channel can see the current state (taps = ((0, 1),)), an average over the last quarter (13 weekly taps of 1/13:
temporal aggregation of a quarterly revenue figure), or a difference (taps ((0, 1), (1, -phi)): the mispricing
recursion of the fair-value model).  Observations come in *columns*: column j = (channel c_j, delay L_j) observes

    y_{t,j} = s_{c_j}(t - L_j) + e_{t,j},     e ~ family_c(scale_c)     (Gaussian, Student-t, Laplace, mixture)

A NaN entry is a missing observation: it simply contributes nothing to the likelihood (g = 1), which is the exact
Bayesian treatment under ignorable missingness.  A delayed observation (a figure about period s published at t > s)
is a column with delay L = t - s, evaluated on each particle's *ancestral* state x_{t-L} kept in the lag buffer.

Every channel contributes its log-density additively: conditional independence of the channels given the state
is the modelling assumption that makes fusion a sum (docs/math/08_multichannel.md, including what goes wrong when
channel errors are in fact correlated).

``linear_gaussian()`` builds the exact Kalman counterpart by state augmentation z_t = (x_t, x_{t-1}, ..., x_{t-L})
(moment-matched when channels or innovations are non-Gaussian).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from marketpf.core.ssm import LinearGaussianSpec, StateSpaceModel
from marketpf.models import densities
from marketpf.models.linear_gaussian import _chol


@dataclass
class Channel:
    name: str
    loading: Sequence[float]
    intercept: float = 0.0
    family: str = "gaussian"
    scale: float = 1.0
    nu: float = 5.0
    taps: Sequence[tuple[int, float]] = ((0, 1.0),)
    kind: str = ""
    description: str = ""

    @property
    def max_tap(self) -> int:
        return max(int(l) for l, _ in self.taps)

    def variance(self) -> float:
        return densities.variance(self.family, self.scale, self.nu)


@dataclass
class Column:
    channel: int
    delay: int = 0
    label: str = ""


class LatentProcess:
    """Linear latent dynamics with optional heavy-tailed innovations and jumps.

    Random draws per transition, in order: (N, n) normals; if innovations == 'student_t', (N,) gamma variates; if
    any jump probability is positive, (N, n) uniforms then (N, n) normals.
    """

    def __init__(self, F, d, Q, m0, P0, innovations="gaussian", nu=5.0, jump_prob=None, jump_mean=None,
                 jump_sd=None, state_names=None):
        self.F = np.atleast_2d(np.asarray(F, dtype=float))
        n = self.F.shape[0]
        self.d = np.zeros(n) if d is None else np.atleast_1d(np.asarray(d, dtype=float))
        self.Q = np.atleast_2d(np.asarray(Q, dtype=float))
        self.m0 = np.atleast_1d(np.asarray(m0, dtype=float))
        self.P0 = np.atleast_2d(np.asarray(P0, dtype=float))
        self.innovations, self.nu = innovations, float(nu)
        self.jump_prob = np.zeros(n) if jump_prob is None else np.broadcast_to(np.asarray(jump_prob, float), (n,)).copy()
        self.jump_mean = np.zeros(n) if jump_mean is None else np.broadcast_to(np.asarray(jump_mean, float), (n,)).copy()
        self.jump_sd = np.zeros(n) if jump_sd is None else np.broadcast_to(np.asarray(jump_sd, float), (n,)).copy()
        self.state_names = tuple(state_names) if state_names else tuple(f"x{i}" for i in range(n))
        self._LQ = _chol(self.Q)
        self._L0 = _chol(self.P0)
        if innovations == "student_t" and self.nu <= 2:
            raise ValueError("Student-t innovations need nu > 2 for a finite covariance")

    @property
    def dim(self) -> int:
        return self.F.shape[0]

    def sample_initial(self, N, rng):
        return self.m0 + rng.standard_normal((N, self.dim)) @ self._L0.T

    def sample_transition(self, t, x, rng):
        N, n = x.shape
        z = rng.standard_normal((N, n))
        if self.innovations == "student_t":
            g = densities.standard_gamma(rng, self.nu / 2.0, N) * (2.0 / self.nu)   # chi^2_nu / nu
            z = z * np.sqrt((self.nu - 2.0) / self.nu / g)[:, None]                  # covariance stays Q
        out = x @ self.F.T + self.d + z @ self._LQ.T
        if np.any(self.jump_prob > 0):
            u = rng.random((N, n))
            zj = rng.standard_normal((N, n))
            out = out + (u < self.jump_prob) * (self.jump_mean + self.jump_sd * zj)
        return out

    def moment_matched(self) -> tuple[np.ndarray, np.ndarray]:
        """Drift and covariance of a Gaussian with the same first two moments (Kalman approximation)."""
        p, mj, sj = self.jump_prob, self.jump_mean, self.jump_sd
        d = self.d + p * mj
        Q = self.Q + np.diag(p * (sj ** 2 + mj ** 2) - (p * mj) ** 2)
        return d, Q


class MultiChannelModel(StateSpaceModel):
    name = "multi-channel state-space model"

    def __init__(self, process: LatentProcess, channels: Sequence[Channel], columns: Sequence[Column]):
        self.process = process
        self.channels = list(channels)
        self.columns = list(columns)
        self.state_names = process.state_names
        self.max_lag = max([col.delay + self.channels[col.channel].max_tap for col in self.columns] + [0])
        self._loadings = [np.asarray(ch.loading, dtype=float) for ch in self.channels]

    # -------------------------------------------------------------------------------------------- dynamics
    def sample_initial(self, N, rng):
        return self.process.sample_initial(N, rng)

    def sample_transition(self, t, x_prev, rng):
        return self.process.sample_transition(t, x_prev, rng)

    # -------------------------------------------------------------------------------------------- channels
    def signal(self, j: int, x: np.ndarray, hist: Optional[np.ndarray], extra_delay: int = 0) -> np.ndarray:
        """Noise-free value of column j for every particle: b_c + sum_taps w a_c' x_{t - delay - l}."""
        col = self.columns[j]
        ch = self.channels[col.channel]
        H = hist if hist is not None else x[None]
        a = self._loadings[col.channel]
        out = np.full(x.shape[0], ch.intercept, dtype=float)
        for lag, w in ch.taps:
            k = col.delay + int(lag) + extra_delay
            k = min(max(k, 0), H.shape[0] - 1)
            out += w * (H[k] @ a)
        return out

    def log_likelihood(self, t, x, y_t, hist=None):
        y_t = np.atleast_1d(np.asarray(y_t, dtype=float))
        total = np.zeros(x.shape[0])
        for j in np.flatnonzero(~np.isnan(y_t)):
            ch = self.channels[self.columns[j].channel]
            total += densities.logpdf(ch.family, y_t[j] - self.signal(j, x, hist), ch.scale, ch.nu)
        return total

    def column_loglik(self, j: int, x, y_tj, hist=None) -> np.ndarray:
        ch = self.channels[self.columns[j].channel]
        return densities.logpdf(ch.family, y_tj - self.signal(j, x, hist), ch.scale, ch.nu)

    def obs_cdf(self, t, x, y_t, hist=None):
        y_t = np.atleast_1d(np.asarray(y_t, dtype=float))
        obs = np.flatnonzero(~np.isnan(y_t))
        if obs.size != 1:
            return None
        j = obs[0]
        ch = self.channels[self.columns[j].channel]
        return densities.cdf(ch.family, y_t[j] - self.signal(j, x, hist), ch.scale, ch.nu)

    def sample_observation(self, t, x, rng, hist=None):
        out = np.empty(len(self.columns))
        for j, col in enumerate(self.columns):
            ch = self.channels[col.channel]
            out[j] = self.signal(j, x, hist)[0] + densities.sample(ch.family, rng, 1, ch.scale, ch.nu)[0]
        return out

    # -------------------------------------------------------------------------------------------- Kalman form
    def linear_gaussian(self) -> LinearGaussianSpec:
        n, L = self.process.dim, self.max_lag
        nz = n * (L + 1)
        d_mm, Q_mm = self.process.moment_matched()
        F = np.zeros((nz, nz)); F[:n, :n] = self.process.F
        for i in range(1, L + 1):
            F[i * n:(i + 1) * n, (i - 1) * n:i * n] = np.eye(n)
        d = np.zeros(nz); d[:n] = d_mm
        Q = np.zeros((nz, nz)); Q[:n, :n] = Q_mm
        m0 = np.tile(self.process.m0, L + 1)
        P0 = np.kron(np.ones((L + 1, L + 1)), self.process.P0)
        k = len(self.columns)
        H = np.zeros((k, nz)); c = np.zeros(k); R = np.zeros((k, k))
        for j, col in enumerate(self.columns):
            ch = self.channels[col.channel]
            a = self._loadings[col.channel]
            for lag, w in ch.taps:
                b = col.delay + int(lag)
                H[j, b * n:(b + 1) * n] += w * a
            c[j] = ch.intercept
            R[j, j] = ch.variance()
        names = tuple(f"{s}[t-{i}]" if i else s for i in range(L + 1) for s in self.state_names)
        return LinearGaussianSpec(F=F, Q=Q, H=H, R=R, m0=m0, P0=P0, d=d, c=c, state_names=names)

    def is_exactly_gaussian(self) -> bool:
        return (self.process.innovations == "gaussian" and not np.any(self.process.jump_prob > 0)
                and all(ch.family == "gaussian" for ch in self.channels))

    def params(self):
        return {"channels": len(self.channels), "columns": len(self.columns), "max_lag": self.max_lag}


def column_table(model: MultiChannelModel) -> list[dict]:
    """Human-readable description of each observation column (for exports and the terminal)."""
    rows = []
    for j, col in enumerate(model.columns):
        ch = model.channels[col.channel]
        rows.append({"column": j, "label": col.label or ch.name, "channel": ch.name, "kind": ch.kind,
                     "delay": col.delay, "family": ch.family, "scale": ch.scale, "nu": ch.nu,
                     "intercept": ch.intercept, "loading": list(map(float, ch.loading)),
                     "taps": [[int(l), float(w)] for l, w in ch.taps]})
    return rows


def simulate_channels(model: MultiChannelModel, T: int, rng, availability: Optional[np.ndarray] = None):
    """Simulate a path and all columns; ``availability`` (T, n_cols) boolean masks which values are published."""
    x, y = model.simulate(T, rng)
    y = np.atleast_2d(y).reshape(T, -1)
    if availability is not None:
        y = np.where(availability, y, np.nan)
    return x, y
