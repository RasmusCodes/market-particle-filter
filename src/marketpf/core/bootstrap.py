"""The bootstrap particle filter (Gordon, Salmond & Smith 1993), written out step by step.

Goal: approximate the filtering distributions p(x_t | y_{0:t}) and the likelihood p(y_{0:T-1}) of a state-space
model when no closed form exists.  docs/math/04_bootstrap_filter.md derives every line below.

Algorithm with adaptive resampling (N particles, threshold tau):

    t = 0:  X_0^i ~ p_0                                    (sample the prior)
            w_0^i = g_0(y_0 | X_0^i)                        (weight by the likelihood)
    t > 0:  if ESS(W_{t-1}) < tau * N:                      (resample only when weights have degenerated)
                A^i ~ resample(W_{t-1}); X_{t-1}^i <- X_{t-1}^{A^i}; W_{t-1}^i <- 1/N
            X_t^i ~ f_t(. | X_{t-1}^i)                      (propagate: the "bootstrap" proposal is the dynamics)
            w_t^i = W_{t-1}^i g_t(y_t | X_t^i)             (reweight)
            W_t^i = w_t^i / sum_j w_t^j                     (normalize)

    likelihood increment  p^(y_t | y_{0:t-1}) = sum_i W_{t-1}^i g_t(y_t | X_t^i)
    log-likelihood        log p^(y_{0:T-1}) = sum_t log p^(y_t | y_{0:t-1})

The product of the increments is an *unbiased* estimator of p(y_{0:T-1}) (Del Moral 2004) for any N >= 1 when the
resampling times are fixed in advance; its logarithm is biased downwards by about half its variance.

Diagnostics recorded per step: ESS (after reweighting), whether resampling happened, how many distinct parents
survived it, the largest weight, the weight entropy, and optional genealogy (ancestor indices) for path-degeneracy
analysis.  Everything here is NumPy; nothing is delegated to a filtering library.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

from marketpf.core.resampling import resample
from marketpf.core.weights import DegenerateWeightsError
from marketpf.core.ssm import StateSpaceModel

DEFAULT_QUANTILES = (0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975)


@dataclass
class FilterResult:
    """Everything one filter run produced.  Arrays have a leading time axis of length T."""
    loglik: float
    loglik_inc: np.ndarray
    ess: np.ndarray
    resampled: np.ndarray
    n_unique: np.ndarray
    max_weight: np.ndarray
    entropy: np.ndarray
    mean: np.ndarray
    var: np.ndarray
    quantiles: dict = field(default_factory=dict)
    pit: Optional[np.ndarray] = None
    observed: Optional[np.ndarray] = None
    genealogy: Optional[np.ndarray] = None
    snapshots: dict = field(default_factory=dict)
    final_particles: Optional[np.ndarray] = None
    final_weights: Optional[np.ndarray] = None
    final_hist: Optional[np.ndarray] = None
    functionals: dict = field(default_factory=dict)
    state_names: tuple = ()
    meta: dict = field(default_factory=dict)

    @property
    def T(self) -> int:
        return len(self.loglik_inc)

    @property
    def sd(self) -> np.ndarray:
        return np.sqrt(self.var)

    def resampling_rate(self) -> float:
        return float(np.mean(self.resampled[1:])) if self.T > 1 else 0.0

    def to_frame(self):
        import pandas as pd
        cols = {"t": np.arange(self.T), "loglik_inc": self.loglik_inc, "ess": self.ess,
                "resampled": self.resampled, "n_unique": self.n_unique, "max_weight": self.max_weight,
                "entropy": self.entropy}
        for j, nm in enumerate(self.state_names):
            cols[f"{nm}_mean"] = self.mean[:, j]
            cols[f"{nm}_sd"] = np.sqrt(self.var[:, j])
            for q, arr in self.quantiles.items():
                cols[f"{nm}_q{q:g}"] = arr[:, j]
        if self.pit is not None:
            cols["pit"] = self.pit
        return pd.DataFrame(cols)


def weighted_quantiles(x: np.ndarray, W: np.ndarray, qs: Sequence[float]) -> np.ndarray:
    """Quantiles of a weighted sample (inverse of the weighted empirical CDF, midpoint convention)."""
    order = np.argsort(x, kind="stable")
    xs, ws = x[order], W[order]
    cw = np.cumsum(ws) - 0.5 * ws          # midpoint rule: a single particle of weight 1 has CDF 0.5 at itself
    return np.interp(qs, cw, xs)


class BootstrapFilter:
    """Bootstrap particle filter with adaptive resampling.

    Parameters
    ----------
    model : StateSpaceModel
    N : number of particles
    resampling : 'systematic' (default), 'stratified', 'multinomial' or 'residual'
    ess_threshold : resample when ESS < ess_threshold * N.  1.0 = every step, 0.0 = never (sequential importance
        sampling), 0.5 = the common default.
    rng / seed : a NumPy Generator or a ``marketpf.rng.CounterRNG``; ``seed`` builds a NumPy PCG64 generator.
    quantiles : posterior quantiles to record per step (None to skip; sorting costs O(N log N) per step).
    track_genealogy : keep every step's ancestor indices (T x N ints) for path-degeneracy diagnostics.
    snapshot_steps : steps at which to keep a copy of (particles, weights, ancestors) for plots; 'all' keeps every
        step (only sensible for small N).
    functionals : {name: fn(t, X, hist) -> (N,) values or None}.  Posterior mean, sd and quantiles of each function
        of the state are recorded at every step where fn returns values (e.g. a default probability, the probability
        that fair value exceeds the price, or a channel's predicted next observation).
    """

    def __init__(self, model: StateSpaceModel, N: int = 1000, resampling: str = "systematic",
                 ess_threshold: float = 0.5, rng=None, seed: Optional[int] = None,
                 quantiles: Optional[Sequence[float]] = DEFAULT_QUANTILES, track_genealogy: bool = False,
                 snapshot_steps: Any = None, compute_pit: bool = False, functionals: Optional[dict] = None):
        if N < 1:
            raise ValueError("N must be >= 1")
        self.model = model
        self.N = int(N)
        self.resampling = resampling
        self.ess_threshold = float(ess_threshold)
        self.rng = rng if rng is not None else np.random.default_rng(seed)
        self.seed = seed
        self.quantiles = tuple(quantiles) if quantiles else ()
        self.track_genealogy = track_genealogy
        self.snapshot_steps = snapshot_steps
        self.compute_pit = compute_pit
        self.functionals = dict(functionals or {})

    # ------------------------------------------------------------------------------------------------------------
    def run(self, y: Any, T: Optional[int] = None) -> FilterResult:
        model, N, rng = self.model, self.N, self.rng
        T = len(y) if T is None else T
        dx = model.dim
        L = int(getattr(model, "max_lag", 0))
        t0 = time.perf_counter()

        loglik_inc = np.zeros(T)
        ess_arr = np.zeros(T)
        resampled = np.zeros(T, dtype=bool)
        n_unique = np.full(T, N, dtype=np.int64)
        max_w = np.zeros(T)
        ent = np.zeros(T)
        mean = np.zeros((T, dx))
        var = np.zeros((T, dx))
        qarr = {q: np.zeros((T, dx)) for q in self.quantiles}
        pit = np.full(T, np.nan) if self.compute_pit else None
        observed = np.zeros(T, dtype=bool)
        genealogy = np.zeros((T, N), dtype=np.int32) if self.track_genealogy else None
        snaps: dict = {}
        fq = self.quantiles or (0.05, 0.5, 0.95)
        fout = {name: {"mean": np.full(T, np.nan), "sd": np.full(T, np.nan),
                       "quantiles": {q: np.full(T, np.nan) for q in fq}} for name in self.functionals}
        snap_all = self.snapshot_steps == "all"
        snap_set = set(self.snapshot_steps or []) if not snap_all else set()

        logW = np.full(N, -math.log(N))       # normalized log-weights carried into the next step
        X = None
        hist = None
        for t in range(T):
            A = None
            if t == 0:
                X = np.asarray(model.sample_initial(N, rng), dtype=float).reshape(N, dx)
                if L > 0:
                    hist = np.repeat(X[None], L + 1, axis=0)
            else:
                W_prev = np.exp(logW)
                ess_prev = 1.0 / np.dot(W_prev, W_prev)
                if self.ess_threshold >= 1.0 or ess_prev < self.ess_threshold * N:
                    A = resample(W_prev, rng, self.resampling)
                    X = X[A]
                    if hist is not None:
                        hist = hist[:, A]
                    logW = np.full(N, -math.log(N))
                    resampled[t] = True
                    n_unique[t] = np.unique(A).size
                X = np.asarray(model.sample_transition(t, X, rng), dtype=float).reshape(N, dx)
                if hist is not None:
                    hist = np.concatenate([X[None], hist[:-1]], axis=0)
            if genealogy is not None:
                genealogy[t] = A if A is not None else np.arange(N)

            y_t = y[t]
            loginc = np.asarray(model.log_likelihood(t, X, y_t, hist), dtype=float)
            if loginc.shape != (N,):
                loginc = np.broadcast_to(loginc, (N,)).copy()
            loginc = np.where(np.isnan(loginc), -np.inf, loginc)
            observed[t] = bool(np.any(loginc != 0.0))
            if self.compute_pit and observed[t]:
                cdf = model.obs_cdf(t, X, y_t, hist)
                if cdf is not None:
                    pit[t] = float(np.dot(np.exp(logW), cdf))

            lw = logW + loginc
            m = np.max(lw)
            if not np.isfinite(m):
                raise DegenerateWeightsError(f"all {N} particles have zero likelihood at t={t}")
            w = np.exp(lw - m)
            s = w.sum()
            loglik_inc[t] = m + math.log(s)          # log sum_i W_{t-1}^i g_t(y_t | X_t^i)
            W = w / s
            logW = lw - loglik_inc[t]                # normalized log-weights, kept in log space (no underflow)

            ess_arr[t] = 1.0 / np.dot(W, W)
            max_w[t] = W.max()
            nz = W[W > 0]
            ent[t] = -np.sum(nz * np.log(nz))
            mu = W @ X
            mean[t] = mu
            var[t] = W @ (X - mu) ** 2
            if self.quantiles:
                for j in range(dx):
                    qv = weighted_quantiles(X[:, j], W, self.quantiles)
                    for k, q in enumerate(self.quantiles):
                        qarr[q][t, j] = qv[k]
            for name, fn in self.functionals.items():
                vals = fn(t, X, hist)
                if vals is None:
                    continue
                vals = np.asarray(vals, dtype=float)
                fm = float(W @ vals)
                fout[name]["mean"][t] = fm
                fout[name]["sd"][t] = math.sqrt(max(float(W @ (vals - fm) ** 2), 0.0))
                qv = weighted_quantiles(vals, W, fq)
                for k, q in enumerate(fq):
                    fout[name]["quantiles"][q][t] = qv[k]
            if snap_all or t in snap_set:
                snaps[t] = {"x": X.copy(), "W": W.copy(), "A": None if A is None else A.copy(),
                            "resampled": bool(resampled[t])}

        elapsed = time.perf_counter() - t0
        return FilterResult(
            loglik=float(loglik_inc.sum()), loglik_inc=loglik_inc, ess=ess_arr, resampled=resampled,
            n_unique=n_unique, max_weight=max_w, entropy=ent, mean=mean, var=var, quantiles=qarr, pit=pit,
            observed=observed, genealogy=genealogy, snapshots=snaps, final_particles=X.copy(),
            final_weights=np.exp(logW), final_hist=None if hist is None else hist.copy(), functionals=fout,
            state_names=tuple(model.state_names),
            meta={"N": N, "resampling": self.resampling, "ess_threshold": self.ess_threshold,
                  "model": type(model).__name__, "seconds": elapsed, "T": T,
                  "rng": type(self.rng).__name__, "seed": self.seed},
        )


def run_bootstrap(model: StateSpaceModel, y, N: int = 1000, **kw) -> FilterResult:
    """Convenience wrapper: ``BootstrapFilter(model, N, **kw).run(y)``."""
    return BootstrapFilter(model, N, **kw).run(y)
