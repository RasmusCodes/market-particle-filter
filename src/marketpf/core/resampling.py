"""Resampling schemes, all written as one inverse-CDF lookup on a set of sorted uniforms.

Resampling replaces a weighted particle system {(X_i, W_i)} by an unweighted one {X_{A_1}, ..., X_{A_N}} whose
ancestor indices A satisfy the unbiasedness condition

    E[ #{n : A_n = i} ] = N * W_i            for every particle i.

Every scheme below draws N points U_(1) <= ... <= U_(N) in [0, 1) and returns A_n = F^{-1}(U_(n)), where F is the
step CDF of the weights, C_i = W_1 + ... + W_i:

    A_n = min{ i : C_i > U_(n) }.

They differ only in how the uniforms are produced (docs/math/03_resampling.md derives the variances):

    multinomial   U_(n) = order statistics of N iid U(0,1)                    Var(N_i) = N W_i (1 - W_i)
    stratified    U_(n) = (n - 1 + V_n) / N,  V_n iid U(0,1)                  Var(N_i) <= multinomial
    systematic    U_(n) = (n - 1 + V) / N,    one V ~ U(0,1)                  N_i in {floor(N W_i), ceil(N W_i)}
    residual      floor(N W_i) copies kept deterministically, the remainder resampled multinomially

Sorted uniforms for multinomial resampling come from normalized exponential spacings in O(N) instead of sorting
(O(N log N)): if E_1..E_{N+1} are iid Exp(1) and S_k = E_1 + ... + E_k then (S_1/S_{N+1}, ..., S_N/S_{N+1}) has the
law of the order statistics of N uniforms.

Each function takes normalized weights ``W``, an optional number of draws ``M`` (default N) and a generator ``rng``
(NumPy Generator or ``marketpf.rng.CounterRNG``).  The uniforms each scheme consumes, in order, are documented so
that the JavaScript engine reproduces them exactly.
"""
from __future__ import annotations

from typing import Callable

import numpy as np


def inverse_cdf(su: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Vectorized A_n = min{i : C_i > su_n} for sorted uniforms su (binary search, O(M log N))."""
    cdf = np.cumsum(W)
    cdf[-1] = 1.0 + 1e-12          # guard: rounding can leave the last cumulative weight just below 1
    return np.searchsorted(cdf, su, side="right").astype(np.int64)


def inverse_cdf_loop(su: np.ndarray, W: np.ndarray) -> np.ndarray:
    """The same lookup as a single merge pass, O(M + N): the textbook algorithm, kept for teaching and tests."""
    M, N = len(su), len(W)
    A = np.empty(M, dtype=np.int64)
    j, s = 0, W[0]
    for n in range(M):
        while su[n] >= s and j < N - 1:      # >= gives min{i : C_i > u}, the same tie rule as searchsorted 'right'
            j += 1
            s += W[j]
        A[n] = j
    return A


def uniform_spacings(M: int, rng) -> np.ndarray:
    """M sorted U(0,1) variates via normalized exponential spacings (consumes M + 1 uniforms)."""
    e = -np.log1p(-rng.random(M + 1))
    z = np.cumsum(e)
    return z[:-1] / z[-1]


def multinomial(W: np.ndarray, rng, M: int | None = None) -> np.ndarray:
    """Multinomial resampling: N iid draws from the weighted empirical distribution."""
    M = len(W) if M is None else M
    return inverse_cdf(uniform_spacings(M, rng), W)


def stratified(W: np.ndarray, rng, M: int | None = None) -> np.ndarray:
    """Stratified resampling: one uniform in each stratum [(n-1)/M, n/M) (consumes M uniforms)."""
    M = len(W) if M is None else M
    su = (np.arange(M) + rng.random(M)) / M
    return inverse_cdf(su, W)


def systematic(W: np.ndarray, rng, M: int | None = None) -> np.ndarray:
    """Systematic resampling: a single uniform shifted by 1/M (consumes 1 uniform)."""
    M = len(W) if M is None else M
    su = (np.arange(M) + rng.random(1)[0]) / M
    return inverse_cdf(su, W)


def residual(W: np.ndarray, rng, M: int | None = None) -> np.ndarray:
    """Residual resampling: keep floor(M W_i) copies, draw the rest multinomially from the residual weights."""
    M = len(W) if M is None else M
    MW = M * np.asarray(W, dtype=float)
    counts = np.floor(MW).astype(np.int64)
    R = int(M - counts.sum())
    A_det = np.repeat(np.arange(len(W)), counts)
    if R == 0:
        return A_det
    res = MW - counts
    res = res / res.sum()
    A_rand = multinomial(res, rng, R)
    return np.sort(np.concatenate([A_det, A_rand]))


RESAMPLERS: dict[str, Callable] = {
    "multinomial": multinomial,
    "stratified": stratified,
    "systematic": systematic,
    "residual": residual,
}


def offspring_counts(A: np.ndarray, N: int) -> np.ndarray:
    """Number of children of each of the N parents."""
    return np.bincount(np.asarray(A, dtype=np.int64), minlength=N)


def resample(W: np.ndarray, rng, scheme: str = "systematic", M: int | None = None) -> np.ndarray:
    try:
        fn = RESAMPLERS[scheme]
    except KeyError:
        raise ValueError(f"unknown resampling scheme {scheme!r}; choose from {sorted(RESAMPLERS)}") from None
    return fn(np.asarray(W, dtype=float), rng, M)
