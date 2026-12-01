"""Importance weights: normalization in log space, effective sample size and degeneracy measures.

Notation (docs/math/02_importance_sampling.md derives all of it):

    unnormalized log-weights   l_i = log w_i
    normalized weights         W_i = w_i / sum_j w_j
    effective sample size      ESS = 1 / sum_i W_i^2            (Kong 1992; Liu 1996)

Why log space?  Likelihoods of informative observations underflow: with a Gaussian observation of standard
deviation 0.01 and particles 0.5 away, g = exp(-1250) = 0 in double precision for every particle, and the naive
w / w.sum() is 0/0.  Subtracting the maximum first (the log-sum-exp trick) keeps the largest weight at exactly 1:

    W_i = exp(l_i - m) / sum_j exp(l_j - m),   m = max_j l_j

which is exact algebra and never overflows; at least one term of the denominator equals 1.
"""
from __future__ import annotations

import math

import numpy as np


class DegenerateWeightsError(FloatingPointError):
    """All particles have zero likelihood (every log-weight is -inf or NaN)."""


def logsumexp(logw: np.ndarray) -> float:
    """log(sum(exp(logw))) without overflow or underflow."""
    lw = np.asarray(logw, dtype=float)
    m = np.max(lw)
    if not np.isfinite(m):
        return float(m) if m == np.inf else -math.inf
    return float(m + math.log(np.sum(np.exp(lw - m))))


def log_normalize(logw: np.ndarray) -> tuple[np.ndarray, float]:
    """Normalize log-weights.

    Returns ``(W, log_mean_w)``: the normalized weights and log((1/N) sum_i w_i).  The second number is the
    particle estimate of the likelihood increment when the incoming weights were uniform; the bootstrap filter
    combines it with the previous weights itself (see ``bootstrap.py``).
    """
    lw = np.asarray(logw, dtype=float)
    lw = np.where(np.isnan(lw), -np.inf, lw)
    m = np.max(lw)
    if not np.isfinite(m):
        raise DegenerateWeightsError("all particle weights are zero: the observation is impossible under every "
                                     "particle (check the observation model or use heavier tails)")
    w = np.exp(lw - m)
    s = w.sum()
    return w / s, float(m + math.log(s) - math.log(lw.size))


def ess(W: np.ndarray) -> float:
    """Effective sample size 1 / sum W_i^2 of normalized weights (between 1 and N)."""
    W = np.asarray(W, dtype=float)
    return float(1.0 / np.dot(W, W))


def ess_from_log(logw: np.ndarray) -> float:
    """ESS computed directly from log-weights: exp(2 LSE(l) - LSE(2 l))."""
    lw = np.asarray(logw, dtype=float)
    return float(math.exp(2.0 * logsumexp(lw) - logsumexp(2.0 * lw)))


def entropy(W: np.ndarray) -> float:
    """Shannon entropy -sum W log W of the weights; exp(entropy) is the 'perplexity' particle count."""
    W = np.asarray(W, dtype=float)
    nz = W[W > 0]
    return float(-np.sum(nz * np.log(nz)))


def weight_diagnostics(W: np.ndarray) -> dict:
    """Degeneracy summary of one weight vector.

    * ess / N            1 = equal weights, 1/N = one particle carries everything
    * perplexity / N     exp(entropy) / N, a second effective-size measure that is less sensitive to the largest weight
    * max_weight         the largest normalized weight
    * cv2                squared coefficient of variation of the weights, N * sum W^2 - 1 = N / ESS - 1
    """
    W = np.asarray(W, dtype=float)
    n = W.size
    e = ess(W)
    return {
        "ess": e,
        "ess_frac": e / n,
        "perplexity_frac": math.exp(entropy(W)) / n,
        "max_weight": float(W.max()),
        "cv2": n / e - 1.0,
    }
