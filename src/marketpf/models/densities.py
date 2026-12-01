"""Observation-noise families used by the models: log-densities, CDFs and samplers.

    gaussian    N(0, s^2)                       light tails: an observation 6 s away costs 18 nats of log-likelihood
    student_t   s * t_nu                        heavy tails: the same observation costs only ~(nu+1)/2 * log(1 + 36/nu)
    laplace     Laplace(0, s)                   exponential tails
    mixture     (1 - eps) N(0, s^2) + eps N(0, (k s)^2)   Gaussian with an outlier component

Why tails matter for a particle filter: the weight of a particle is its likelihood.  With Gaussian noise a single
outlier observation makes the likelihood of every particle tiny *and very unequal*, so one particle takes all the
weight (ESS -> 1) and the filter jumps toward the outlier.  A Student-t density bounds the influence of any single
observation (its score is redescending), which is the probabilistic version of robust statistics
(docs/math/07_heavy_tails.md).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import special, stats

LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


def t_logconst(nu: float) -> float:
    return special.gammaln((nu + 1.0) / 2.0) - special.gammaln(nu / 2.0) - 0.5 * math.log(nu * math.pi)


def logpdf(family: str, resid, scale: float, nu: float = 5.0, eps: float = 0.05, k: float = 10.0):
    """log p(resid) for residual = observation - prediction, vectorized over particles."""
    z = np.asarray(resid, dtype=float) / scale
    if family == "gaussian":
        return -0.5 * z * z - math.log(scale) - LOG_SQRT_2PI
    if family == "student_t":
        return t_logconst(nu) - math.log(scale) - 0.5 * (nu + 1.0) * np.log1p(z * z / nu)
    if family == "laplace":
        return -np.abs(z) - math.log(2.0 * scale)
    if family == "mixture":
        a = math.log1p(-eps) - 0.5 * z * z - math.log(scale) - LOG_SQRT_2PI
        b = math.log(eps) - 0.5 * (z / k) ** 2 - math.log(scale * k) - LOG_SQRT_2PI
        return np.logaddexp(a, b)
    raise ValueError(f"unknown noise family {family!r}")


def cdf(family: str, resid, scale: float, nu: float = 5.0, eps: float = 0.05, k: float = 10.0):
    z = np.asarray(resid, dtype=float) / scale
    if family == "gaussian":
        return special.ndtr(z)
    if family == "student_t":
        return stats.t.cdf(z, nu)
    if family == "laplace":
        return np.where(z < 0, 0.5 * np.exp(z), 1.0 - 0.5 * np.exp(-z))
    if family == "mixture":
        return (1 - eps) * special.ndtr(z) + eps * special.ndtr(z / k)
    raise ValueError(f"unknown noise family {family!r}")


def variance(family: str, scale: float, nu: float = 5.0, eps: float = 0.05, k: float = 10.0) -> float:
    if family == "gaussian":
        return scale ** 2
    if family == "student_t":
        return scale ** 2 * nu / (nu - 2.0) if nu > 2 else math.inf
    if family == "laplace":
        return 2.0 * scale ** 2
    if family == "mixture":
        return scale ** 2 * ((1 - eps) + eps * k * k)
    raise ValueError(family)


def standard_gamma(rng, shape: float, size: int) -> np.ndarray:
    """Gamma(shape, 1) variates.  NumPy generators have their own; for CounterRNG use Marsaglia & Tsang (2000)."""
    if hasattr(rng, "standard_gamma"):
        return rng.standard_gamma(shape, size)
    boost = shape < 1.0
    a = shape + 1.0 if boost else shape
    d = a - 1.0 / 3.0
    c = 1.0 / math.sqrt(9.0 * d)
    out = np.empty(size)
    todo = np.arange(size)
    while todo.size:
        x = rng.standard_normal(todo.size)
        u = rng.random(todo.size)
        v = (1.0 + c * x) ** 3
        ok = (v > 0) & (np.log(np.maximum(u, 1e-300)) < 0.5 * x * x + d - d * v + d * np.log(np.maximum(v, 1e-300)))
        out[todo[ok]] = d * v[ok]
        todo = todo[~ok]
    if boost:
        out *= rng.random(size) ** (1.0 / shape)
    return out


def sample(family: str, rng, size, scale: float, nu: float = 5.0, eps: float = 0.05, k: float = 10.0):
    n = int(np.prod(size)) if not isinstance(size, int) else size
    if family == "gaussian":
        z = rng.standard_normal(n)
    elif family == "student_t":
        g = standard_gamma(rng, nu / 2.0, n) * (2.0 / nu)       # chi^2_nu / nu
        z = rng.standard_normal(n) / np.sqrt(g)
    elif family == "laplace":
        u = rng.random(n) - 0.5
        z = -np.sign(u) * np.log1p(-2.0 * np.abs(u))
    elif family == "mixture":
        u = rng.random(n)
        z = rng.standard_normal(n) * np.where(u < eps, k, 1.0)
    else:
        raise ValueError(family)
    return (scale * z).reshape(size)
