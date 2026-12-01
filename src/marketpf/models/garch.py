"""Simple volatility baselines written from scratch: EWMA (RiskMetrics) and GARCH(1,1) by maximum likelihood.

    EWMA      s2_{t+1} = lam s2_t + (1 - lam) r_t^2,  lam = 0.94 (daily)
    GARCH     s2_{t+1} = omega + alpha r_t^2 + beta s2_t,  omega > 0, alpha, beta >= 0, alpha + beta < 1
              log L = sum_t -1/2 [log 2 pi + log s2_t + r_t^2 / s2_t]   (Gaussian quasi-likelihood)

They are the baselines every latent-volatility model must beat: a stochastic-volatility particle filter that cannot
outforecast GARCH(1,1) out of sample has not earned its complexity.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import optimize


def ewma_variance(r: np.ndarray, lam: float = 0.94, s2_0: float | None = None) -> np.ndarray:
    """One-step-ahead variance forecasts: out[t] is the forecast of Var(r_t) made after r_{t-1}."""
    r = np.asarray(r, dtype=float)
    out = np.empty_like(r)
    s2 = float(np.var(r[:250])) if s2_0 is None else s2_0
    for t in range(r.size):
        out[t] = s2
        s2 = lam * s2 + (1 - lam) * r[t] * r[t]
    return out


def garch_filter(r: np.ndarray, omega: float, alpha: float, beta: float, s2_0: float | None = None) -> np.ndarray:
    r = np.asarray(r, dtype=float)
    out = np.empty_like(r)
    s2 = omega / max(1e-12, 1 - alpha - beta) if s2_0 is None else s2_0
    for t in range(r.size):
        out[t] = s2
        s2 = omega + alpha * r[t] * r[t] + beta * s2
    return out


def garch_loglik(r: np.ndarray, omega: float, alpha: float, beta: float) -> float:
    s2 = garch_filter(r, omega, alpha, beta)
    return float(-0.5 * np.sum(np.log(2 * math.pi) + np.log(s2) + r * r / s2))


def fit_garch(r: np.ndarray) -> dict:
    """Gaussian QMLE of GARCH(1,1) with variance targeting off; parameters through a smooth reparametrization."""
    r = np.asarray(r, dtype=float)
    v = float(np.var(r))

    def unpack(th):
        a, b = 1 / (1 + math.exp(-th[1])), 1 / (1 + math.exp(-th[2]))
        alpha = a * 0.5
        beta = (1 - alpha) * b * 0.9995
        return math.exp(th[0]), alpha, beta

    def nll(th):
        om, al, be = unpack(th)
        return -garch_loglik(r, om, al, be)

    x0 = np.array([math.log(v * 0.02), math.log(0.16 / 0.84), math.log(0.95 / 0.05)])
    res = optimize.minimize(nll, x0, method="Nelder-Mead", options={"maxiter": 2000, "xatol": 1e-6, "fatol": 1e-6})
    om, al, be = unpack(res.x)
    return {"omega": om, "alpha": al, "beta": be, "loglik": -float(res.fun), "persistence": al + be,
            "uncond_vol": math.sqrt(om / (1 - al - be))}
