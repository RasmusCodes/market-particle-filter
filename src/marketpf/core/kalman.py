"""Kalman-family filters written from scratch: the exact Kalman filter, the RTS smoother, the extended Kalman
filter (EKF) and the unscented Kalman filter (UKF).

The Kalman filter is the particle filter's exact special case: when p_0, f_t and g_t are all Gaussian and linear,
every filtering distribution is Gaussian and is carried exactly by its mean and covariance
(docs/math/05_kalman.md derives the recursion from Gaussian conditioning):

    predict   m_t^- = F m_{t-1} + d                 P_t^- = F P_{t-1} F' + Q
    innovate  v_t   = y_t - (H m_t^- + c)           S_t   = H P_t^- H' + R
    gain      K_t   = P_t^- H' S_t^{-1}
    update    m_t   = m_t^- + K_t v_t               P_t   = (I - K_t H) P_t^- (I - K_t H)' + K_t R K_t'   (Joseph)
    likelihood  log p(y_t | y_{0:t-1}) = -1/2 [ k log 2 pi + log det S_t + v_t' S_t^{-1} v_t ]

Conventions match the particle filters: x_0 ~ N(m0, P0) is the prior of the *first* state (no prediction step at
t = 0), and NaN entries of y_t are missing (their rows are dropped from H, c and R for that step).

Numerical choices: the Joseph form keeps P symmetric positive semi-definite under rounding (the short form
(I - K H) P^- loses symmetry); S is factorized with a Cholesky decomposition instead of being inverted; P is
re-symmetrized after every step.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from marketpf.core.ssm import LinearGaussianSpec

LOG2PI = math.log(2.0 * math.pi)


@dataclass
class KalmanResult:
    loglik: float
    loglik_inc: np.ndarray
    mean: np.ndarray            # filtered means m_t                (T, n)
    cov: np.ndarray             # filtered covariances P_t          (T, n, n)
    pred_mean: np.ndarray       # one-step predictions m_t^-        (T, n)
    pred_cov: np.ndarray        # P_t^-                             (T, n, n)
    innovations: list = field(default_factory=list)   # (v_t, S_t) per step (None when nothing observed)
    state_names: tuple = ()

    @property
    def sd(self) -> np.ndarray:
        return np.sqrt(np.einsum("tii->ti", self.cov))


def _chol_solve_logdet(S: np.ndarray, v: np.ndarray):
    """Return S^{-1} v, log det S and the Cholesky factor (raises LinAlgError if S is not positive definite)."""
    Lc = np.linalg.cholesky(S)
    z = np.linalg.solve(Lc, v)
    Sinv_v = np.linalg.solve(Lc.T, z)
    logdet = 2.0 * np.sum(np.log(np.diag(Lc)))
    return Sinv_v, logdet, Lc, z


def kalman_filter(y: np.ndarray, spec: LinearGaussianSpec) -> KalmanResult:
    """Exact Kalman filter for the model in ``spec``; y has shape (T,) or (T, k) with NaN = missing."""
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    T, k = y.shape
    m = np.asarray(spec.m0, dtype=float).reshape(-1)
    P = np.asarray(spec.P0, dtype=float)
    n = m.size
    I = np.eye(n)
    means = np.zeros((T, n)); covs = np.zeros((T, n, n))
    pmeans = np.zeros((T, n)); pcovs = np.zeros((T, n, n))
    ll = np.zeros(T)
    innov = []
    for t in range(T):
        if t > 0:
            F = spec.at("F", t); Q = spec.at("Q", t); d = spec.at("d", t)
            m = F @ m + (d if d is not None else 0.0)
            P = F @ P @ F.T + Q
        pmeans[t] = m; pcovs[t] = P
        obs = ~np.isnan(y[t])
        if obs.any():
            H = spec.at("H", t)[obs]
            R = spec.at("R", t)[np.ix_(obs, obs)]
            c = spec.at("c", t)
            yhat = H @ m + (c[obs] if c is not None else 0.0)
            v = y[t, obs] - yhat
            S = H @ P @ H.T + R
            S = 0.5 * (S + S.T)
            Sinv_v, logdet, Lc, z = _chol_solve_logdet(S, v)
            # gain K = P H' S^{-1}, computed by two triangular solves rather than an explicit inverse
            PHt = P @ H.T
            K = np.linalg.solve(Lc.T, np.linalg.solve(Lc, PHt.T)).T
            m = m + K @ v
            IKH = I - K @ H
            P = IKH @ P @ IKH.T + K @ R @ K.T
            P = 0.5 * (P + P.T)
            ll[t] = -0.5 * (obs.sum() * LOG2PI + logdet + float(z @ z))
            innov.append((v, S))
        else:
            innov.append(None)
        means[t] = m; covs[t] = P
    return KalmanResult(float(ll.sum()), ll, means, covs, pmeans, pcovs, innov, tuple(spec.state_names))


def rts_smoother(kf: KalmanResult, spec: LinearGaussianSpec) -> tuple[np.ndarray, np.ndarray]:
    """Rauch-Tung-Striebel smoother: p(x_t | y_{0:T-1}) = N(ms_t, Ps_t), by a backward pass over the filter output.

        G_t  = P_t F' (P_{t+1}^-)^{-1}
        ms_t = m_t + G_t (ms_{t+1} - m_{t+1}^-)
        Ps_t = P_t + G_t (Ps_{t+1} - P_{t+1}^-) G_t'
    """
    T, n = kf.mean.shape
    ms = kf.mean.copy(); Ps = kf.cov.copy()
    for t in range(T - 2, -1, -1):
        F = spec.at("F", t + 1)
        G = np.linalg.solve(kf.pred_cov[t + 1].T, (kf.cov[t] @ F.T).T).T
        ms[t] = kf.mean[t] + G @ (ms[t + 1] - kf.pred_mean[t + 1])
        Ps[t] = kf.cov[t] + G @ (Ps[t + 1] - kf.pred_cov[t + 1]) @ G.T
        Ps[t] = 0.5 * (Ps[t] + Ps[t].T)
    return ms, Ps


class KalmanFilter:
    """Object wrapper so experiments can treat the Kalman filter like the particle filters: ``.run(y)``."""

    def __init__(self, spec: LinearGaussianSpec):
        self.spec = spec

    @classmethod
    def from_model(cls, model) -> "KalmanFilter":
        spec = model.linear_gaussian()
        if spec is None:
            raise ValueError(f"{type(model).__name__} has no exact linear-Gaussian representation")
        return cls(spec)

    def run(self, y) -> KalmanResult:
        return kalman_filter(y, self.spec)


# ---------------------------------------------------------------------------------------------------------------
# Nonlinear Kalman approximations
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class NonlinearGaussianSpec:
    """x_t = f(t, x_{t-1}) + w_t, w ~ N(0, Q);  y_t = h(t, x_t) + v_t, v ~ N(0, R);  x_0 ~ N(m0, P0).

    ``F_jac(t, x)`` and ``H_jac(t, x)`` are the Jacobians the EKF needs (finite differences if omitted).
    """
    f: Callable
    h: Callable
    Q: np.ndarray
    R: np.ndarray
    m0: np.ndarray
    P0: np.ndarray
    F_jac: Optional[Callable] = None
    H_jac: Optional[Callable] = None
    state_names: tuple = ()


def _num_jac(fun: Callable, t: int, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    fx = np.atleast_1d(fun(t, x))
    J = np.zeros((fx.size, x.size))
    for j in range(x.size):
        dx = np.zeros_like(x); dx[j] = eps * max(1.0, abs(x[j]))
        J[:, j] = (np.atleast_1d(fun(t, x + dx)) - np.atleast_1d(fun(t, x - dx))) / (2 * dx[j])
    return J


def _gaussian_update(m, P, y_obs, yhat, S, C, loglik_list):
    """Shared update given predicted observation yhat, its covariance S and cross-covariance C = Cov(x, y)."""
    obs = ~np.isnan(y_obs)
    if not obs.any():
        loglik_list.append(0.0)
        return m, P
    S = S[np.ix_(obs, obs)]; C = C[:, obs]
    v = y_obs[obs] - yhat[obs]
    S = 0.5 * (S + S.T)
    Sinv_v, logdet, Lc, z = _chol_solve_logdet(S, v)
    K = np.linalg.solve(Lc.T, np.linalg.solve(Lc, C.T)).T
    m = m + K @ v
    P = P - K @ S @ K.T
    P = 0.5 * (P + P.T)
    loglik_list.append(-0.5 * (obs.sum() * LOG2PI + logdet + float(z @ z)))
    return m, P


def extended_kalman_filter(y: np.ndarray, spec: NonlinearGaussianSpec) -> KalmanResult:
    """EKF: propagate the mean through f and h, the covariance through their Jacobians (first-order Taylor)."""
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    T = y.shape[0]
    m = np.asarray(spec.m0, float).reshape(-1); P = np.asarray(spec.P0, float)
    n = m.size
    Fj = spec.F_jac or (lambda t, x: _num_jac(spec.f, t, x))
    Hj = spec.H_jac or (lambda t, x: _num_jac(spec.h, t, x))
    means = np.zeros((T, n)); covs = np.zeros((T, n, n)); pm = np.zeros((T, n)); pc = np.zeros((T, n, n))
    ll: list = []
    for t in range(T):
        if t > 0:
            F = np.atleast_2d(Fj(t, m))
            m = np.atleast_1d(spec.f(t, m)).astype(float)
            P = F @ P @ F.T + spec.Q
        pm[t] = m; pc[t] = P
        H = np.atleast_2d(Hj(t, m))
        yhat = np.atleast_1d(spec.h(t, m)).astype(float)
        S = H @ P @ H.T + spec.R
        C = P @ H.T
        m, P = _gaussian_update(m, P, y[t], yhat, S, C, ll)
        means[t] = m; covs[t] = P
    lla = np.array(ll)
    return KalmanResult(float(lla.sum()), lla, means, covs, pm, pc, [], tuple(spec.state_names))


def sigma_points(m: np.ndarray, P: np.ndarray, alpha: float = 1.0, beta: float = 2.0, kappa: float = 0.0):
    """Scaled unscented-transform sigma points (Julier 2002; Wan & van der Merwe 2000).

    2n + 1 points m, m +/- sqrt((n + lambda) P)_j with lambda = alpha^2 (n + kappa) - n; mean weights
    Wm_0 = lambda / (n + lambda), covariance weight Wc_0 = Wm_0 + 1 - alpha^2 + beta, others 1 / (2 (n + lambda)).
    They match the mean and covariance of N(m, P) exactly, and push them through a nonlinearity to second order.
    """
    n = m.size
    lam = alpha ** 2 * (n + kappa) - n
    Lc = np.linalg.cholesky((n + lam) * P)
    pts = np.vstack([m, m + Lc.T, m - Lc.T])
    Wm = np.full(2 * n + 1, 1.0 / (2 * (n + lam)))
    Wc = Wm.copy()
    Wm[0] = lam / (n + lam)
    Wc[0] = Wm[0] + 1.0 - alpha ** 2 + beta
    return pts, Wm, Wc


def unscented_kalman_filter(y: np.ndarray, spec: NonlinearGaussianSpec, alpha: float = 1.0, beta: float = 2.0,
                            kappa: float = 0.0) -> KalmanResult:
    """UKF: propagate deterministic sigma points through f and h instead of linearizing."""
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    T = y.shape[0]
    m = np.asarray(spec.m0, float).reshape(-1); P = np.asarray(spec.P0, float)
    n = m.size
    means = np.zeros((T, n)); covs = np.zeros((T, n, n)); pm = np.zeros((T, n)); pc = np.zeros((T, n, n))
    ll: list = []
    for t in range(T):
        if t > 0:
            pts, Wm, Wc = sigma_points(m, P, alpha, beta, kappa)
            fx = np.array([np.atleast_1d(spec.f(t, p)) for p in pts], dtype=float)
            m = Wm @ fx
            dfx = fx - m
            P = (Wc[:, None] * dfx).T @ dfx + spec.Q
            P = 0.5 * (P + P.T)
        pm[t] = m; pc[t] = P
        pts, Wm, Wc = sigma_points(m, P, alpha, beta, kappa)
        hx = np.array([np.atleast_1d(spec.h(t, p)) for p in pts], dtype=float)
        yhat = Wm @ hx
        dh = hx - yhat
        dx = pts - m
        S = (Wc[:, None] * dh).T @ dh + spec.R
        C = (Wc[:, None] * dx).T @ dh
        m, P = _gaussian_update(m, P, y[t], yhat, S, C, ll)
        means[t] = m; covs[t] = P
    lla = np.array(ll)
    return KalmanResult(float(lla.sum()), lla, means, covs, pm, pc, [], tuple(spec.state_names))
