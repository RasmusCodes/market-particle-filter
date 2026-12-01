"""Kalman-family filters: exactness checks and agreement with statsmodels and filterpy."""
import math

import numpy as np
import pytest

from marketpf.core.kalman import (extended_kalman_filter, kalman_filter, rts_smoother, sigma_points,
                                  unscented_kalman_filter)
from marketpf.core.ssm import LinearGaussianSpec
from marketpf.models.linear_gaussian import LinearGaussianModel, LocalLevelModel
from marketpf.models.nonlinear import UNGM, NonlinearityFamily


def brute_force_posterior(spec, y):
    """Exact joint-Gaussian conditioning of all states on all observations (small T only)."""
    T = len(y)
    F, Q, R, m0, P0 = (float(spec.F[0, 0]), float(spec.Q[0, 0]), float(spec.R[0, 0]), float(spec.m0[0]), float(spec.P0[0, 0]))
    mx = np.array([m0 * F ** t for t in range(T)])
    C = np.zeros((T, T))
    for s in range(T):
        for t in range(T):
            lo = min(s, t)
            var = P0 * F ** (2 * lo) + sum(Q * F ** (2 * (lo - k)) for k in range(1, lo + 1))
            C[s, t] = var * F ** abs(t - s)
    obs = ~np.isnan(y)
    Cyy = C[np.ix_(obs, obs)] + R * np.eye(obs.sum())
    Cxy = C[:, obs]
    mean = mx + Cxy @ np.linalg.solve(Cyy, y[obs] - mx[obs])
    cov = C - Cxy @ np.linalg.solve(Cyy, Cxy.T)
    sign, logdet = np.linalg.slogdet(Cyy)
    r = y[obs] - mx[obs]
    ll = -0.5 * (obs.sum() * math.log(2 * math.pi) + logdet + r @ np.linalg.solve(Cyy, r))
    return mean, cov, ll


def test_kalman_likelihood_and_smoother_equal_brute_force(rng):
    m = LinearGaussianModel([[0.9]], [[0.3]], [[1.0]], [[0.5]], [0.2], [[1.5]])
    x, y = m.simulate(25, rng)
    y[[4, 11]] = np.nan
    spec = m.linear_gaussian()
    kf = kalman_filter(y, spec)
    mean, cov, ll = brute_force_posterior(spec, y)
    assert np.isclose(kf.loglik, ll, atol=1e-9)
    ms, Ps = rts_smoother(kf, spec)
    assert np.allclose(ms[:, 0], mean, atol=1e-9)
    assert np.allclose(Ps[:, 0, 0], np.diag(cov), atol=1e-9)
    # the filtered value at the last step equals the smoothed one
    assert np.isclose(kf.mean[-1, 0], ms[-1, 0])


def test_multivariate_kalman_with_missing_rows(rng):
    F = np.array([[1.0, 1.0], [0.0, 1.0]]); Q = np.diag([0.01, 0.001])
    H = np.array([[1.0, 0.0], [1.0, 0.5]]); R = np.diag([0.2, 0.4])
    m = LinearGaussianModel(F, Q, H, R, [0.0, 0.1], np.eye(2))
    x, y = m.simulate(60, rng)
    y[5, 0] = np.nan; y[6, :] = np.nan
    kf = kalman_filter(y, m.linear_gaussian())
    assert np.isfinite(kf.loglik)
    for t in range(60):          # Joseph form keeps covariances symmetric positive definite
        assert np.allclose(kf.cov[t], kf.cov[t].T)
        assert np.all(np.linalg.eigvalsh(kf.cov[t]) > 0)


def test_ekf_and_ukf_reduce_to_kalman_for_linear_models(rng):
    m = NonlinearityFamily(kappa=0.0, phi=0.8, sigma_x=1.0, sigma_y=0.5)
    x, y = m.simulate(80, rng)
    lin = LinearGaussianSpec(F=np.array([[0.8]]), Q=np.eye(1), H=np.eye(1), R=np.array([[0.25]]),
                             m0=np.zeros(1), P0=np.array([[m.s0 ** 2]]))
    kf = kalman_filter(y, lin)
    ekf = extended_kalman_filter(y, m.nonlinear_gaussian())
    ukf = unscented_kalman_filter(y, m.nonlinear_gaussian())
    assert np.allclose(ekf.mean, kf.mean, atol=1e-10) and np.isclose(ekf.loglik, kf.loglik)
    assert np.allclose(ukf.mean, kf.mean, atol=1e-9) and np.isclose(ukf.loglik, kf.loglik, atol=1e-8)


def test_sigma_points_match_mean_and_covariance():
    m = np.array([1.0, -2.0, 0.5]); P = np.array([[2.0, 0.3, 0.1], [0.3, 1.0, 0.2], [0.1, 0.2, 0.5]])
    pts, Wm, Wc = sigma_points(m, P, alpha=0.5, beta=2.0, kappa=1.0)
    assert np.allclose(Wm @ pts, m)
    d = pts - m
    assert np.allclose(d[0], 0)                                   # the centre point carries no spread
    assert np.allclose((Wc[:, None] * d).T @ d, P)                # weighted outer products rebuild P exactly
    assert np.isclose(Wm.sum(), 1.0)


@pytest.mark.compare
def test_matches_statsmodels_kalman_filter(rng):
    sm_kf = pytest.importorskip("statsmodels.tsa.statespace.kalman_filter")
    m = LocalLevelModel(sigma_x=0.4, sigma_y=0.9, m0=0.3, s0=1.7)
    x, y = m.simulate(120, rng)
    y[[10, 40, 41]] = np.nan
    ours = kalman_filter(y, m.linear_gaussian())
    k = sm_kf.KalmanFilter(k_endog=1, k_states=1)
    k.bind(y.reshape(1, -1).copy())
    k["design"] = np.array([[1.0]]); k["transition"] = np.array([[1.0]]); k["selection"] = np.array([[1.0]])
    k["state_cov"] = np.array([[0.16]]); k["obs_cov"] = np.array([[0.81]])
    k.initialize_known(np.array([0.3]), np.array([[1.7 ** 2]]))
    r = k.filter()
    assert np.isclose(ours.loglik, float(np.sum(r.llf_obs)), atol=1e-8)
    assert np.allclose(ours.mean[:, 0], r.filtered_state[0], atol=1e-8)
    assert np.allclose(ours.cov[:, 0, 0], r.filtered_state_cov[0, 0], atol=1e-8)


@pytest.mark.compare
def test_matches_filterpy_kalman_and_ukf(rng):
    fp = pytest.importorskip("filterpy.kalman")
    m = LocalLevelModel(sigma_x=0.4, sigma_y=0.9, m0=0.3, s0=1.7)
    x, y = m.simulate(80, rng)
    ours = kalman_filter(y, m.linear_gaussian())
    f = fp.KalmanFilter(dim_x=1, dim_z=1)
    f.x = np.array([[0.3]]); f.P = np.array([[1.7 ** 2]]); f.F = np.eye(1); f.H = np.eye(1)
    f.Q = np.array([[0.16]]); f.R = np.array([[0.81]])
    ll = 0.0
    for t in range(80):
        if t > 0:
            f.predict()
        f.update(np.array([[y[t]]]))
        ll += f.log_likelihood
        assert np.isclose(f.x[0, 0], ours.mean[t, 0], atol=1e-10)
    assert np.isclose(ll, ours.loglik, atol=1e-8)
    # UKF on the UNGM: same sigma points (alpha=1, beta=2, kappa=0), start both from our t=0 posterior
    u = UNGM()
    xu, yu = u.simulate(40, rng)
    spec = u.nonlinear_gaussian()
    mine = unscented_kalman_filter(yu, spec)
    clock = {"t": 0}
    pts = fp.MerweScaledSigmaPoints(n=1, alpha=1.0, beta=2.0, kappa=0.0)
    uk = fp.UnscentedKalmanFilter(dim_x=1, dim_z=1, dt=1.0, points=pts,
                                  fx=lambda xx, dt: spec.f(clock["t"], xx), hx=lambda xx: spec.h(0, xx))
    uk.x = mine.mean[0].copy(); uk.P = mine.cov[0].copy(); uk.Q = spec.Q.copy(); uk.R = spec.R.copy()
    for t in range(1, 40):
        clock["t"] = t
        uk.predict()
        uk.update(np.array([yu[t]]))
        assert np.isclose(uk.x[0], mine.mean[t, 0], atol=1e-8)
