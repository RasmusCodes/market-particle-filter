"""Bootstrap particle filter: convergence to the exact Kalman answer, likelihood unbiasedness, diagnostics,
missing and delayed observations, functionals, and comparison with the `particles` library."""
import math

import numpy as np
import pytest

from marketpf.core.bootstrap import BootstrapFilter, weighted_quantiles
from marketpf.core.diagnostics import (ancestry, coalescence_lag, crps_gaussian, crps_weighted, diebold_mariano,
                                       genealogy_smoother, holm_adjust, loglik_summary, pit_test, unique_ancestors)
from marketpf.core.kalman import kalman_filter
from marketpf.core.weights import DegenerateWeightsError
from marketpf.models.linear_gaussian import LocalLevelModel
from marketpf.models.multichannel import Channel, Column, LatentProcess, MultiChannelModel
from marketpf.rng import CounterRNG


@pytest.fixture
def ll_data():
    m = LocalLevelModel(sigma_x=0.5, sigma_y=1.0, m0=0.0, s0=2.0)
    x, y = m.simulate(100, np.random.default_rng(1))
    return m, x, y, kalman_filter(y, m.linear_gaussian())


def test_converges_to_kalman(ll_data):
    m, x, y, kf = ll_data
    errs = []
    for N in (200, 3200):
        res = BootstrapFilter(m, N, seed=5, quantiles=None).run(y)
        errs.append(np.sqrt(np.mean(((res.mean[:, 0] - kf.mean[:, 0]) / kf.sd[:, 0]) ** 2)))
    assert errs[1] < errs[0] / 2.5          # 16x particles -> ~4x smaller error (N^-1/2)
    assert errs[1] < 0.05
    big = BootstrapFilter(m, 20000, seed=6, quantiles=(0.05, 0.5, 0.95)).run(y)
    assert np.allclose(big.sd[:, 0], kf.sd[:, 0], rtol=0.05)
    assert abs(big.loglik - kf.loglik) < 0.3
    # quantiles of a Gaussian posterior: median ~ mean
    assert np.allclose(big.quantiles[0.5][:, 0], kf.mean[:, 0], atol=0.05)


def test_likelihood_estimator_is_unbiased_not_log(ll_data):
    m, x, y, kf = ll_data
    y = y[:30]
    exact = kalman_filter(y, m.linear_gaussian()).loglik
    ll = np.array([BootstrapFilter(m, 50, seed=s, quantiles=None).run(y).loglik for s in range(400)])
    s = loglik_summary(ll, exact)
    assert abs(s["likelihood_ratio_mean"] - 1.0) < 0.1      # E[p^] = p
    assert s["bias_log"] < 0                                 # E[log p^] < log p (Jensen)
    assert abs(s["bias_log"] - s["predicted_bias_log"]) < 0.5 * s["sd"] ** 2 + 0.02


def test_resampling_schedule_and_flags(ll_data):
    m, x, y, kf = ll_data
    never = BootstrapFilter(m, 300, ess_threshold=0.0, seed=1, quantiles=None).run(y)
    always = BootstrapFilter(m, 300, ess_threshold=1.0, seed=1, quantiles=None).run(y)
    assert never.resampled.sum() == 0 and always.resampled[1:].all()
    assert never.ess[-1] < 5                                 # degenerates without resampling
    adaptive = BootstrapFilter(m, 300, ess_threshold=0.5, seed=1, quantiles=None).run(y)
    assert 0 < adaptive.resampled.sum() < len(y) - 1
    # whenever resampling happened, the previous step's ESS was below N/2
    prev = adaptive.ess[np.flatnonzero(adaptive.resampled) - 1]
    assert np.all(prev < 150)


def test_genealogy_coalesces(ll_data):
    m, x, y, kf = ll_data
    res = BootstrapFilter(m, 400, ess_threshold=1.0, seed=3, quantiles=None, track_genealogy=True,
                          snapshot_steps="all").run(y)
    u = unique_ancestors(res.genealogy)
    assert u[-1] == 400 and u[0] < 40 and np.all(np.diff(u) >= 0)
    assert coalescence_lag(res.genealogy) is None or coalescence_lag(res.genealogy) > 5
    anc = ancestry(res.genealogy)
    assert anc.shape == (len(y), 400)
    sm = genealogy_smoother(res.snapshots, res.genealogy, res.final_weights)
    assert sm.shape == (len(y), 1) and np.isclose(sm[-1, 0], res.mean[-1, 0])


def test_missing_observations_only_predict(ll_data):
    m, x, y, kf = ll_data
    y2 = y.copy(); y2[20:30] = np.nan
    res = BootstrapFilter(m, 2000, seed=4, quantiles=None).run(y2)
    assert np.all(res.loglik_inc[20:30] == 0) and not res.observed[25]
    kf2 = kalman_filter(y2, m.linear_gaussian())
    assert np.all(np.diff(kf2.sd[20:30, 0]) > 0)             # uncertainty grows while unobserved
    assert np.all(np.diff(res.sd[21:30, 0]) > -0.02)


def test_delayed_and_aggregated_channel_matches_augmented_kalman():
    proc = LatentProcess(F=[[0.9]], d=[0.0], Q=[[0.04]], m0=[0.0], P0=[[0.25]])
    chans = [Channel("now", [1.0], scale=0.5), Channel("quarterly", [1.0], scale=0.05, taps=((0, 1 / 3), (1, 1 / 3), (2, 1 / 3)))]
    model = MultiChannelModel(proc, chans, [Column(0, 0), Column(1, 2)])
    assert model.max_lag == 4
    x, y = model.simulate(90, np.random.default_rng(8))
    y = np.atleast_2d(y)
    y[np.arange(90) % 3 != 0, 1] = np.nan
    kf = kalman_filter(y, model.linear_gaussian())
    pf = BootstrapFilter(model, 30000, seed=9, quantiles=None).run(y)
    assert abs(pf.loglik - kf.loglik) < 0.5
    assert np.sqrt(np.mean((pf.mean[:, 0] - kf.mean[:, 0]) ** 2)) < 0.03


def test_functionals_and_counter_rng(ll_data):
    m, x, y, kf = ll_data
    f = {"p_positive": lambda t, X, h: (X[:, 0] > 0).astype(float), "only_last": lambda t, X, h: X[:, 0] if t == 99 else None}
    a = BootstrapFilter(m, 500, rng=CounterRNG(3), quantiles=None, functionals=f).run(y)
    b = BootstrapFilter(m, 500, rng=CounterRNG(3), quantiles=None, functionals=f).run(y)
    assert a.loglik == b.loglik                                        # bit-identical with the same counter seed
    p = a.functionals["p_positive"]["mean"]
    assert np.all((p >= 0) & (p <= 1))
    assert np.isnan(a.functionals["only_last"]["mean"][:-1]).all() and np.isfinite(a.functionals["only_last"]["mean"][-1])


def test_extreme_but_possible_observation_is_handled_in_log_space():
    """A 500,000-sd observation has log-likelihood ~ -1e11 for every particle: finite, so the log-sum-exp
    normalization must still produce valid weights (a naive exp() would give 0/0)."""
    m = LocalLevelModel(sigma_x=0.01, sigma_y=1e-4, m0=0.0, s0=0.01)
    res = BootstrapFilter(m, 50, seed=1).run(np.array([0.0, 50.0]))
    assert np.isfinite(res.mean).all() and np.isclose(res.final_weights.sum(), 1.0)


def test_impossible_observation_raises():
    class Impossible(LocalLevelModel):
        def log_likelihood(self, t, x, y_t, hist=None):
            return np.full(x.shape[0], -np.inf) if t == 1 else np.zeros(x.shape[0])
    with pytest.raises(DegenerateWeightsError):
        BootstrapFilter(Impossible(), 50, seed=1).run(np.array([0.0, 1.0]))


def test_weighted_quantiles_and_scores():
    x = np.array([1.0, 2.0, 3.0, 4.0]); w = np.full(4, 0.25)
    assert np.isclose(weighted_quantiles(x, w, [0.5])[0], 2.5)
    rng = np.random.default_rng(0)
    s = rng.normal(0.3, 1.2, 200_000)
    assert abs(crps_weighted(s, np.ones_like(s), 1.0) - float(crps_gaussian(0.3, 1.2, 1.0))) < 0.01
    u = rng.random(500)
    assert pit_test(u)["ks_p"] > 0.01
    dm = diebold_mariano(rng.normal(0.5, 1, 300), rng.normal(0, 1, 300))
    assert dm["dm_stat"] > 3


def test_holm_adjustment():
    p = np.array([0.01, 0.04, 0.03, np.nan, 0.5])
    adj = holm_adjust(p)
    assert np.allclose(adj[[0, 1, 2, 4]], [0.04, 0.09, 0.09, 0.5]) and np.isnan(adj[3])
    assert np.all(holm_adjust(np.full(3, 0.9)) == 1.0)                  # capped at 1
    sm = pytest.importorskip("statsmodels.stats.multitest")
    q = np.random.default_rng(3).random(12) ** 3
    assert np.allclose(holm_adjust(q), sm.multipletests(q, method="holm")[1])


@pytest.mark.compare
def test_same_likelihood_distribution_as_particles_library(ll_data):
    particles = pytest.importorskip("particles")
    from particles import state_space_models as ssm
    from particles import distributions as dists
    m, x, y, kf = ll_data

    class LL(ssm.StateSpaceModel):
        def PX0(self):
            return dists.Normal(loc=0.0, scale=2.0)

        def PX(self, t, xp):
            return dists.Normal(loc=xp, scale=0.5)

        def PY(self, t, xp, x):
            return dists.Normal(loc=x, scale=1.0)

    theirs, ours = [], []
    for s in range(60):
        np.random.seed(s)
        alg = particles.SMC(fk=ssm.Bootstrap(ssm=LL(), data=y), N=300, resampling="systematic", ESSrmin=0.5)
        alg.run()
        theirs.append(alg.logLt)
        ours.append(BootstrapFilter(m, 300, seed=1000 + s, quantiles=None).run(y).loglik)
    theirs, ours = np.array(theirs), np.array(ours)
    # same estimator: means agree within Monte Carlo error, spreads agree within 40%
    se = math.sqrt(theirs.var() / 60 + ours.var() / 60)
    assert abs(theirs.mean() - ours.mean()) < 4 * se
    assert 0.6 < ours.std() / theirs.std() < 1.6
    assert abs(ours.mean() - kf.loglik) < 1.0
