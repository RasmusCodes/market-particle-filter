"""Model library: densities, simulation shapes, moment formulas, Kalman representations, credit pricing."""
import math

import numpy as np
import pytest
from scipy import integrate, special, stats

from marketpf.core.bootstrap import BootstrapFilter
from marketpf.core.kalman import kalman_filter
from marketpf.models import densities
from marketpf.models.credit import MertonCreditModel, merton_log_call
from marketpf.models.garch import ewma_variance, fit_garch, garch_filter
from marketpf.models.heavy_tailed import HeavyTailedLevel, contaminate
from marketpf.models.jump_diffusion import JumpDiffusionLevel
from marketpf.models.linear_gaussian import AR1PlusNoise, LocalLevelModel
from marketpf.models.multichannel import Channel, Column, LatentProcess, MultiChannelModel, column_table
from marketpf.models.nonlinear import UNGM, NonlinearityFamily
from marketpf.models.stochastic_vol import LOG_EPS2_MEAN, LOG_EPS2_VAR, StochasticVolatility
from marketpf.rng import CounterRNG


@pytest.mark.parametrize("family", ["gaussian", "student_t", "laplace", "mixture"])
def test_densities_integrate_to_one_and_match_cdf(family):
    f = lambda r: math.exp(float(densities.logpdf(family, r, 0.7, 3.5)))
    tot, _ = integrate.quad(f, -np.inf, np.inf, limit=200)
    assert abs(tot - 1) < 1e-6
    part, _ = integrate.quad(f, -np.inf, 0.4, limit=200)
    assert abs(part - float(densities.cdf(family, 0.4, 0.7, 3.5))) < 1e-6
    if family == "student_t":
        assert np.isclose(densities.logpdf(family, 0.4, 0.7, 3.5), stats.t.logpdf(0.4 / 0.7, 3.5) - math.log(0.7))


def test_samplers_have_the_right_variance():
    rng = np.random.default_rng(0)
    for fam in ["gaussian", "student_t", "laplace", "mixture"]:
        s = densities.sample(fam, rng, 200_000, 0.5, nu=6.0)
        assert abs(s.var() / densities.variance(fam, 0.5, nu=6.0) - 1) < 0.08
    g = densities.standard_gamma(CounterRNG(1), 2.5, 100_000)          # Marsaglia-Tsang path
    assert abs(g.mean() - 2.5) < 0.03 and abs(g.var() - 2.5) < 0.08


def test_log_chi_square_constants():
    assert np.isclose(LOG_EPS2_MEAN, special.digamma(0.5) + math.log(2)) and np.isclose(LOG_EPS2_MEAN, -1.2704, atol=1e-4)
    z = np.random.default_rng(1).standard_normal(1_000_000)
    v = np.log(z ** 2)
    assert abs(v.mean() - LOG_EPS2_MEAN) < 0.01 and abs(v.var() - LOG_EPS2_VAR) < 0.03


@pytest.mark.parametrize("model", [LocalLevelModel(), AR1PlusNoise(), UNGM(), NonlinearityFamily(kappa=0.5),
                                   HeavyTailedLevel(), StochasticVolatility(), JumpDiffusionLevel()])
def test_simulate_and_filter_every_model(model):
    x, y = model.simulate(40, np.random.default_rng(2))
    assert x.shape == (40, model.dim) and np.asarray(y).shape[0] == 40
    res = BootstrapFilter(model, 300, seed=1, quantiles=(0.5,), compute_pit=True).run(y)
    assert np.isfinite(res.loglik) and res.mean.shape == (40, model.dim)
    assert np.nanmax(res.pit) <= 1 and np.nanmin(res.pit) >= 0


def test_jump_moments_and_moment_matched_kalman():
    m = JumpDiffusionLevel(mu=0.001, sigma=0.01, jump_prob=0.05, jump_mean=0.02, jump_sd=0.1)
    mean, var = m.step_moments()
    rng = np.random.default_rng(3)
    X = m.sample_transition(1, np.zeros((400_000, 2)), rng)
    assert abs(X[:, 0].mean() - mean) < 3e-4 and abs(X[:, 0].var() / var - 1) < 0.03
    assert abs(X[:, 1].mean() - 0.05) < 0.002
    spec = m.linear_gaussian()
    assert np.isclose(spec.Q[0, 0], var) and np.isclose(spec.d[0], mean)


def test_heavy_tailed_level_kalman_is_moment_matched():
    m = HeavyTailedLevel(0.1, 0.2, "student_t", nu=5.0)
    assert np.isclose(m.linear_gaussian().R[0, 0], 0.04 * 5 / 3)
    y = np.zeros(50)
    yc, mask = contaminate(y, np.random.default_rng(0), rate=0.1, size=8, scale=0.2)
    assert mask.sum() == 5 and np.allclose(np.abs(yc[mask]), 1.6)
    yb, mb = contaminate(y, np.random.default_rng(0), rate=0.1, size=8, scale=0.2, mode="burst")
    idx = np.flatnonzero(mb)
    assert np.all(np.diff(idx) == 1)


def test_merton_log_call_matches_black_scholes():
    V, D, r, tau, s = 140.0, 100.0, 0.04, 1.0, 0.3
    d1 = (math.log(V / D) + (r + s * s / 2) * tau) / (s * math.sqrt(tau)); d2 = d1 - s * math.sqrt(tau)
    C = V * stats.norm.cdf(d1) - D * math.exp(-r * tau) * stats.norm.cdf(d2)
    assert np.isclose(merton_log_call(np.array([math.log(V)]), math.log(D), r, tau, s)[0], math.log(C))
    deep = merton_log_call(np.array([math.log(40.0)]), math.log(100.0), r, tau, 0.2)[0]
    assert np.isfinite(deep) and deep < math.log(1e-3)          # stays finite deep out of the money
    m = MertonCreditModel(np.full(50, math.log(100.0)), np.full(50, 0.04), sigma_A=0.3, v0_mean=math.log(140), v0_sd=0.02)
    x, y = m.simulate(50, np.random.default_rng(4))
    res = BootstrapFilter(m, 1000, seed=2, functionals={"pd": lambda t, X, h: m.default_probability(t, X)}).run(y)
    pd = res.functionals["pd"]["mean"]
    assert np.all((pd >= 0) & (pd <= 1)) and abs(res.mean[-1, 0] - x[-1, 0]) < 0.05


def test_multichannel_kalman_equals_plain_local_level():
    """One channel, no delay: the augmented representation must reproduce the scalar Kalman filter exactly."""
    proc = LatentProcess(F=[[1.0]], d=[0.0], Q=[[0.25]], m0=[0.0], P0=[[4.0]])
    mc = MultiChannelModel(proc, [Channel("y", [1.0], scale=1.0)], [Column(0, 0)])
    ll = LocalLevelModel(0.5, 1.0, 0.0, 2.0)
    x, y = ll.simulate(60, np.random.default_rng(5))
    a = kalman_filter(y[:, None], mc.linear_gaussian())
    b = kalman_filter(y, ll.linear_gaussian())
    assert np.isclose(a.loglik, b.loglik) and np.allclose(a.mean[:, 0], b.mean[:, 0])
    rows = column_table(mc)
    assert rows[0]["channel"] == "y" and rows[0]["delay"] == 0


def test_liquidity_model_recovers_a_simulated_path():
    from marketpf.models.liquidity import liquidity_model
    m = liquidity_model()
    x, y = m.simulate(250, np.random.default_rng(11))
    y = np.atleast_2d(y)
    y[np.random.default_rng(12).random(y.shape) < 0.15] = np.nan        # missing measures on some days
    res = BootstrapFilter(m, 2000, seed=3, quantiles=(0.05, 0.95)).run(y)
    assert np.corrcoef(res.mean[:, 0], x[:, 0])[0, 1] > 0.85
    kf = kalman_filter(y, m.linear_gaussian())                        # moment-matched Gaussian version
    assert np.isfinite(kf.loglik)
    cover = np.mean((x[:, 0] >= res.quantiles[0.05][:, 0]) & (x[:, 0] <= res.quantiles[0.95][:, 0]))
    assert cover > 0.8


def test_latent_process_student_t_and_jumps_keep_covariance():
    proc = LatentProcess(F=[[0.0]], d=[0.0], Q=[[1.0]], m0=[0.0], P0=[[1.0]], innovations="student_t", nu=5.0)
    X = proc.sample_transition(1, np.zeros((300_000, 1)), np.random.default_rng(6))
    assert abs(X.var() - 1.0) < 0.03 and stats.kurtosis(X[:, 0]) > 2.0
    pj = LatentProcess(F=[[1.0]], d=[0.0], Q=[[0.01]], m0=[0.0], P0=[[1.0]], jump_prob=[0.1], jump_sd=[1.0])
    d, Q = pj.moment_matched()
    assert np.isclose(Q[0, 0], 0.01 + 0.1)


def test_garch_and_ewma_recover_known_parameters():
    rng = np.random.default_rng(7)
    om, al, be = 1e-6, 0.08, 0.9
    T = 6000
    r = np.empty(T); s2 = om / (1 - al - be)
    for t in range(T):
        r[t] = math.sqrt(s2) * rng.standard_normal()
        s2 = om + al * r[t] ** 2 + be * s2
    fit = fit_garch(r)
    assert abs(fit["alpha"] - al) < 0.03 and abs(fit["beta"] - be) < 0.04
    e = ewma_variance(r)
    assert e.shape == r.shape and np.all(e > 0)
    assert np.allclose(garch_filter(r, om, al, be)[1], om + al * r[0] ** 2 + be * om / (1 - al - be))
