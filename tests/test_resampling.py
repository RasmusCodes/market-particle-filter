"""Resampling: unbiasedness, the variance properties derived in docs/math/03 and agreement with `particles`."""
import numpy as np
import pytest

from marketpf.core.resampling import (RESAMPLERS, inverse_cdf, inverse_cdf_loop, offspring_counts, resample,
                                      uniform_spacings)
from marketpf.rng import CounterRNG


@pytest.fixture
def weights(rng):
    W = rng.random(40) ** 3
    return W / W.sum()


def test_inverse_cdf_vectorized_equals_merge_pass(rng, weights):
    su = np.sort(rng.random(500))
    assert np.array_equal(inverse_cdf(su, weights), inverse_cdf_loop(su, weights))


@pytest.mark.parametrize("scheme", sorted(RESAMPLERS))
def test_unbiased_offspring_counts(scheme, weights, rng):
    N = len(weights)
    reps = 6000
    counts = np.zeros(N)
    for _ in range(reps):
        A = RESAMPLERS[scheme](weights, rng)
        assert A.shape == (N,) and A.min() >= 0 and A.max() < N
        counts += offspring_counts(A, N)
    mean = counts / reps
    # binomial standard error of a mean count is at most sqrt(N W (1-W) / reps)
    se = np.sqrt(N * weights * (1 - weights) / reps) + 1e-3
    assert np.all(np.abs(mean - N * weights) < 5 * se)


def test_systematic_counts_are_floor_or_ceil(weights, rng):
    N = len(weights)
    for _ in range(300):
        c = offspring_counts(RESAMPLERS["systematic"](weights, rng), N)
        assert np.all((c == np.floor(N * weights)) | (c == np.ceil(N * weights)))


def test_residual_keeps_integer_parts(weights, rng):
    N = len(weights)
    c = offspring_counts(RESAMPLERS["residual"](weights, rng), N)
    assert np.all(c >= np.floor(N * weights))


def test_variance_ordering(weights, rng):
    """Multinomial has the largest offspring variance; systematic the smallest (docs/math/03)."""
    N = len(weights)
    var = {}
    for s in RESAMPLERS:
        cs = np.array([offspring_counts(RESAMPLERS[s](weights, rng), N) for _ in range(3000)])
        var[s] = cs.var(axis=0).sum()
    assert var["systematic"] <= var["stratified"] <= var["multinomial"]
    assert var["residual"] <= var["multinomial"]
    assert np.isclose(var["multinomial"], (N * weights * (1 - weights)).sum(), rtol=0.1)


def test_uniform_spacings_are_sorted_uniforms():
    u = uniform_spacings(100_000, np.random.default_rng(3))
    assert np.all(np.diff(u) >= 0) and 0 < u[0] and u[-1] < 1
    assert abs(u.mean() - 0.5) < 0.005


def test_uniform_weights_systematic_is_identity_permutation(rng):
    A = RESAMPLERS["systematic"](np.full(50, 1 / 50), rng)
    assert np.array_equal(A, np.arange(50))


def test_counter_rng_and_unknown_scheme(weights):
    a = resample(weights, CounterRNG(4), "stratified")
    b = resample(weights, CounterRNG(4), "stratified")
    assert np.array_equal(a, b)
    with pytest.raises(ValueError):
        resample(weights, CounterRNG(4), "bogus")


@pytest.mark.compare
def test_index_for_index_agreement_with_particles_library(weights):
    rs = pytest.importorskip("particles.resampling")

    class Replay:       # replays NumPy's global stream the way `particles` consumes it
        def __init__(self, flip):
            self.flip = flip

        def random(self, n):
            u = np.random.rand(n)
            return 1.0 - u if self.flip else u   # -log1p(-(1-u)) == -log(u): particles' spacings

    for scheme, flip in [("systematic", False), ("stratified", False), ("multinomial", True)]:
        for seed in range(5):
            np.random.seed(seed)
            theirs = rs.rs_funcs[scheme](weights)
            np.random.seed(seed)
            ours = RESAMPLERS[scheme](weights, Replay(flip))
            assert np.array_equal(np.sort(theirs), np.sort(ours)), scheme
    np.random.seed(9)
    theirs = np.sort(rs.rs_funcs["residual"](weights))
    np.random.seed(9)
    ours = RESAMPLERS["residual"](weights, Replay(True))
    assert np.array_equal(theirs, ours)
