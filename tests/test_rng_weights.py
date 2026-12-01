"""Counter-based RNG (Philox4x32-10 known answers, stream layout) and importance-weight utilities."""
import math

import numpy as np
import pytest

from marketpf.core.weights import (DegenerateWeightsError, ess, ess_from_log, log_normalize, logsumexp,
                                   weight_diagnostics)
from marketpf.rng import CounterRNG, make_rng, philox4x32

KAT = [((0, 0, 0, 0), (0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
       ((0xFFFFFFFF,) * 4, (0xFFFFFFFF, 0xFFFFFFFF), (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD)),
       ((0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344), (0xA4093822, 0x299F31D0),
        (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1))]


@pytest.mark.parametrize("ctr,key,expected", KAT)
def test_philox_known_answers(ctr, key, expected):
    out = philox4x32(np.array([ctr], dtype=np.uint64), key)[0]
    assert tuple(int(v) for v in out) == expected


def test_counter_rng_stream_layout_and_moments():
    r = CounterRNG(7)
    u = r.random(5)                 # 3 blocks (odd count wastes the last double)
    assert r.counter == 3
    z = r.standard_normal(4)        # one block per normal
    assert r.counter == 7 and z.shape == (4,)
    big = CounterRNG(1).random(200_000)
    assert 0 <= big.min() and big.max() < 1
    assert abs(big.mean() - 0.5) < 0.003 and abs(big.var() - 1 / 12) < 0.002
    zz = CounterRNG(2).standard_normal(200_000)
    assert abs(zz.mean()) < 0.01 and abs(zz.var() - 1) < 0.01 and abs((zz ** 4).mean() - 3) < 0.06
    # determinism and stream separation
    assert np.array_equal(CounterRNG(5, 0).random(10), CounterRNG(5, 0).random(10))
    assert not np.array_equal(CounterRNG(5, 0).random(10), CounterRNG(5, 1).random(10))
    assert CounterRNG(3).standard_normal((4, 2)).shape == (4, 2)


def test_make_rng_kinds():
    assert isinstance(make_rng(1, "counter"), CounterRNG)
    assert isinstance(make_rng(1, "numpy"), np.random.Generator)
    with pytest.raises(ValueError):
        make_rng(1, "other")


def test_log_normalize_survives_underflow():
    lw = np.array([-10000.0, -10001.0, -10005.0])
    W, lm = log_normalize(lw)
    assert np.isclose(W.sum(), 1.0) and np.argmax(W) == 0
    expected = np.exp(lw + 10000) / np.exp(lw + 10000).sum()
    assert np.allclose(W, expected)
    assert np.isclose(lm, logsumexp(lw) - math.log(3))
    with pytest.raises(DegenerateWeightsError):
        log_normalize(np.array([-np.inf, -np.inf]))


def test_ess_bounds_and_log_form(rng):
    N = 1000
    assert np.isclose(ess(np.full(N, 1 / N)), N)
    one = np.zeros(N); one[3] = 1.0
    assert np.isclose(ess(one), 1.0)
    lw = rng.normal(0, 2, N)
    W, _ = log_normalize(lw)
    assert np.isclose(ess(W), ess_from_log(lw))
    d = weight_diagnostics(W)
    assert np.isclose(d["cv2"], N / d["ess"] - 1) and 0 < d["perplexity_frac"] <= 1


def test_importance_sampling_known_answer(rng):
    """Target N(1, 0.5^2), proposal N(0,1): self-normalized IS mean -> 1 and ESS -> N / E_q[w^2]."""
    N = 400_000
    x = rng.standard_normal(N)
    lw = -0.5 * ((x - 1) / 0.5) ** 2 - math.log(0.5) + 0.5 * x ** 2
    W, _ = log_normalize(lw)
    assert abs(W @ x - 1.0) < 0.01
    # E_q[w^2] = int pi^2 / q = sqrt(2 pi)/(2 pi s^2) * sqrt(pi/a) * exp(b^2/(4a) + c) with
    # a = 1/s^2 - 1/2, b = 2 mu / s^2, c = -mu^2 / s^2  (completing the square); here E_q[w^2] = 2.677
    mu, s2 = 1.0, 0.25
    a, b, c = 1 / s2 - 0.5, 2 * mu / s2, -mu * mu / s2
    eq_w2 = math.sqrt(2 * math.pi) / (2 * math.pi * s2) * math.sqrt(math.pi / a) * math.exp(b * b / (4 * a) + c)
    assert abs(eq_w2 - 2.677) < 0.01
    assert abs(ess(W) / N - 1 / eq_w2) < 0.02
