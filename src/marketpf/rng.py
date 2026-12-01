"""Counter-based random numbers that the Python engine and the JavaScript terminal share bit for bit.

Why a custom generator?  NumPy's default generator (PCG64) is excellent, and every research experiment may use
it.  But the browser terminal runs its own particle filter, and the claim "the browser reproduces the Python
engine" can only be checked exactly if both draw the *same* random numbers.  A counter-based generator makes that
easy: the i-th random block is a pure function ``block = Philox(counter=i, key=seed)``, so there is no hidden state
to keep in sync, only a counter.

Philox4x32-10 (Salmon, Moraes, Dror & Shaw, 2011, "Parallel random numbers: as easy as 1, 2, 3") maps a 128-bit
counter and a 64-bit key to 128 random bits with ten rounds of

    (c0, c1, c2, c3) -> (hi(M1*c2) ^ c1 ^ k0,  lo(M1*c2),  hi(M0*c0) ^ c3 ^ k1,  lo(M0*c0))
    (k0, k1)         -> (k0 + W0, k1 + W1)  mod 2^32

with M0 = 0xD2511F53, M1 = 0xCD9E8D57, W0 = 0x9E3779B9 (golden ratio) and W1 = 0xBB67AE85 (sqrt 3 - 1).
It passes BigCrush and is the generator behind cuRAND's and NumPy's Philox families.

Conventions shared with ``web/js/rng.js`` (any change here must be made there too):

* counter of block i = (i mod 2^32, i div 2^32, stream, 0); key = (seed mod 2^32, seed div 2^32).
* one double from two 32-bit words a, b:  ((a >> 5) * 2^26 + (b >> 6)) / 2^53, i.e. 53 random bits in [0, 1).
* ``random(n)`` consumes ceil(n / 2) blocks (two doubles per block, a leftover double is discarded).
* ``standard_normal(n)``: Box-Muller cosine branch, z = sqrt(-2 log(1 - u1)) * cos(2 pi u2), with (u1, u2) the two
  doubles of one block, so n normals consume n blocks.
* multi-dimensional shapes are filled in C (row-major) order.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

M0 = np.uint64(0xD2511F53)
M1 = np.uint64(0xCD9E8D57)
W0 = 0x9E3779B9
W1 = 0xBB67AE85
MASK32 = np.uint64(0xFFFFFFFF)
TWO_POW_M53 = 1.0 / 9007199254740992.0  # 2^-53


def philox4x32(counters: np.ndarray, key: Sequence[int], rounds: int = 10) -> np.ndarray:
    """Philox4x32 applied to an (n, 4) array of uint32 counters; returns (n, 4) uint32 random words."""
    ctr = np.asarray(counters, dtype=np.uint64)
    if ctr.ndim != 2 or ctr.shape[1] != 4:
        raise ValueError("counters must have shape (n, 4)")
    c0, c1, c2, c3 = ctr[:, 0], ctr[:, 1], ctr[:, 2], ctr[:, 3]
    k0, k1 = int(key[0]) & 0xFFFFFFFF, int(key[1]) & 0xFFFFFFFF
    for _ in range(rounds):
        p0 = M0 * c0                      # < 2^64: exact in uint64
        p1 = M1 * c2
        hi0, lo0 = p0 >> np.uint64(32), p0 & MASK32
        hi1, lo1 = p1 >> np.uint64(32), p1 & MASK32
        c0, c1, c2, c3 = hi1 ^ c1 ^ np.uint64(k0), lo1, hi0 ^ c3 ^ np.uint64(k1), lo0
        k0 = (k0 + W0) & 0xFFFFFFFF
        k1 = (k1 + W1) & 0xFFFFFFFF
    return np.stack([c0, c1, c2, c3], axis=1).astype(np.uint32)


class CounterRNG:
    """A tiny generator with the subset of ``numpy.random.Generator``'s interface the filters use.

    ``random``, ``standard_normal``, ``normal`` and ``integers``-free code paths only, so that a particle filter
    can run with either this class (exact browser parity) or a NumPy Generator (speed, quality, research runs).
    """

    def __init__(self, seed: int = 0, stream: int = 0):
        if seed < 0 or seed >= 2 ** 64:
            raise ValueError("seed must be in [0, 2^64)")
        self.seed = int(seed)
        self.stream = int(stream) & 0xFFFFFFFF
        self.key = (self.seed & 0xFFFFFFFF, (self.seed >> 32) & 0xFFFFFFFF)
        self.counter = 0  # index of the next unused 128-bit block

    # -- raw blocks ---------------------------------------------------------------------------------------------
    def _blocks(self, n_blocks: int) -> np.ndarray:
        idx = np.arange(self.counter, self.counter + n_blocks, dtype=np.uint64)
        ctr = np.empty((n_blocks, 4), dtype=np.uint64)
        ctr[:, 0] = idx & MASK32
        ctr[:, 1] = idx >> np.uint64(32)
        ctr[:, 2] = self.stream
        ctr[:, 3] = 0
        self.counter += n_blocks
        return philox4x32(ctr, self.key)

    @staticmethod
    def _doubles(words: np.ndarray) -> np.ndarray:
        """(n, 4) uint32 words -> (n, 2) doubles in [0, 1) with 53 random bits each."""
        w = words.astype(np.uint64)
        d0 = ((w[:, 0] >> np.uint64(5)).astype(np.float64) * 67108864.0 + (w[:, 1] >> np.uint64(6)).astype(np.float64))
        d1 = ((w[:, 2] >> np.uint64(5)).astype(np.float64) * 67108864.0 + (w[:, 3] >> np.uint64(6)).astype(np.float64))
        return np.stack([d0, d1], axis=1) * TWO_POW_M53

    # -- public interface ---------------------------------------------------------------------------------------
    def random(self, size=None):
        """Uniform doubles in [0, 1)."""
        shape, n = _shape(size)
        if n == 0:
            return np.empty(shape)
        u = self._doubles(self._blocks((n + 1) // 2)).reshape(-1)[:n]
        return u.reshape(shape) if shape else float(u[0])

    def standard_normal(self, size=None):
        """Standard normal variates by the Box-Muller cosine branch (one block per variate)."""
        shape, n = _shape(size)
        if n == 0:
            return np.empty(shape)
        uv = self._doubles(self._blocks(n))
        z = np.sqrt(-2.0 * np.log1p(-uv[:, 0])) * np.cos(2.0 * math.pi * uv[:, 1])
        return z.reshape(shape) if shape else float(z[0])

    def normal(self, loc=0.0, scale=1.0, size=None):
        return loc + scale * self.standard_normal(size)

    def exponential(self, size=None):
        """Exp(1) variates -log(1 - u)."""
        u = self.random(size)
        return -np.log1p(-np.asarray(u)) if np.ndim(u) else -math.log1p(-u)

    def spawn_state(self) -> dict:
        return {"seed": self.seed, "stream": self.stream, "counter": self.counter}


def _shape(size) -> tuple[tuple[int, ...], int]:
    if size is None:
        return (), 1
    if isinstance(size, (int, np.integer)):
        return (int(size),), int(size)
    shape = tuple(int(s) for s in size)
    n = 1
    for s in shape:
        n *= s
    return shape, n


def make_rng(seed: int | None = None, kind: str = "numpy", stream: int = 0):
    """Factory used by experiments: ``kind='numpy'`` -> PCG64 Generator, ``kind='counter'`` -> CounterRNG."""
    if kind == "counter":
        return CounterRNG(0 if seed is None else seed, stream)
    if kind == "numpy":
        return np.random.default_rng(seed)
    raise ValueError(f"unknown rng kind {kind!r}")
