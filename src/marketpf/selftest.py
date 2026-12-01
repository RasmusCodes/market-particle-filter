"""``python -m marketpf selftest``: a 10-second check of the engine against answers known exactly."""
from __future__ import annotations

import numpy as np

from marketpf.core.bootstrap import BootstrapFilter
from marketpf.core.kalman import kalman_filter
from marketpf.core.resampling import RESAMPLERS, offspring_counts
from marketpf.models.linear_gaussian import LocalLevelModel
from marketpf.rng import philox4x32


def run() -> int:
    checks = []
    out = philox4x32(np.array([[0, 0, 0, 0]], dtype=np.uint64), (0, 0))[0]
    checks.append(("Philox4x32-10 known-answer vector", tuple(int(v) for v in out) == (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)))
    rng = np.random.default_rng(0)
    W = rng.random(50) ** 2
    W /= W.sum()
    for name, fn in RESAMPLERS.items():
        counts = np.mean([offspring_counts(fn(W, rng), 50) for _ in range(4000)], axis=0)
        checks.append((f"{name} resampling is unbiased (max |E N_i - N W_i| < 0.08)", float(np.max(np.abs(counts - 50 * W))) < 0.08))
    m = LocalLevelModel(0.5, 1.0, 0.0, 2.0)
    x, y = m.simulate(150, np.random.default_rng(1))
    kf = kalman_filter(y, m.linear_gaussian())
    pf = BootstrapFilter(m, 20000, seed=2, quantiles=None).run(y)
    err = float(np.sqrt(np.mean(((pf.mean[:, 0] - kf.mean[:, 0]) / kf.sd[:, 0]) ** 2)))
    checks.append((f"particle filter mean within 2% of the exact Kalman posterior sd (got {err:.2%})", err < 0.02))
    checks.append((f"log-likelihood within 0.3 of the exact value (diff {pf.loglik - kf.loglik:+.3f})", abs(pf.loglik - kf.loglik) < 0.3))
    for name, ok in checks:
        print(("PASS " if ok else "FAIL ") + name)
    return 0 if all(ok for _, ok in checks) else 1
