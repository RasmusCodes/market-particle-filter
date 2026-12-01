"""Write web/data/parity.json: reference values the JavaScript engine must reproduce (web/tests.html checks them).

    python scripts/make_parity.py

Every particle-filter case uses marketpf.rng.CounterRNG, the counter-based generator the browser shares, so the
JavaScript run draws exactly the same random numbers and must match to rounding error.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy import special

from marketpf.core.bootstrap import BootstrapFilter, weighted_quantiles
from marketpf.core.kalman import kalman_filter
from marketpf.core.resampling import RESAMPLERS
from marketpf.models import densities
from marketpf.models.heavy_tailed import HeavyTailedLevel
from marketpf.models.jump_diffusion import JumpDiffusionLevel
from marketpf.models.linear_gaussian import LocalLevelModel
from marketpf.models.multichannel import Channel, Column, LatentProcess, MultiChannelModel
from marketpf.models.nonlinear import UNGM
from marketpf.models.stochastic_vol import StochasticVolatility
from marketpf.rng import CounterRNG, philox4x32

OUT = Path(__file__).resolve().parents[1] / "web" / "data" / "parity.json"


def arr(a, nd=17):
    return [None if not np.isfinite(v) else float(v) for v in np.asarray(a, dtype=float).ravel()]


def pf_case(name, model, js_model, js_args, y, N, scheme, tau, seed):
    res = BootstrapFilter(model, N, resampling=scheme, ess_threshold=tau, rng=CounterRNG(seed),
                          quantiles=(0.05, 0.5, 0.95)).run(y)
    yy = y.tolist() if np.ndim(y) == 1 else [list(map(float, r)) for r in y]
    return {"name": name, "js_model": js_model, "js_args": js_args, "N": N, "scheme": scheme, "tau": tau, "seed": seed,
            "y": [None if (isinstance(v, float) and not math.isfinite(v)) else v for v in yy] if np.ndim(y) == 1 else
            [[None if not math.isfinite(v) else v for v in r] for r in yy],
            "loglik": res.loglik, "loglik_inc": arr(res.loglik_inc), "ess": arr(res.ess),
            "resampled": res.resampled.astype(int).tolist(), "mean": arr(res.mean), "sd": arr(res.sd),
            "q50": arr(res.quantiles[0.5])}


def main():
    out = {"schema": "marketpf.parity/1"}
    # Philox known-answer tests (Random123) and generator streams
    kat = [((0, 0, 0, 0), (0, 0)), ((0xFFFFFFFF,) * 4, (0xFFFFFFFF, 0xFFFFFFFF)),
           ((0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344), (0xA4093822, 0x299F31D0))]
    out["philox"] = [{"ctr": list(c), "key": list(k), "out": [int(v) for v in philox4x32(np.array([c], dtype=np.uint64), k)[0]]}
                     for c, k in kat]
    r = CounterRNG(42, 3)
    out["rng"] = {"seed": 42, "stream": 3, "random7": arr(r.random(7)), "normal5": arr(r.standard_normal(5)),
                  "random1": arr(r.random(1)), "counter_after": r.counter}
    # resampling with a fixed weight vector
    rr = np.random.default_rng(1)
    W = rr.random(37) ** 3
    W /= W.sum()
    res = {}
    for sch in ("multinomial", "stratified", "systematic", "residual"):
        res[sch] = RESAMPLERS[sch](W, CounterRNG(9, 1)).tolist()
    out["resampling"] = {"W": arr(W), "seed": 9, "stream": 1, "indices": res}
    x = rr.standard_normal(25)
    out["quantiles"] = {"x": arr(x), "W": arr(W[:25] / W[:25].sum()), "qs": [0.05, 0.25, 0.5, 0.9],
                        "values": arr(weighted_quantiles(x, W[:25] / W[:25].sum(), [0.05, 0.25, 0.5, 0.9]))}
    # densities and special functions
    out["logpdf"] = [{"family": f, "resid": rv, "scale": 0.7, "nu": 3.5, "value": float(densities.logpdf(f, rv, 0.7, 3.5))}
                     for f in ("gaussian", "student_t", "laplace", "mixture") for rv in (-2.3, 0.0, 0.4, 5.0)]
    out["lgamma"] = [{"x": v, "value": float(special.gammaln(v))} for v in (0.3, 1.0, 2.5, 7.25, 31.0)]
    out["erfc"] = [{"x": v, "value": float(special.erfc(v))} for v in (-3.0, -0.4, 0.0, 0.2, 0.47, 1.3, 3.9, 5.5)]
    # Kalman filter, local level with missing values
    m = LocalLevelModel(sigma_x=0.5, sigma_y=1.0, m0=0.0, s0=2.0)
    xs, ys = m.simulate(60, np.random.default_rng(2))
    ys[[7, 8, 30]] = np.nan
    kf = kalman_filter(ys, m.linear_gaussian())
    out["kalman"] = {"y": arr(ys), "args": {"F": 1, "Q": 0.25, "H": 1, "R": 1.0, "d": 0, "c": 0, "m0": 0.0, "P0": 4.0},
                     "loglik": kf.loglik, "mean": arr(kf.mean[:, 0]), "sd": arr(kf.sd[:, 0])}
    # particle filters on six models with the shared counter RNG
    cases = []
    cases.append(pf_case("local level, systematic, tau 0.5", m, "LocalLevel",
                         {"sx": 0.5, "sy": 1.0, "m0": 0.0, "s0": 2.0}, ys, 500, "systematic", 0.5, 11))
    ht = HeavyTailedLevel(sigma_x=0.1, scale_y=0.2, family="student_t", nu=4.0, m0=0.0, s0=1.0)
    _, yh = ht.simulate(60, np.random.default_rng(3))
    cases.append(pf_case("Student-t level, stratified, tau 0.7", ht, "LocalLevel",
                         {"sx": 0.1, "sy": 0.2, "m0": 0.0, "s0": 1.0, "family": "student_t", "nu": 4.0}, yh, 300,
                         "stratified", 0.7, 12))
    sv = StochasticVolatility(mu=-9.0, phi=0.95, sigma=0.25)
    _, ysv = sv.simulate(80, np.random.default_rng(4))
    cases.append(pf_case("stochastic volatility, multinomial, tau 0.5", sv, "StochasticVolatility",
                         {"mu": -9.0, "phi": 0.95, "sigma": 0.25}, ysv, 300, "multinomial", 0.5, 13))
    ug = UNGM()
    _, yu = ug.simulate(40, np.random.default_rng(5))
    cases.append(pf_case("UNGM, residual, always resample", ug, "UNGM", {}, yu, 400, "residual", 1.0, 14))
    jd = JumpDiffusionLevel(sigma=0.01, jump_prob=0.05, jump_sd=0.1, obs_scale=0.02, s0=0.05)
    _, yj = jd.simulate(60, np.random.default_rng(6))
    cases.append(pf_case("jump diffusion, systematic, tau 0.5", jd, "JumpDiffusion",
                         {"sigma": 0.01, "p": 0.05, "sJ": 0.1, "obsScale": 0.02, "s0": 0.05}, yj, 300, "systematic", 0.5, 15))
    proc = LatentProcess(F=[[1.0]], d=[0.0], Q=[[0.05 ** 2]], m0=[0.0], P0=[[0.2 ** 2]])
    tc = MultiChannelModel(proc, [Channel("A", [1.0], 0.0, "student_t", 0.05, 4.0), Channel("B", [1.0], 0.0, "student_t", 0.08, 4.0)],
                           [Column(0, 0), Column(1, 0)])
    _, y2 = tc.simulate(50, np.random.default_rng(7))
    y2 = np.atleast_2d(y2)
    y2[20:30, 1] += 0.4                       # channel B contradicts channel A for ten steps
    y2[5, 0] = np.nan
    cases.append(pf_case("two contradictory channels, systematic", tc, "TwoChannel",
                         {"sx": 0.05, "m0": 0.0, "s0": 0.2, "scaleA": 0.05, "scaleB": 0.08, "family": "student_t", "nu": 4.0},
                         y2, 300, "systematic", 0.5, 16))
    out["pf"] = cases
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} kB, {len(cases)} particle-filter cases)")


if __name__ == "__main__":
    main()
