"""Probabilistic fair value: a posterior distribution for a latent value, not a price target.

What "fair value" means here (read this before reading any number the module produces).  The latent state v_t is
the log value that the model's measurement equations jointly point to.  It is identified only by assumptions:

  1. mispricing m_t = p_t - v_t is mean-reverting (AR(1), persistence phi < 1): prices do not drift away from v
     forever.  If phi = 1 price alone says nothing about v.
  2. analysts' consensus 12-month targets are v plus an optimism premium b_T plus an error u_t that is *persistent*
     (analysts herd and update slowly) plus noise.
  3. each fundamental anchor (sales or earnings per share times the company's own trailing median multiple) is v
     plus a bias plus heavy-tailed noise, observed only when new figures are reported.

Change the assumptions and v changes.  v is therefore a *model-implied consensus value*: a disciplined summary of
what price, analysts and fundamentals jointly say under stated assumptions.  It is not intrinsic value, and a gap
between p and v is not by itself a forecast of returns: whether such gaps predict anything is an empirical question
the research module tests out of sample (experiment E7).

State and measurement equations (weekly steps):

    v_t = v_{t-1} + g + sigma_v e_t  (+ jumps)           state 0: log fair value
    u_t = psi u_{t-1} + sigma_u w_t                       state 1: persistent analyst-target error
    p_0          = v_0 + m_0,      m_0 ~ N(0, sigma_m^2 / (1 - phi^2))                     column 'price_init'
    p_t - phi p_{t-1} = v_t - phi v_{t-1} + sigma_m eta_t                                  column 'price'
    log TP_t     = v_t + u_t + b_T + s_T eps_t                                             column 'target'
    log A_{k,t}  = v_t + b_k + s_k xi_t      (k = sales, earnings; only at report dates)   columns 'anchor:<k>'

The price equation is the AR(1) mispricing recursion written in observables: given p_{t-1} (data) it is linear in
(v_t, v_{t-1}), so it is a channel with taps (0, +1), (1, -phi) on v.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from typing import Optional, Sequence

import numpy as np
from scipy import optimize

from marketpf.core.bootstrap import BootstrapFilter, FilterResult
from marketpf.core.kalman import kalman_filter
from marketpf.models.multichannel import Channel, Column, LatentProcess, MultiChannelModel

ANCHORS = ("sales", "earnings")


@dataclass
class FairValueParams:
    g: float = 0.0012              # weekly drift of log fair value (~6% a year)
    sigma_v: float = 0.025         # weekly sd of fair-value innovations
    innovations: str = "gaussian"  # or 'student_t'
    nu_v: float = 5.0
    jump_prob: float = 0.0         # weekly probability of a fair-value jump (re-rating)
    jump_sd: float = 0.12
    phi: float = 0.95              # weekly persistence of mispricing (half-life log(0.5)/log(phi) weeks)
    sigma_m: float = 0.03          # weekly sd of mispricing innovations
    price_family: str = "gaussian"
    nu_m: float = 5.0
    target_bias: float = 0.10      # mean of log(target) - v
    psi: float = 0.97              # weekly persistence of the analyst error
    sigma_u: float = 0.012
    target_scale: float = 0.02
    target_family: str = "gaussian"
    anchor_bias: dict = field(default_factory=lambda: {"sales": 0.0, "earnings": 0.0})
    anchor_scale: dict = field(default_factory=lambda: {"sales": 0.20, "earnings": 0.25})
    anchor_family: str = "student_t"
    nu_anchor: float = 4.0
    psi_a: float = 0.99            # weekly persistence of the anchors' common error (a company's 'fair multiple'
    sigma_a: float = 0.02          # can drift for years); state 2
    v0_sd: float = 0.30

    def half_life_weeks(self) -> float:
        return math.log(0.5) / math.log(self.phi) if 0 < self.phi < 1 else math.inf

    def to_dict(self) -> dict:
        return asdict(self)


def build_model(p: FairValueParams, v0: float, channels: Sequence[str] = ("price", "target", "sales", "earnings"),
                persistent_target_error: bool = True, persistent_anchor_error: bool = True) -> MultiChannelModel:
    """Build the multi-channel model; ``channels`` selects which observation channels exist (columns keep a fixed
    order: price_init, price, target, anchor:sales, anchor:earnings - absent ones are simply never observed).

    State: (log fair value v, analyst-target error u, anchors' common error a).  Switching a persistence flag off
    turns that error into white noise (the misspecification studied in E5)."""
    def ar(psi, s, on):
        if not on:
            return 0.0, 1e-6, 1e-6
        return psi, s, s / math.sqrt(max(1e-12, 1 - psi ** 2))
    psi, su, u0 = ar(p.psi, p.sigma_u, persistent_target_error)
    psa, sa, a0 = ar(p.psi_a, p.sigma_a, persistent_anchor_error)
    proc = LatentProcess(F=np.diag([1.0, psi, psa]), d=[p.g, 0.0, 0.0], Q=np.diag([p.sigma_v ** 2, su ** 2, sa ** 2]),
                         m0=[v0, 0.0, 0.0], P0=np.diag([p.v0_sd ** 2, u0 ** 2, a0 ** 2]), innovations=p.innovations,
                         nu=p.nu_v, jump_prob=[p.jump_prob, 0.0, 0.0], jump_mean=[0.0, 0.0, 0.0],
                         jump_sd=[p.jump_sd, 0.0, 0.0], state_names=("log_fair_value", "target_error", "anchor_error"))
    m_stat = p.sigma_m / math.sqrt(max(1e-12, 1 - p.phi ** 2))
    chans = [
        Channel("price_init", [1.0, 0.0, 0.0], 0.0, p.price_family, m_stat, p.nu_m, kind="market",
                description="first log price = v_0 + stationary mispricing"),
        Channel("price", [1.0, 0.0, 0.0], 0.0, p.price_family, p.sigma_m, p.nu_m, taps=((0, 1.0), (1, -p.phi)),
                kind="market", description="p_t - phi p_{t-1} = v_t - phi v_{t-1} + mispricing innovation"),
        Channel("target", [1.0, 1.0, 0.0], p.target_bias, p.target_family, p.target_scale, 5.0, kind="analyst",
                description="log consensus 12-month price target = v + u + optimism premium"),
    ]
    for k in ANCHORS:
        chans.append(Channel(f"anchor:{k}", [1.0, 0.0, 1.0], p.anchor_bias.get(k, 0.0), p.anchor_family,
                             p.anchor_scale.get(k, 0.25), p.nu_anchor, kind="fundamental",
                             description=f"log({k} per share x own trailing median multiple) = v + a + bias"))
    cols = [Column(i, 0, ch.name) for i, ch in enumerate(chans)]
    model = MultiChannelModel(proc, chans, cols)
    model.enabled = set(channels)
    return model


def column_index(model: MultiChannelModel) -> dict:
    return {col.label: j for j, col in enumerate(model.columns)}


def prepare(log_price: np.ndarray, p: FairValueParams, log_target: Optional[np.ndarray] = None,
            anchors: Optional[dict] = None, channels: Sequence[str] = ("price", "target", "sales", "earnings")) -> np.ndarray:
    """Observation matrix (T, 5) for the columns of ``build_model``; NaN = not observed that week."""
    T = len(log_price)
    y = np.full((T, 3 + len(ANCHORS)), np.nan)
    lp = np.asarray(log_price, dtype=float)
    if "price" in channels:
        y[0, 0] = lp[0]
        y[1:, 1] = lp[1:] - p.phi * lp[:-1]
    if log_target is not None and "target" in channels:
        y[:, 2] = log_target
    for i, k in enumerate(ANCHORS):
        if anchors is not None and k in anchors and k in channels:
            y[:, 3 + i] = anchors[k]
    return y


def run_filter(log_price, p: FairValueParams, log_target=None, anchors=None,
               channels=("price", "target", "sales", "earnings"), N: int = 5000, seed: int = 0,
               persistent_target_error: bool = True, persistent_anchor_error: bool = True, **kw) -> FilterResult:
    lp = np.asarray(log_price, dtype=float)
    model = build_model(p, v0=float(lp[0]), channels=channels, persistent_target_error=persistent_target_error,
                        persistent_anchor_error=persistent_anchor_error)
    y = prepare(lp, p, log_target, anchors, channels)
    fun = {"p_price_below_value": lambda t, X, h: (X[:, 0] > lp[t]).astype(float),
           "fair_value": lambda t, X, h: np.exp(X[:, 0])}
    fun.update(kw.pop("functionals", {}))
    res = BootstrapFilter(model, N, seed=seed, functionals=fun, **kw).run(y)
    res.meta["channels"] = list(channels)
    return res


def run_kalman(log_price, p: FairValueParams, log_target=None, anchors=None,
               channels=("price", "target", "sales", "earnings"), persistent_target_error: bool = True,
               persistent_anchor_error: bool = True):
    lp = np.asarray(log_price, dtype=float)
    model = build_model(p, v0=float(lp[0]), channels=channels, persistent_target_error=persistent_target_error,
                        persistent_anchor_error=persistent_anchor_error)
    y = prepare(lp, p, log_target, anchors, channels)
    return kalman_filter(y, model.linear_gaussian())


# ------------------------------------------------------------------------------------------------ summaries
def scenario_probabilities(res: FilterResult, p: FairValueParams, log_price_now: float,
                           horizons=(13, 26, 52), drops=(0.1, 0.2, 0.3), n_paths: int = 20000,
                           seed: int = 0) -> dict:
    """P(price falls by more than d within h weeks' horizon end) under the model, by simulating forward from the
    final posterior (fair value keeps diffusing/jumping, mispricing decays at rate phi)."""
    rng = np.random.default_rng(seed)
    W = res.final_weights / res.final_weights.sum()
    idx = rng.choice(W.size, size=n_paths, p=W)
    v = res.final_particles[idx, 0].copy()
    m = log_price_now - v
    out = {}
    hmax = max(horizons)
    for h in range(1, hmax + 1):
        z = rng.standard_normal(n_paths)
        if p.innovations == "student_t":
            g = rng.chisquare(p.nu_v, n_paths) / p.nu_v
            z = z * np.sqrt((p.nu_v - 2) / p.nu_v / g)
        v = v + p.g + p.sigma_v * z
        if p.jump_prob > 0:
            jump = rng.random(n_paths) < p.jump_prob
            v = v + jump * p.jump_sd * rng.standard_normal(n_paths)
        m = p.phi * m + p.sigma_m * rng.standard_normal(n_paths)
        if h in horizons:
            ret = v + m - log_price_now
            for d in drops:
                out[f"P(drop>{int(d * 100)}% at {h}w)"] = float(np.mean(ret < math.log(1 - d)))
            out[f"median_return_{h}w"] = float(np.expm1(np.median(ret)))
            out[f"q05_return_{h}w"] = float(np.expm1(np.quantile(ret, 0.05)))
            out[f"q95_return_{h}w"] = float(np.expm1(np.quantile(ret, 0.95)))
    return out


def posterior_summary(res: FilterResult, log_price: np.ndarray, t: Optional[int] = None) -> dict:
    """Fair-value posterior at step t (default: last): median, credible intervals, P(price < value)."""
    t = res.T - 1 if t is None else t
    missing = [q_ for q_ in SUMMARY_Q if q_ not in res.quantiles]
    if missing:
        raise ValueError(f"posterior_summary needs the filter run with quantiles {SUMMARY_Q}; missing {missing}")
    q = {k: float(np.exp(v[t, 0])) for k, v in res.quantiles.items()}
    price = float(np.exp(log_price[t]))
    f = res.functionals["p_price_below_value"]["mean"][t]
    return {"price": price, "fair_value_median": q.get(0.5), "fair_value_mean": float(res.functionals["fair_value"]["mean"][t]),
            "ci50": [q.get(0.25), q.get(0.75)], "ci80": [q.get(0.1), q.get(0.9)], "ci95": [q.get(0.025), q.get(0.975)],
            "p_price_below_value": float(f), "gap_median": (q.get(0.5) / price - 1.0) if q.get(0.5) else None}


SUMMARY_Q = (0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975)   # every quantile posterior_summary reads


def channel_sensitivity(log_price, p: FairValueParams, log_target=None, anchors=None, N: int = 5000, seed: int = 0,
                        channels=("price", "target", "sales", "earnings")) -> list:
    """Leave-one-channel-out and noise-scale sensitivity of the final posterior."""
    base = run_filter(log_price, p, log_target, anchors, channels, N, seed, quantiles=SUMMARY_Q)
    b = posterior_summary(base, np.asarray(log_price))
    rows = [{"variant": "all channels", **_compact(b)}]
    for ch in channels:
        if ch == "price":
            continue
        sub = tuple(c for c in channels if c != ch)
        r = run_filter(log_price, p, log_target, anchors, sub, N, seed, quantiles=SUMMARY_Q)
        s = posterior_summary(r, np.asarray(log_price))
        rows.append({"variant": f"without {ch}", **_compact(s),
                     "shift_vs_all": s["fair_value_median"] / b["fair_value_median"] - 1})
    for ch, attr in [("target", "target_scale"), ("sales", "anchor_scale"), ("earnings", "anchor_scale")]:
        if ch not in channels:
            continue
        for mult in (0.5, 2.0):
            if attr == "anchor_scale":
                q = replace(p, anchor_scale={**p.anchor_scale, ch: p.anchor_scale[ch] * mult})
            else:
                q = replace(p, target_scale=p.target_scale * mult)
            r = run_filter(log_price, q, log_target, anchors, channels, N, seed, quantiles=SUMMARY_Q)
            s = posterior_summary(r, np.asarray(log_price))
            rows.append({"variant": f"{ch} noise x{mult:g}", **_compact(s),
                         "shift_vs_all": s["fair_value_median"] / b["fair_value_median"] - 1})
    return rows


def _compact(s: dict) -> dict:
    return {"fair_value_median": s["fair_value_median"], "ci50_low": s["ci50"][0], "ci50_high": s["ci50"][1],
            "ci95_low": s["ci95"][0], "ci95_high": s["ci95"][1], "p_price_below_value": s["p_price_below_value"]}


# ------------------------------------------------------------------------------------------------ estimation
FREE = ["sigma_v", "phi", "sigma_m", "target_bias", "psi", "sigma_u", "target_scale", "sales_scale", "earnings_scale",
        "sales_bias", "earnings_bias", "psi_a", "sigma_a"]


def _unpack(theta, base: FairValueParams) -> FairValueParams:
    s = dict(zip(FREE, theta))
    sig = lambda x: 1 / (1 + math.exp(-x))
    return replace(base, sigma_v=math.exp(s["sigma_v"]), phi=sig(s["phi"]), sigma_m=math.exp(s["sigma_m"]),
                   target_bias=s["target_bias"], psi=sig(s["psi"]), sigma_u=math.exp(s["sigma_u"]),
                   target_scale=math.exp(s["target_scale"]),
                   anchor_scale={"sales": math.exp(s["sales_scale"]), "earnings": math.exp(s["earnings_scale"])},
                   anchor_bias={"sales": s["sales_bias"], "earnings": s["earnings_bias"]},
                   psi_a=sig(s["psi_a"]), sigma_a=math.exp(s["sigma_a"]))


def _pack(p: FairValueParams) -> np.ndarray:
    lg = lambda x: math.log(x / (1 - x))
    return np.array([math.log(p.sigma_v), lg(p.phi), math.log(p.sigma_m), p.target_bias, lg(p.psi), math.log(p.sigma_u),
                     math.log(p.target_scale), math.log(p.anchor_scale["sales"]), math.log(p.anchor_scale["earnings"]),
                     p.anchor_bias["sales"], p.anchor_bias["earnings"], lg(p.psi_a), math.log(p.sigma_a)])


_WORKER_SERIES: list = []


def _worker_init(series) -> None:
    global _WORKER_SERIES
    _WORKER_SERIES = series


def _worker_logliks(args) -> list:
    theta, idx, gbase = args
    q = _unpack(theta, gbase)
    return [run_kalman(*_series_args(_WORKER_SERIES[i], q)).loglik for i in idx]


def _series_args(s, q):
    lp, lt, an = s
    return lp, q, lt, an


def gaussian_version(base: FairValueParams) -> FairValueParams:
    return replace(base, innovations="gaussian", price_family="gaussian", target_family="gaussian",
                   anchor_family="gaussian", jump_prob=0.0)


def pooled_loglik(series: list, p: FairValueParams) -> float:
    """Sum of the exact Kalman log-likelihoods of the Gaussian version over the series (in series order)."""
    q = gaussian_version(p)
    tot = 0.0
    for s in series:
        tot += run_kalman(*_series_args(s, q)).loglik
    return tot


def fit_gaussian_mle(series: list, base: FairValueParams, maxiter: int = 400,
                     workers: int = 1) -> tuple[FairValueParams, dict]:
    """Pooled maximum likelihood of the Gaussian version by the exact Kalman likelihood (prediction-error
    decomposition), summed over the series in ``series`` = [(log_price, log_target, anchors), ...], by Nelder-Mead
    started at ``base``.

    ``workers`` > 1 evaluates the companies' likelihoods in parallel processes; the per-series values are summed in
    series order, so the objective, and therefore the whole optimization path, is identical to the serial one.

    The particle filter later runs the heavy-tailed version with these scales; estimating every parameter by
    noisy particle likelihoods would cost thousands of filter runs for little gain (see docs/math/09)."""
    gbase = gaussian_version(base)
    bad = (np.linalg.LinAlgError, ValueError, FloatingPointError, OverflowError)
    pool = None
    if workers > 1 and len(series) > 1:
        from concurrent.futures import ProcessPoolExecutor
        w = min(workers, len(series))
        chunks = [list(range(i, len(series), w)) for i in range(w)]
        pool = ProcessPoolExecutor(max_workers=w, initializer=_worker_init, initargs=(series,))

    def nll(theta):
        try:
            if pool is None:
                q = _unpack(theta, gbase)
                tot = 0.0
                for s in series:
                    tot += run_kalman(*_series_args(s, q)).loglik
                return -tot
            ll = np.empty(len(series))
            for idx, vals in zip(chunks, pool.map(_worker_logliks, [(theta, c, gbase) for c in chunks])):
                ll[idx] = vals
            tot = 0.0
            for v in ll:                                   # same order of addition as the serial loop
                tot += float(v)
            return -tot
        except bad:
            return 1e12

    try:
        x0 = _pack(gbase)
        r = optimize.minimize(nll, x0, method="Nelder-Mead", options={"maxiter": maxiter, "xatol": 1e-3, "fatol": 0.05})
    finally:
        if pool is not None:
            pool.shutdown()
    fitted = _unpack(r.x, base)
    return fitted, {"loglik": float(-r.fun), "iterations": int(r.nit), "converged": bool(r.success),
                    "n_series": len(series)}
