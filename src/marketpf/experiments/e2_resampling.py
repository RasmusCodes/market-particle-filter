"""E2. When does resampling cause information loss?

Resampling is a trade: it adds Monte Carlo noise *now* (a weighted sample is replaced by a noisier unweighted one)
to prevent weight degeneracy *later*.  It loses information in two ways, both measured here:

  A. Added variance at one step.  For fixed particles with a given ESS, the conditional variance that each
     scheme adds to an estimate of E[x] (by 4,000 repeated resamplings), relative to Var(x)/N.  Multinomial adds
     exactly Var_W(x)/N; stratified and systematic add less; with uniform weights systematic adds nothing.
  B. Schedules.  Local-level model (exact Kalman answer) in three information regimes, resampling never, always or
     when ESS < tau N, for the four schemes: error of the filtered mean and of the log-likelihood.
  C. Path diversity.  The same runs' genealogies: distinct ancestors of today's particles 1..100 steps back.
     Delayed observations evaluate the likelihood on these ancestral states, so a delayed channel is only as good
     as the diversity left at its delay: filter error versus the delay of an observation channel, against the
     exact state-augmented Kalman filter.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from marketpf.core.bootstrap import BootstrapFilter
from marketpf.core.diagnostics import unique_ancestors
from marketpf.core.kalman import kalman_filter
from marketpf.core.resampling import RESAMPLERS
from marketpf.experiments.common import Context, Experiment
from marketpf.models.linear_gaussian import LocalLevelModel
from marketpf.models.multichannel import Channel, Column, LatentProcess, MultiChannelModel

SCHEMES = ["multinomial", "residual", "stratified", "systematic"]


def part_a(ctx: Context) -> pd.DataFrame:
    rng = np.random.default_rng(ctx.seed)
    N = 1000
    M = 600 if ctx.quick else 4000
    x = rng.standard_normal(N)
    rows = []
    for prec in [0.0, 0.05, 0.2, 0.5, 1.0, 2.0, 5.0, 20.0]:
        y = 0.8
        lw = -0.5 * prec * (y - x) ** 2
        W = np.exp(lw - lw.max()); W /= W.sum()
        ess_frac = 1.0 / np.dot(W, W) / N
        target = float(W @ x)
        var_w = float(W @ (x - target) ** 2)
        for sch in SCHEMES:
            est = np.empty(M)
            for m in range(M):
                A = RESAMPLERS[sch](W, rng)
                est[m] = x[A].mean()
            rows.append({"obs_precision": prec, "ess_frac": ess_frac, "scheme": sch,
                         "added_var_rel": float(np.var(est) / (var_w / N)) if var_w > 0 else np.nan,
                         "bias": float(est.mean() - target)})
    return pd.DataFrame(rows)


def part_b(ctx: Context) -> pd.DataFrame:
    regimes = {"low information (sigma_y=5)": 5.0, "balanced (sigma_y=1)": 1.0, "high information (sigma_y=0.1)": 0.1}
    taus = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
    N, T = 500, 200
    R = 6 if ctx.quick else 30
    rng = np.random.default_rng(ctx.seed + 1)
    rows = []
    for rname, sy in regimes.items():
        model = LocalLevelModel(sigma_x=1.0, sigma_y=sy, m0=0.0, s0=1.0)
        x, y = model.simulate(T, rng)
        kf = kalman_filter(y, model.linear_gaussian())
        for sch in SCHEMES:
            for tau in taus:
                for r in range(R):
                    res = BootstrapFilter(model, N, resampling=sch, ess_threshold=tau, seed=ctx.seed + 17 * r,
                                          quantiles=None, track_genealogy=True).run(y)
                    rel = (res.mean[:, 0] - kf.mean[:, 0]) / kf.sd[:, 0]
                    ua = unique_ancestors(res.genealogy)
                    rows.append({"regime": rname, "sigma_y": sy, "scheme": sch, "tau": tau, "rep": r,
                                 "rel_rmse": float(np.sqrt(np.mean(rel ** 2))),
                                 "loglik_err": res.loglik - kf.loglik, "resample_rate": res.resampling_rate(),
                                 "mean_ess_frac": float(np.mean(res.ess) / N),
                                 "min_ess_frac": float(np.min(res.ess) / N),
                                 "ancestors_lag10": int(ua[-11]), "ancestors_lag50": int(ua[-51]),
                                 "ancestors_lag100": int(ua[-101])})
    return pd.DataFrame(rows)


def delayed_model(delay: int, s_delay: float = 0.2, s_now: float = 2.0) -> MultiChannelModel:
    proc = LatentProcess(F=[[0.98]], d=[0.0], Q=[[0.1 ** 2]], m0=[0.0], P0=[[0.5 ** 2]], state_names=("x",))
    chans = [Channel("weak contemporaneous", [1.0], scale=s_now), Channel("precise but delayed", [1.0], scale=s_delay)]
    return MultiChannelModel(proc, chans, [Column(0, 0), Column(1, delay)])


def part_c(ctx: Context) -> pd.DataFrame:
    delays = [0, 1, 2, 5, 10, 20, 40]
    T, N = 300, 1000
    R = 4 if ctx.quick else 16
    rng = np.random.default_rng(ctx.seed + 2)
    rows = []
    for L in delays:
        model = delayed_model(L)
        x, y = model.simulate(T, rng)
        y = np.atleast_2d(y)
        kf = kalman_filter(y, model.linear_gaussian())
        n = model.process.dim
        for tau in [0.5, 1.0]:
            for r in range(R):
                res = BootstrapFilter(model, N, ess_threshold=tau, seed=ctx.seed + 13 * r + L, quantiles=None).run(y)
                rel = (res.mean[:, 0] - kf.mean[:, 0]) / np.sqrt(kf.cov[:, 0, 0])
                rows.append({"delay": L, "tau": tau, "rep": r, "rel_rmse": float(np.sqrt(np.mean(rel[L:] ** 2))),
                             "loglik_err": res.loglik - kf.loglik,
                             "truth_rmse_pf": float(np.sqrt(np.mean((res.mean[:, 0] - x[:, 0]) ** 2))),
                             "truth_rmse_kf": float(np.sqrt(np.mean((kf.mean[:, 0] - x[:, 0]) ** 2)))})
    return pd.DataFrame(rows)


def run(ctx: Context) -> dict:
    ctx.config = {"N_schedules": 500, "T": 200, "schemes": SCHEMES}
    A = ctx.table("a_added_variance", part_a(ctx))
    B = ctx.table("b_schedules", part_b(ctx))
    C = ctx.table("c_delay", part_c(ctx))
    sb = B.groupby(["regime", "scheme", "tau"]).agg(
        rel_rmse=("rel_rmse", "median"), loglik_sd=("loglik_err", "std"), resample_rate=("resample_rate", "mean"),
        min_ess=("min_ess_frac", "mean"), anc10=("ancestors_lag10", "mean"), anc50=("ancestors_lag50", "mean"),
        anc100=("ancestors_lag100", "mean")).reset_index()
    ctx.table("b_summary", sb)
    sc = C.groupby(["delay", "tau"]).agg(rel_rmse=("rel_rmse", "median"), loglik_sd=("loglik_err", "std"),
                                         loglik_bias=("loglik_err", "mean")).reset_index()
    ctx.table("c_summary", sc)

    sys_b = sb[sb["scheme"] == "systematic"]
    low = sys_b[sys_b["regime"].str.startswith("low")].set_index("tau")
    high = sys_b[sys_b["regime"].str.startswith("high")].set_index("tau")
    a_uniform = A[(A["obs_precision"] == 0.0)].set_index("scheme")["added_var_rel"].to_dict()
    a_mid = A[(A["obs_precision"] == 1.0)].set_index("scheme")["added_var_rel"].to_dict()
    best = sb.loc[sb.groupby("regime")["rel_rmse"].idxmin(), ["regime", "scheme", "tau", "rel_rmse"]]
    ctx.summary = {
        "added_variance_uniform_weights": a_uniform, "added_variance_ess_mid": a_mid,
        "low_info_rel_rmse_always_vs_adaptive": [float(low.loc[1.0, "rel_rmse"]), float(low.loc[0.5, "rel_rmse"])],
        "high_info_rel_rmse_never_vs_adaptive": [float(high.loc[0.0, "rel_rmse"]), float(high.loc[0.5, "rel_rmse"])],
        "best_per_regime": best.to_dict("records"),
        "ancestors_lag50_always_vs_adaptive_balanced": [
            float(sys_b[(sys_b["regime"].str.startswith("balanced")) & (sys_b["tau"] == 1.0)]["anc50"].iloc[0]),
            float(sys_b[(sys_b["regime"].str.startswith("balanced")) & (sys_b["tau"] == 0.5)]["anc50"].iloc[0])],
        "delay_rel_rmse_tau05": sc[sc["tau"] == 0.5].set_index("delay")["rel_rmse"].to_dict(),
    }
    ctx.web = {"a": A.to_dict("records"), "b_summary": sb.to_dict("records"), "c_summary": sc.to_dict("records")}
    d = ctx.summary["delay_rel_rmse_tau05"]
    text = (f"Resampling destroys information whenever the weights were not degenerate. With uniform weights, "
            f"multinomial resampling adds {a_uniform['multinomial']:.2f}x the variance of an iid sample while "
            f"systematic adds {a_uniform['systematic']:.2f}x. With noisy observations (weights nearly equal) resampling "
            f"every step gives a filter error of {low.loc[1.0, 'rel_rmse']:.3f} posterior sds against "
            f"{low.loc[0.5, 'rel_rmse']:.3f} for resampling only when ESS < N/2; with precise observations never "
            f"resampling collapses (error {high.loc[0.0, 'rel_rmse']:.2f} vs {high.loc[0.5, 'rel_rmse']:.3f}). The "
            f"loss that adaptive schedules cannot avoid is path diversity: a precise channel delayed by 40 steps is "
            f"filtered with error {d.get(40, float('nan')):.3f} posterior sds against {d.get(0, float('nan')):.3f} "
            f"without delay, because the particles' ancestors at that lag have coalesced.")
    return {"text": text, "metrics": {"lowinfo_always": float(low.loc[1.0, "rel_rmse"]),
                                      "lowinfo_adaptive": float(low.loc[0.5, "rel_rmse"]),
                                      "highinfo_never": float(high.loc[0.0, "rel_rmse"]),
                                      "delay40_rel_rmse": float(d.get(40, np.nan))}}


EXPERIMENT = Experiment(
    id="E2-resampling", title="When does resampling cause information loss?",
    question="When does resampling help, when does it only add noise, and what does it do to the particles' past?",
    data_class="synthetic",
    method="repeated resampling of fixed weighted samples; 4 schemes x 7 ESS thresholds x 3 information regimes on "
           "the local-level model (exact Kalman reference); genealogies; delayed channels vs augmented Kalman",
    expectation="Resampling uniform-ish weights only adds noise (multinomial most); never resampling collapses; "
                "path degeneracy makes long delays costly.",
    run=run, tags=("smc", "resampling", "degeneracy"))
