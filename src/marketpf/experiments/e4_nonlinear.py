"""E4. When do nonlinear models outperform Kalman filters?

Five dials, each turned from 'Kalman is exact' to 'Kalman is badly wrong', on synthetic data with known truth:

  nonlinearity   y = x + kappa x^2 / 2 + noise, kappa = 0 .. 2         EKF, UKF, linear KF vs PF
  tails          observation noise Student-t with nu = 30 .. 2.5        moment-matched KF vs PF-t
  jumps          jump probability 0 .. 10% per step, jump sd 10x the diffusion sd     moment-matched KF vs PF-jump
  vol of vol     stochastic volatility with sigma_eta = 0.05 .. 0.5     QML Kalman (log r^2) vs PF
  bimodality     the UNGM benchmark                                    EKF, UKF vs PF

Metrics: RMSE of the filtered mean against the truth, coverage of 90% intervals, and the mean log predictive
density of the observations (the likelihood each filter assigns to what actually happened next; for the
Kalman-family filters it is their Gaussian predictive).  The ratio RMSE(Kalman-type) / RMSE(PF) is the headline:
above 1 the particle filter wins.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from marketpf.core.bootstrap import BootstrapFilter
from marketpf.core.kalman import extended_kalman_filter, kalman_filter, unscented_kalman_filter
from marketpf.core.ssm import LinearGaussianSpec
from marketpf.experiments.common import Context, Experiment
from marketpf.models.heavy_tailed import HeavyTailedLevel
from marketpf.models.jump_diffusion import JumpDiffusionLevel
from marketpf.models.nonlinear import UNGM, NonlinearityFamily
from marketpf.models.stochastic_vol import StochasticVolatility


def _gauss_metrics(name, x, mean, sd, ll_inc):
    e = mean - x
    return {"filter": name, "rmse": float(np.sqrt(np.mean(e ** 2))),
            "coverage90": float(np.mean(np.abs(e) <= 1.645 * sd)), "logscore": float(np.mean(ll_inc))}


def _pf_metrics(name, x, res):
    e = res.mean[:, 0] - x
    lo, hi = res.quantiles[0.05][:, 0], res.quantiles[0.95][:, 0]
    return {"filter": name, "rmse": float(np.sqrt(np.mean(e ** 2))),
            "coverage90": float(np.mean((x >= lo) & (x <= hi))), "logscore": float(np.mean(res.loglik_inc))}


def _pf(model, y, N, seed):
    return BootstrapFilter(model, N, seed=seed, quantiles=(0.05, 0.95)).run(y)


def dial_nonlinearity(ctx, R, N, T, rng):
    rows = []
    for kappa in [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]:
        m = NonlinearityFamily(kappa=kappa, phi=0.9, sigma_x=1.0, sigma_y=0.5)
        spec = m.nonlinear_gaussian()
        lin = LinearGaussianSpec(F=np.array([[m.phi]]), Q=np.array([[1.0]]), H=np.eye(1), R=np.array([[0.25]]),
                                 m0=np.zeros(1), P0=np.array([[m.s0 ** 2]]))
        for r in range(R):
            x, y = m.simulate(T, rng); x = x[:, 0]
            for name, fn in [("EKF", lambda: extended_kalman_filter(y, spec)),
                             ("UKF", lambda: unscented_kalman_filter(y, spec)),
                             ("linear KF", lambda: kalman_filter(y, lin))]:
                k = fn()
                rows.append({"dial": "nonlinearity", "level": kappa, "rep": r,
                             **_gauss_metrics(name, x, k.mean[:, 0], k.sd[:, 0], k.loglik_inc)})
            rows.append({"dial": "nonlinearity", "level": kappa, "rep": r,
                         **_pf_metrics("PF", x, _pf(m, y, N, ctx.seed + r))})
    return rows


def dial_tails(ctx, R, N, T, rng):
    rows = []
    for nu in [30.0, 10.0, 5.0, 3.0, 2.5]:
        truth = HeavyTailedLevel(0.05, 0.05, "student_t", nu=nu, m0=0.0, s0=0.2)
        gauss = truth.linear_gaussian()
        for r in range(R):
            x, y = truth.simulate(T, rng); x = x[:, 0]
            k = kalman_filter(y, gauss)
            rows.append({"dial": "tails", "level": nu, "rep": r, **_gauss_metrics("KF (moment-matched)", x,
                                                                                  k.mean[:, 0], k.sd[:, 0], k.loglik_inc)})
            rows.append({"dial": "tails", "level": nu, "rep": r, **_pf_metrics("PF", x, _pf(truth, y, N, ctx.seed + r))})
    return rows


def dial_jumps(ctx, R, N, T, rng):
    rows = []
    for p in [0.0, 0.005, 0.02, 0.05, 0.1]:
        truth = JumpDiffusionLevel(sigma=0.01, jump_prob=max(p, 1e-6), jump_sd=0.10, obs_scale=0.02, s0=0.05)
        for r in range(R):
            x, y = truth.simulate(T, rng); x = x[:, 0]
            k = kalman_filter(y, truth.linear_gaussian())
            rows.append({"dial": "jumps", "level": p, "rep": r,
                         **_gauss_metrics("KF (moment-matched)", x, k.mean[:, 0], k.sd[:, 0], k.loglik_inc)})
            rows.append({"dial": "jumps", "level": p, "rep": r, **_pf_metrics("PF", x, _pf(truth, y, N, ctx.seed + r))})
    return rows


def dial_volvol(ctx, R, N, T, rng):
    rows = []
    for s in [0.05, 0.15, 0.3, 0.5]:
        m = StochasticVolatility(mu=-9.0, phi=0.97 if s < 0.4 else 0.95, sigma=s)
        for r in range(R):
            x, y = m.simulate(T, rng); x = x[:, 0]
            q = kalman_filter(m.qml_transform(y), m.qml_spec())
            g = _gauss_metrics("QML Kalman (log r^2)", x, q.mean[:, 0], q.sd[:, 0], np.full(T, np.nan))
            g["logscore"] = np.nan          # its likelihood is for log r^2, not comparable
            rows.append({"dial": "vol of vol", "level": s, "rep": r, **g})
            rows.append({"dial": "vol of vol", "level": s, "rep": r, **_pf_metrics("PF", x, _pf(m, y, N, ctx.seed + r))})
    return rows


def dial_ungm(ctx, R, N, T, rng):
    rows = []
    m = UNGM()
    spec = m.nonlinear_gaussian()
    for r in range(R):
        x, y = m.simulate(T, rng); x = x[:, 0]
        for name, fn in [("EKF", lambda: extended_kalman_filter(y, spec)), ("UKF", lambda: unscented_kalman_filter(y, spec))]:
            k = fn()
            rows.append({"dial": "bimodality (UNGM)", "level": 1.0, "rep": r,
                         **_gauss_metrics(name, x, k.mean[:, 0], k.sd[:, 0], k.loglik_inc)})
        rows.append({"dial": "bimodality (UNGM)", "level": 1.0, "rep": r, **_pf_metrics("PF", x, _pf(m, y, N, ctx.seed + r))})
    return rows


def run(ctx: Context) -> dict:
    R = 4 if ctx.quick else 20
    N = 1000 if ctx.quick else 3000
    T = 200
    rng = np.random.default_rng(ctx.seed)
    rows = []
    for fn in (dial_nonlinearity, dial_tails, dial_jumps, dial_volvol, dial_ungm):
        rows += fn(ctx, R, N, T if fn is not dial_volvol else 500, rng)
    df = ctx.table("runs", pd.DataFrame(rows))
    # headline accuracy = pooled RMSE, sqrt(mean over datasets of each dataset's MSE): the posterior mean minimizes
    # expected squared error, so this is the statistic on which the Bayes filter should win.  The median of
    # per-dataset RMSEs is kept as a secondary column (see the note on why it misleads with bimodal posteriors).
    df["mse"] = df["rmse"] ** 2
    s = df.groupby(["dial", "level", "filter"]).agg(rmse=("mse", lambda v: float(np.sqrt(np.mean(v)))),
                                                    rmse_median=("rmse", "median"), coverage90=("coverage90", "mean"),
                                                    logscore=("logscore", "mean")).reset_index()
    ctx.table("summary", s)
    ratios = []
    for (dial, level), g in s.groupby(["dial", "level"]):
        g = g.set_index("filter")
        pf = g.loc["PF", "rmse"]
        sub = df[(df["dial"] == dial) & (df["level"] == level)].pivot(index="rep", columns="filter", values="mse")
        for f in g.index:
            if f != "PF":
                d = (sub[f] - sub["PF"]).dropna()                  # paired: same dataset, MSE(Kalman-type) - MSE(PF)
                t = float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))) if len(d) > 2 and d.std(ddof=1) > 0 else np.nan
                ratios.append({"dial": dial, "level": level, "kalman_type": f, "rmse_ratio": g.loc[f, "rmse"] / pf,
                               "rmse_ratio_median": g.loc[f, "rmse_median"] / g.loc["PF", "rmse_median"],
                               "mse_diff_t": t, "datasets_pf_better": int((d > 0).sum()), "datasets": int(len(d)),
                               "logscore_gain_pf": (g.loc["PF", "logscore"] - g.loc[f, "logscore"])
                               if np.isfinite(g.loc[f, "logscore"]) else np.nan})
    rt = ctx.table("rmse_ratios", pd.DataFrame(ratios))
    ctx.notes.append("Metric revision recorded after the first full run: the summary first used the median of "
                     "per-dataset RMSEs. With strong nonlinearity the posterior is bimodal, the UKF commits to one "
                     "mode and is either nearly exact or far off, so per-dataset RMSEs are bimodal and their median "
                     "(UKF/PF 0.81 at kappa=2) misstates expected accuracy; a check with 3,000-100,000 particles "
                     "showed the particle filter had converged. Headline ratios now use the pooled RMSE "
                     "sqrt(mean MSE), which the posterior mean minimizes; median ratios stay in the table.")
    ctx.config = {"R": R, "N": N, "T": T}
    ctx.web = {"summary": s.to_dict("records"), "ratios": rt.to_dict("records")}

    def ratio(dial, level, f):
        q = rt[(rt["dial"] == dial) & (np.isclose(rt["level"], level)) & (rt["kalman_type"] == f)]
        return float(q["rmse_ratio"].iloc[0]) if len(q) else float("nan")

    ctx.summary = {
        "ukf_over_pf_kappa": {k: ratio("nonlinearity", k, "UKF") for k in [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]},
        "ekf_over_pf_kappa": {k: ratio("nonlinearity", k, "EKF") for k in [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]},
        "kf_over_pf_nu": {k: ratio("tails", k, "KF (moment-matched)") for k in [30.0, 10.0, 5.0, 3.0, 2.5]},
        "kf_over_pf_jump_prob": {k: ratio("jumps", k, "KF (moment-matched)") for k in [0.0, 0.005, 0.02, 0.05, 0.1]},
        "qml_over_pf_volvol": {k: ratio("vol of vol", k, "QML Kalman (log r^2)") for k in [0.05, 0.15, 0.3, 0.5]},
        "ungm": {f: ratio("bimodality (UNGM)", 1.0, f) for f in ["EKF", "UKF"]},
    }
    S = ctx.summary

    def med_ratio(dial, level, f):
        q = rt[(rt["dial"] == dial) & (np.isclose(rt["level"], level)) & (rt["kalman_type"] == f)]
        return float(q["rmse_ratio_median"].iloc[0]) if len(q) else float("nan")

    def row(dial, level, f):
        q = rt[(rt["dial"] == dial) & (np.isclose(rt["level"], level)) & (rt["kalman_type"] == f)]
        return q.iloc[0] if len(q) else None

    k2 = row("nonlinearity", 2.0, "UKF")
    S["ukf_over_pf_kappa_median"] = {k: med_ratio("nonlinearity", k, "UKF") for k in [0.0, 1.0, 2.0]}
    S["ukf_kappa2_mse_diff_t"] = float(k2["mse_diff_t"]) if k2 is not None else None
    sig = lambda r: r is not None and np.isfinite(r["mse_diff_t"]) and abs(r["mse_diff_t"]) >= 2
    text = (f"Ratios of pooled RMSE, Kalman-type / particle filter (above 1 the particle filter is more accurate), with "
            f"paired t-statistics over 20 datasets. Bimodal UNGM: EKF {S['ungm']['EKF']:.1f}x, UKF "
            f"{S['ungm']['UKF']:.1f}x. Heavy-tailed noise: {S['kf_over_pf_nu'][30.0]:.2f}x at nu=30 rising to "
            f"{S['kf_over_pf_nu'][2.5]:.2f}x at nu=2.5. Jumps: {S['kf_over_pf_jump_prob'][0.005]:.2f}x at 0.5% per step, "
            f"{S['kf_over_pf_jump_prob'][0.1]:.2f}x at 10%. Stochastic volatility: the log-r^2 Kalman filter "
            f"{S['qml_over_pf_volvol'][0.05]:.2f}x-{S['qml_over_pf_volvol'][0.5]:.2f}x. Strong but smooth nonlinearity "
            f"is the exception: at kappa=2 the EKF is {S['ekf_over_pf_kappa'][2.0]:.2f}x, but the UKF's point estimate "
            f"is {S['ukf_over_pf_kappa'][2.0]:.2f}x the particle filter's error"
            + (f" (t = {k2['mse_diff_t']:.2f}, particle filter better in {int(k2['datasets_pf_better'])} of "
               f"{int(k2['datasets'])} datasets: {'significant' if sig(k2) else 'not significant'})" if k2 is not None else "")
            + f"; the posterior there is bimodal and the UKF commits to the mode the dynamics favour. For the whole "
              f"predictive distribution the particle filter is far better ({float(k2['logscore_gain_pf']) if k2 is not None else float('nan'):.2f} "
              f"nats per step in log score).")
    return {"text": text, "metrics": {"ukf_ratio_kappa2": S["ukf_over_pf_kappa"][2.0],
                                      "kf_ratio_nu25": S["kf_over_pf_nu"][2.5],
                                      "kf_ratio_jump10": S["kf_over_pf_jump_prob"][0.1],
                                      "ekf_ratio_ungm": S["ungm"]["EKF"]}}


EXPERIMENT = Experiment(
    id="E4-nonlinear", title="When do nonlinear models outperform Kalman filters?",
    question="As nonlinearity, tail weight, jump intensity and volatility-of-volatility grow, when does the particle "
             "filter beat the Kalman filter and its extended/unscented variants?", data_class="synthetic",
    method="five dials from Kalman-exact to Kalman-wrong; 20 datasets per level; RMSE vs truth, 90% coverage, "
           "log predictive score", expectation="Ratios near 1 in the Gaussian corner, rising with each dial.",
    run=run, tags=("kalman", "ekf", "ukf", "nonlinear", "jumps", "stochastic-volatility"))
