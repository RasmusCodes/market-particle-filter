"""E1. How many particles are necessary?

Design (synthetic, known answers):
  A. Local-level model where the Kalman filter is exact.  Particle error of the filtered mean, measured in units
     of the exact posterior sd, and the error of the log-likelihood estimate, for N = 10 .. 30,000 and T = 50, 200,
     800.  Monte Carlo theory: mean error ~ c / sqrt(N); Var(log L^) ~ c' T / N, so the N that keeps the likelihood
     estimator's sd near 1 (what particle MCMC needs) grows linearly with T.
  B. Informativeness: the same model with observation noise from 2x to 1/30x the state noise.  The more an
     observation moves the posterior away from the prior predictive (Kullback-Leibler divergence D per step,
     exact for Gaussians), the more particles land in the wrong place; Chatterjee & Diaconis (2018) suggest N must
     grow roughly like exp(D).
  C. Nonlinear models (stochastic volatility; the bimodal UNGM) against a 200,000-particle reference run.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from marketpf.core.bootstrap import BootstrapFilter
from marketpf.core.kalman import kalman_filter
from marketpf.experiments.common import Context, Experiment
from marketpf.models.linear_gaussian import LocalLevelModel
from marketpf.models.nonlinear import UNGM
from marketpf.models.stochastic_vol import StochasticVolatility


def _pf(model, y, N, seed, **kw):
    return BootstrapFilter(model, N, seed=seed, quantiles=None, **kw).run(y)


def gaussian_kl_per_step(kf) -> float:
    """Mean KL( posterior_t || predictive_t ) for a univariate Kalman run (nats per observation)."""
    m, v = kf.mean[:, 0], kf.cov[:, 0, 0]
    mp, vp = kf.pred_mean[:, 0], kf.pred_cov[:, 0, 0]
    kl = 0.5 * (np.log(vp / v) + (v + (m - mp) ** 2) / vp - 1.0)
    return float(np.mean(kl))


def part_a(ctx: Context) -> pd.DataFrame:
    Ns = [10, 30, 100, 300, 1000, 3000, 10000] if ctx.quick else [10, 30, 100, 300, 1000, 3000, 10000, 30000]
    Ts = [50, 200] if ctx.quick else [50, 200, 800]
    R = 8 if ctx.quick else 40
    rng = np.random.default_rng(ctx.seed)
    rows = []
    for T in Ts:
        model = LocalLevelModel(sigma_x=1.0, sigma_y=1.0, m0=0.0, s0=1.0)
        x, y = model.simulate(T, rng)
        kf = kalman_filter(y, model.linear_gaussian())
        sd = kf.sd[:, 0]
        for N in Ns:
            if T * N > 8_000_000 and N > 10000:
                continue
            for r in range(R):
                res = _pf(model, y, N, seed=ctx.seed + 1000 * r + N)
                rel = (res.mean[:, 0] - kf.mean[:, 0]) / sd
                rows.append({"part": "A", "T": T, "N": N, "rep": r, "rel_rmse": float(np.sqrt(np.mean(rel ** 2))),
                             "sd_ratio": float(np.mean(res.sd[:, 0] / sd)), "loglik_err": res.loglik - kf.loglik,
                             "mean_ess_frac": float(np.mean(res.ess) / N), "resample_rate": res.resampling_rate(),
                             "seconds": res.meta["seconds"]})
    return pd.DataFrame(rows)


def part_b(ctx: Context) -> tuple[pd.DataFrame, pd.DataFrame]:
    sig_y = [2.0, 1.0, 0.3, 0.1, 0.03]
    Ns = [30, 100, 300, 1000, 3000, 10000] if ctx.quick else [30, 100, 300, 1000, 3000, 10000, 30000]
    R = 6 if ctx.quick else 25
    T = 200
    rng = np.random.default_rng(ctx.seed + 1)
    rows, kl_rows = [], []
    for s in sig_y:
        model = LocalLevelModel(sigma_x=1.0, sigma_y=s, m0=0.0, s0=1.0)
        x, y = model.simulate(T, rng)
        kf = kalman_filter(y, model.linear_gaussian())
        kl = gaussian_kl_per_step(kf)
        kl_rows.append({"sigma_y": s, "snr_q": 1.0 / s ** 2, "kl_per_step": kl, "exp_kl": math.exp(kl)})
        for N in Ns:
            for r in range(R):
                res = _pf(model, y, N, seed=ctx.seed + 7 * r + N)
                rel = (res.mean[:, 0] - kf.mean[:, 0]) / kf.sd[:, 0]
                rows.append({"part": "B", "sigma_y": s, "N": N, "rep": r, "rel_rmse": float(np.sqrt(np.mean(rel ** 2))),
                             "loglik_err": res.loglik - kf.loglik, "mean_ess_frac": float(np.mean(res.ess) / N)})
    return pd.DataFrame(rows), pd.DataFrame(kl_rows)


def part_c(ctx: Context) -> pd.DataFrame:
    rng = np.random.default_rng(ctx.seed + 2)
    Nref = 20000 if ctx.quick else 200000
    Ns = [30, 100, 300, 1000, 3000] if ctx.quick else [30, 100, 300, 1000, 3000, 10000]
    R = 5 if ctx.quick else 20
    rows = []
    cases = [("SV", StochasticVolatility(mu=-9.0, phi=0.97, sigma=0.2), 300),
             ("UNGM", UNGM(), 100)]
    for name, model, T in cases:
        x, y = model.simulate(T, rng)
        ref = _pf(model, y, Nref, seed=ctx.seed + 99)
        ref_sd = np.sqrt(ref.var[:, 0])
        for N in Ns:
            for r in range(R):
                res = _pf(model, y, N, seed=ctx.seed + 31 * r + N)
                rel = (res.mean[:, 0] - ref.mean[:, 0]) / np.maximum(ref_sd, 1e-9)
                rows.append({"part": "C", "model": name, "T": T, "N": N, "rep": r,
                             "rel_rmse": float(np.sqrt(np.mean(rel ** 2))), "loglik_err": res.loglik - ref.loglik,
                             "truth_rmse": float(np.sqrt(np.mean((res.mean[:, 0] - x[:, 0]) ** 2))),
                             "ref_truth_rmse": float(np.sqrt(np.mean((ref.mean[:, 0] - x[:, 0]) ** 2)))})
    return pd.DataFrame(rows)


def _slope(df, xcol="N", ycol="rel_rmse"):
    g = df.groupby(xcol)[ycol].median()
    return float(np.polyfit(np.log(g.index.values.astype(float)), np.log(g.values), 1)[0])


def run(ctx: Context) -> dict:
    ctx.config = {"model_A": "local level sigma_x=1 sigma_y=1", "resampling": "systematic", "ess_threshold": 0.5}
    A = ctx.table("a_local_level", part_a(ctx))
    B, KL = part_b(ctx)
    ctx.table("b_informativeness", B)
    ctx.table("b_kl", KL)
    C = ctx.table("c_nonlinear", part_c(ctx))

    sa = A.groupby(["T", "N"]).agg(rel_rmse=("rel_rmse", "median"), loglik_sd=("loglik_err", "std"),
                                   loglik_bias=("loglik_err", "mean"), ess=("mean_ess_frac", "mean"),
                                   seconds=("seconds", "median")).reset_index()
    ctx.table("a_summary", sa)
    slope = _slope(A[A["T"] == 200])
    # N needed for sd(log L^) <= 1, by log-log interpolation, per T
    need = {}
    for T, g in sa.groupby("T"):
        g = g.sort_values("N")
        ok = g[g["loglik_sd"] <= 1.0]
        need[int(T)] = int(ok["N"].iloc[0]) if len(ok) else None
    sb = B.groupby(["sigma_y", "N"]).agg(rel_rmse=("rel_rmse", "median"), ess=("mean_ess_frac", "mean")).reset_index()
    sb = sb.merge(KL, on="sigma_y")
    ctx.table("b_summary", sb)
    need_b = {}
    for s, g in sb.groupby("sigma_y"):
        g = g.sort_values("N")
        ok = g[g["rel_rmse"] <= 0.05]
        need_b[float(s)] = int(ok["N"].iloc[0]) if len(ok) else None
    sc = C.groupby(["model", "N"]).agg(rel_rmse=("rel_rmse", "median"), truth_rmse=("truth_rmse", "median"),
                                       ref_truth_rmse=("ref_truth_rmse", "first"),
                                       loglik_sd=("loglik_err", "std")).reset_index()
    ctx.table("c_summary", sc)
    need_c = {}
    for mname, g in sc.groupby("model"):
        ok = g[g["rel_rmse"] <= 0.05].sort_values("N")
        need_c[mname] = int(ok["N"].iloc[0]) if len(ok) else None

    a1000 = sa[(sa["T"] == 200) & (sa["N"] == 1000)].iloc[0]
    nmax_b, nmax_c = int(B["N"].max()), int(C["N"].max())
    fmt = lambda v, nmax: f"{v:,}" if v else f"more than {nmax:,}"
    ctx.summary = {"slope_log_error_vs_log_N": slope, "N_for_loglik_sd_le_1": need,
                   "N_for_5pct_mean_error_by_sigma_y": need_b, "N_for_5pct_mean_error_nonlinear": need_c,
                   "rel_rmse_T200_N1000": float(a1000["rel_rmse"]), "loglik_sd_T200_N1000": float(a1000["loglik_sd"])}
    ctx.web = {"a_summary": sa.to_dict("records"), "b_summary": sb.to_dict("records"), "c_summary": sc.to_dict("records")}
    T_ratio = None
    if need.get(200) and need.get(50):
        T_ratio = need[200] / need[50]
    kl = KL.set_index("sigma_y")["kl_per_step"]
    need_txt = ", ".join(f"T={k}: {fmt(v, int(A['N'].max()))}" for k, v in need.items())
    text = (f"Particle error of the filtered mean falls like N^{slope:.2f} (theory: -0.5). In the local-level model "
            f"(T=200) N=1,000 leaves an error of {a1000['rel_rmse']:.1%} of the posterior sd and a log-likelihood "
            f"sd of {a1000['loglik_sd']:.2f}. The N needed for a log-likelihood sd of at most 1 grows with the series "
            f"length ({need_txt}). How informative each observation is matters most: the N needed for a 5% mean error "
            f"is {fmt(need_b.get(2.0), nmax_b)} when observations are noisy (KL {kl.get(2.0, float('nan')):.2f} nats per "
            f"step) and {fmt(need_b.get(0.03), nmax_b)} when observation noise is 1/30 of the state noise (KL "
            f"{kl.get(0.03, float('nan')):.2f} nats). For the same 5% accuracy the stochastic-volatility model needs "
            f"{fmt(need_c.get('SV'), nmax_c)} particles and the bimodal UNGM {fmt(need_c.get('UNGM'), nmax_c)}.")
    return {"text": text, "metrics": {"slope": slope, "rel_rmse_T200_N1000": float(a1000["rel_rmse"]),
                                      "loglik_sd_T200_N1000": float(a1000["loglik_sd"]), "T_ratio_needed": T_ratio}}


EXPERIMENT = Experiment(
    id="E1-particles", title="How many particles are necessary?",
    question="How does particle-filter accuracy scale with the number of particles, the series length and the "
             "informativeness of the observations?",
    data_class="synthetic", method="bootstrap PF vs exact Kalman filter (local level) and vs 200k-particle "
                                   "reference runs (stochastic volatility, UNGM); 25-40 replicate runs per setting",
    expectation="Mean error ~ N^-1/2; Var(log L^) ~ T/N; informative observations need many more particles.",
    run=run, tags=("smc", "monte-carlo-error", "kalman"))
