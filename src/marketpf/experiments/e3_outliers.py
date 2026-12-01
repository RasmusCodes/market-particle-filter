"""E3. How robust is the filter to outliers?

Truth: a latent log value x_t (random walk, sd 0.05 per step) seen through Gaussian noise (sd 0.05), into which
outliers are injected: isolated points of size k noise-sds (k = 0..50) at rate eps, or a *burst* of consecutive
bad values (a stale or broken feed: contradictory information that persists).

Filters compared on identical data:
    KF                   Kalman filter, Gaussian noise of the true clean variance
    PF-Gaussian          bootstrap PF with the same Gaussian likelihood (shows that the particle method alone
                         does not buy robustness: the *model* does)
    PF-Student-t(4)      heavy-tailed likelihood, same central scale
    PF-mixture           (1 - 5%) N(0, s^2) + 5% N(0, (10 s)^2): an explicit outlier model

Metrics: RMSE against the true state, the error in the five steps after an outlier, 90% interval coverage, the
share of steps with ESS below 1% of N (weight collapse) and the log predictive score on clean observations.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from marketpf.core.bootstrap import BootstrapFilter
from marketpf.core.kalman import kalman_filter
from marketpf.experiments.common import Context, Experiment
from marketpf.models.heavy_tailed import HeavyTailedLevel, contaminate

SX, SY = 0.05, 0.05


def filters():
    return {
        "PF-Gaussian": HeavyTailedLevel(SX, SY, "gaussian", m0=0.0, s0=0.2),
        "PF-Student-t(4)": HeavyTailedLevel(SX, SY, "student_t", nu=4.0, m0=0.0, s0=0.2),
        "PF-mixture": HeavyTailedLevel(SX, SY, "mixture", eps=0.05, k=10.0, m0=0.0, s0=0.2),
    }


def evaluate(x, y, mask, N, seed):
    out = []
    truth = HeavyTailedLevel(SX, SY, "gaussian", m0=0.0, s0=0.2)
    kf = kalman_filter(y, truth.linear_gaussian())
    after = np.zeros_like(mask)
    for i in np.flatnonzero(mask):
        after[i:i + 5] = True
    clean = ~mask

    def metrics(name, mean, lo, hi, ll_inc, ess=None):
        e = mean - x
        return {"filter": name, "rmse": float(np.sqrt(np.mean(e ** 2))),
                "rmse_after_outlier": float(np.sqrt(np.mean(e[after] ** 2))) if after.any() else np.nan,
                "max_abs_err": float(np.max(np.abs(e))), "coverage90": float(np.mean((x >= lo) & (x <= hi))),
                "logscore_clean": float(np.mean(ll_inc[clean])),
                "collapse_frac": float(np.mean(ess < 0.01 * N)) if ess is not None else np.nan}

    sd = kf.sd[:, 0]
    out.append(metrics("KF", kf.mean[:, 0], kf.mean[:, 0] - 1.645 * sd, kf.mean[:, 0] + 1.645 * sd, kf.loglik_inc))
    for name, model in filters().items():
        res = BootstrapFilter(model, N, seed=seed, quantiles=(0.05, 0.95)).run(y)
        out.append(metrics(name, res.mean[:, 0], res.quantiles[0.05][:, 0], res.quantiles[0.95][:, 0],
                           res.loglik_inc, res.ess))
    return out


def run(ctx: Context) -> dict:
    T, N = 300, 2000 if not ctx.quick else 800
    R = 6 if ctx.quick else 30
    rng = np.random.default_rng(ctx.seed)
    rows = []
    base = HeavyTailedLevel(SX, SY, "gaussian", m0=0.0, s0=0.2)
    sweeps = [("size", k, 0.02, "random") for k in [0, 3, 5, 10, 20, 50]] + \
             [("rate", 10, e, "random") for e in [0.0, 0.01, 0.05, 0.1, 0.2]] + \
             [("burst", 10, 0.05, "burst")]
    for sweep, k, eps, mode in sweeps:
        for r in range(R):
            x, y = base.simulate(T, rng)
            x = x[:, 0]
            if k == 0 or eps == 0:
                yc, mask = y.copy(), np.zeros(T, dtype=bool)
            else:
                yc, mask = contaminate(y, rng, rate=eps, size=k, scale=SY, mode=mode)
            for m in evaluate(x, yc, mask, N, seed=ctx.seed + r):
                rows.append({"sweep": sweep, "k": k, "eps": eps, "mode": mode, "rep": r, **m})
    df = ctx.table("runs", pd.DataFrame(rows))
    s = df.groupby(["sweep", "k", "eps", "filter"]).agg(
        rmse=("rmse", "median"), rmse_after=("rmse_after_outlier", "median"), max_err=("max_abs_err", "median"),
        coverage90=("coverage90", "mean"), logscore_clean=("logscore_clean", "mean"),
        collapse=("collapse_frac", "mean")).reset_index()
    ctx.table("summary", s)
    ctx.config = {"T": T, "N": N, "sigma_x": SX, "sigma_y": SY, "replicates": R}

    size = s[s["sweep"] == "size"].pivot(index="k", columns="filter", values="rmse")
    burst = s[s["sweep"] == "burst"].set_index("filter")
    clean_cost = size.loc[0, "PF-Student-t(4)"] / size.loc[0, "KF"] - 1
    k10 = size.loc[10]
    cov = s[(s["sweep"] == "size") & (s["k"] == 10)].set_index("filter")["coverage90"]
    coll = s[(s["sweep"] == "size") & (s["k"] == 50)].set_index("filter")["collapse"]
    ctx.summary = {"rmse_by_outlier_size": size.reset_index().to_dict("records"),
                   "coverage90_k10": cov.to_dict(), "cost_of_t_without_outliers": float(clean_cost),
                   "burst_rmse": burst["rmse"].to_dict(),
                   "collapse_k10": s[(s["sweep"] == "size") & (s["k"] == 10)].set_index("filter")["collapse"].to_dict()}
    ctx.web = {"summary": s.to_dict("records")}
    text = (f"Robustness comes from the likelihood, not from the particles. With 2% outliers of 10 noise-sds the "
            f"Kalman filter's RMSE is {k10['KF']:.4f} and the Gaussian particle filter's {k10['PF-Gaussian']:.4f}, "
            f"against {k10['PF-Student-t(4)']:.4f} for a Student-t likelihood and {k10['PF-mixture']:.4f} for an "
            f"explicit outlier mixture; at 50 sds the Gaussian filters' error is {size.loc[50, 'KF']:.4f} while the "
            f"heavy-tailed ones stay at {size.loc[50, 'PF-Student-t(4)']:.4f}. Where the Gaussian particle filter "
            f"beats the exact Gaussian (Kalman) answer, that is Monte Carlo failure, not robustness: its weights "
            f"collapse onto the few particles nearest the outlier (ESS below 1% of N on "
            f"{coll.get('PF-Gaussian', float('nan')):.1%} of steps at 50 sds, against "
            f"{coll.get('PF-Student-t(4)', float('nan')):.1%} for the Student-t filter), which happen to be less extreme "
            f"than the exact posterior. The Student-t model costs "
            f"{clean_cost:+.1%} RMSE when there are no outliers. A persistent contradictory burst is different: "
            f"every model eventually follows a feed that stays wrong (burst RMSE KF {burst.loc['KF', 'rmse']:.4f}, "
            f"Student-t {burst.loc['PF-Student-t(4)', 'rmse']:.4f}); heavy tails delay that, they cannot prevent it.")
    return {"text": text, "metrics": {"rmse_k10_kf": float(k10["KF"]), "rmse_k10_t": float(k10["PF-Student-t(4)"]),
                                      "rmse_k50_kf": float(size.loc[50, "KF"]),
                                      "rmse_k50_t": float(size.loc[50, "PF-Student-t(4)"]),
                                      "clean_cost_t": float(clean_cost)}}


EXPERIMENT = Experiment(
    id="E3-outliers", title="How robust is the filter to outliers?",
    question="What do isolated outliers and persistent contradictory observations do to Gaussian and heavy-tailed "
             "filters?", data_class="synthetic",
    method="local level with injected outliers (size 0-50 sds, rate 0-20%, bursts); KF vs Gaussian, Student-t and "
           "mixture particle filters; 30 datasets per setting",
    expectation="Gaussian filters (KF or PF) are dragged in proportion to the outlier; heavy tails bound the "
                "influence at a small cost on clean data; bursts are eventually believed.",
    run=run, tags=("robustness", "heavy-tails", "outliers"))
