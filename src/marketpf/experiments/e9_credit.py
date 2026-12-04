"""E9. Latent credit risk: Wolfspeed (ticker CREE until 2021, then WOLF) from 2018 to its 2025 Chapter 11.

A single-company case study with a known outcome (a prepackaged Chapter 11 at the end of June 2025; the
disclosure statement is an exhibit to the company's 8-K of 1 July 2025).  It is *not* an out-of-sample test of
default prediction: one firm, chosen because it failed.  What it shows is the method: a Merton model observed
through noisy equity values, filtered week by week, with asset volatility and trading noise estimated by the
particle filter's own likelihood (common random numbers, grid profile) on 2018-2021 only.

Inputs (point in time): weekly equity value = Compustat close x shares outstanding; default point
D = short-term debt + half of long-term debt (KMV convention) from each 10-Q/10-K at its report date (RDQ);
risk-free rate = Ken French daily RF, annualized and averaged per week; horizon tau = 1 year.

Outputs: the posterior of the one-year default probability PD_t = Phi(-DD_t) (median and 90% band), compared with
the textbook deterministic inversion (solve E_t = C(V_t) for V_t each week, no trading noise).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import optimize, special

from marketpf.apps.panel import PanelStore, step_of, weekly_grid
from marketpf.core.bootstrap import BootstrapFilter
from marketpf.data import store
from marketpf.data.open_sources import french_daily
from marketpf.data.pipeline import load_universe
from marketpf.experiments.common import Context, Experiment
from marketpf.models.credit import MertonCreditModel, merton_log_call

EST_END = "2021-12-31"
TAU = 1.0


OLD_ISSUE = "01"     # the pre-reorganization common stock; Compustat's current primary issue ('02') starts Oct 2025


def old_equity(gv: str, grid) -> pd.DataFrame:
    """Weekly close and shares of the old share class (cached WRDS pull of comp.secd for one gvkey/iid)."""
    from marketpf.data import wrds
    path = store.raw_dir("wrds") / f"secd_{gv}_{OLD_ISSUE}.parquet"
    if not path.exists():
        df = wrds.prices_daily(pd.DataFrame({"gvkey": [gv], "priusa": [OLD_ISSUE]}), "2017-01-01")
        store.save_frame(df, path, f"wrds:secd {gv}/{OLD_ISSUE}", "licensed")
    df = pd.read_parquet(path)
    df["datadate"] = pd.to_datetime(df["datadate"])
    close = (df["datadate"] + pd.Timedelta(hours=16)).dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    k = step_of(close, grid)
    wk = pd.DataFrame({"k": k, "prccd": df["prccd"].astype(float), "cshoc": df["cshoc"].astype(float)}).sort_values("k")
    last = wk[wk["k"] < len(grid)].groupby("k").last()
    out = pd.DataFrame(index=np.arange(len(grid)))
    out["close_unadj"] = last["prccd"]
    out["shares_out"] = last["cshoc"]
    return out


def build_inputs():
    u = load_universe()
    gv = next(r["gvkey"] for r in u["demand"] if r["ticker"] == "CREE")
    grid = weekly_grid("2018-01-05", "2026-11-27")
    ps = PanelStore("compustat")          # debt (dlcq, dlttq) comes from Compustat quarterly balance sheets
    px = old_equity(gv, grid)
    T = len(grid)

    def ffill(series):
        q = ps.quarterly(gv, series)
        out = np.full(T, np.nan)
        for k, v in zip(step_of(q["available_time"], grid), q["value"].values):
            if k < T:
                out[k:] = v
        return out
    dlc, dltt = np.nan_to_num(ffill("dlcq")), ffill("dlttq")
    D = dlc + 0.5 * np.nan_to_num(dltt)
    E = px["close_unadj"].values * px["shares_out"].values / 1e6       # $ millions, like Compustat debt
    fr = french_daily()
    rk = step_of(pd.Series(pd.to_datetime(fr["date"]) + pd.Timedelta(hours=21)).dt.tz_localize("UTC"), grid)
    rf = pd.Series(fr["rf"].values * 252).groupby(rk).mean().reindex(range(T)).ffill().values
    ok = np.isfinite(E) & (E > 0) & np.isfinite(D) & (D > 0)
    first, last = int(np.argmax(ok)), int(len(ok) - 1 - np.argmax(ok[::-1]))
    sl = slice(first, last + 1)
    times = grid.tz_convert("America/New_York").tz_localize(None)[sl]
    return {"gvkey": gv, "times": times, "E": E[sl], "D": D[sl], "r": np.nan_to_num(rf[sl], nan=0.02)}


def naive_inversion(E, D, r, sigma):
    """Deterministic Merton: solve log C(V) = log E for log V each week (bisection), return PD."""
    pd_ = np.full(E.size, np.nan)
    for i in range(E.size):
        f = lambda lv: merton_log_call(np.array([lv]), math.log(D[i]), r[i], TAU, sigma)[0] - math.log(E[i])
        lo, hi = math.log(E[i]) - 1e-9, math.log(E[i] + D[i] * math.exp(0)) + 2.0
        try:
            lv = optimize.brentq(f, lo, hi)
        except ValueError:
            continue
        dd = (lv - math.log(D[i]) + (0.05 - 0.5 * sigma ** 2) * TAU) / (sigma * math.sqrt(TAU))
        pd_[i] = special.ndtr(-dd)
    return pd_


def run(ctx: Context) -> dict:
    X = build_inputs()
    ctx.use_data("prices", store.obs_path("prices"), "WRDS Compustat secd", "licensed", "exchange_close")
    ctx.use_data("fundamentals", store.obs_path("fundamentals"), "WRDS Compustat fundq", "licensed", "compustat_rdq")
    ctx.use_data("french_rf", None, "Ken French data library (daily RF)", "open", "french_library")
    E, D, r, times = X["E"], X["D"], X["r"], X["times"]
    y = np.log(E)
    est = np.asarray(times <= pd.Timestamp(EST_END))
    v0 = float(np.log(E[0] + D[0]))
    N_est = 1000 if ctx.quick else 3000
    grid_s = [0.15, 0.25, 0.35, 0.5] if ctx.quick else [0.12, 0.16, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.75]
    grid_d = [0.01, 0.04] if ctx.quick else [0.005, 0.01, 0.02, 0.04, 0.08]
    prof = []
    for s in grid_s:
        for dlt in grid_d:
            m = MertonCreditModel(np.log(D[est]), r[est], mu=0.05, sigma_A=s, dt=1 / 52, tau=TAU, delta=dlt,
                                  v0_mean=v0, v0_sd=0.1)
            try:
                ll = BootstrapFilter(m, N_est, seed=ctx.seed, quantiles=None).run(y[est]).loglik
            except Exception:
                ll = -np.inf
            prof.append({"sigma_A": s, "delta": dlt, "loglik": ll})
    P = ctx.table("profile_likelihood", pd.DataFrame(prof))
    best = P.loc[P["loglik"].idxmax()]
    sA, dl = float(best["sigma_A"]), float(best["delta"])
    m = MertonCreditModel(np.log(D), r, mu=0.05, sigma_A=sA, dt=1 / 52, tau=TAU, delta=dl, v0_mean=v0, v0_sd=0.1)
    res = BootstrapFilter(m, 4000 if ctx.quick else 20000, seed=ctx.seed + 1, quantiles=(0.05, 0.5, 0.95),
                          functionals={"pd": lambda t, Xp, h: m.default_probability(t, Xp),
                                       "dd": lambda t, Xp, h: m.distance_to_default(t, Xp)}).run(y)
    pdq = res.functionals["pd"]["quantiles"]
    naive = naive_inversion(E, D, r, sA)
    path = pd.DataFrame({"week": times.strftime("%Y-%m-%d"), "equity_musd": E, "default_point_musd": D, "rf": r,
                         "pd_median": pdq[0.5], "pd_q05": pdq[0.05], "pd_q95": pdq[0.95],
                         "dd_median": res.functionals["dd"]["quantiles"][0.5], "pd_naive_inversion": naive,
                         "ess_frac": res.ess / res.meta["N"]})
    ctx.table("pd_path", path.drop(columns=["equity_musd", "default_point_musd"]))   # vendor levels not exported
    crosses = {}
    for th in (0.05, 0.2, 0.5):
        hit = np.flatnonzero(pdq[0.5] >= th)
        crosses[f"{th:.0%}"] = path["week"].iloc[hit[0]] if hit.size else None
    last = path.iloc[-1]
    ctx.config = {"est_end": EST_END, "tau": TAU, "sigma_A": sA, "delta": dl, "grid_sigma": grid_s, "grid_delta": grid_d}
    ctx.summary = {"sigma_A": sA, "delta": dl, "first_week_pd_median_above": crosses,
                   "last_week": last["week"], "last_pd_median": float(last["pd_median"]),
                   "pd_median_2021_end": float(path.loc[path["week"] <= "2021-12-31", "pd_median"].iloc[-1])}
    ctx.web = {"weeks": path["week"].tolist(), "pd_median": np.round(pdq[0.5], 5).tolist(),
               "pd_q05": np.round(pdq[0.05], 5).tolist(), "pd_q95": np.round(pdq[0.95], 5).tolist(),
               "pd_naive": [None if not np.isfinite(v) else round(float(v), 5) for v in naive],
               "profile": P.to_dict("records")}
    ctx.notes.append("Case study with a known outcome (one firm chosen because it failed): it illustrates the method "
                     "and is not evidence that the model predicts defaults. Risk-free rate from the French library; "
                     "default point = short-term + half of long-term debt (KMV). Asset volatility is held at its "
                     "2018-2021 estimate, when leverage was low; with rising leverage a constant sigma_A probably "
                     "overstates asset risk later, so the later PDs lean high.")
    if grid_s and sA == max(grid_s):
        ctx.notes.append(f"sigma_A sits at the top of the estimation grid ({sA}); the likelihood may peak higher.")
    at50 = path[path["week"] == crosses["50%"]].iloc[0] if crosses["50%"] else None
    band = (f" In that week the 90% posterior band was {at50['pd_q05']:.0%} to {at50['pd_q95']:.0%} and the "
            f"deterministic inversion gave {at50['pd_naive_inversion']:.0%}." if at50 is not None else "")
    text = (f"Asset volatility estimated from 2018-2021 equity values alone by the particle likelihood: "
            f"sigma_A = {sA:.2f} with trading noise {dl:.3f}. The filtered one-year default probability (posterior "
            f"median) was {ctx.summary['pd_median_2021_end']:.1%} at the end of 2021 and first exceeded 5% in the week "
            f"of {crosses['5%']}, 20% in {crosses['20%']} and 50% in {crosses['50%']}.{band} The last weekly value of the "
            f"old shares ({last['week']}) is {last['pd_median']:.0%}. The company filed a prepackaged Chapter 11 at the "
            f"end of June 2025. One firm chosen because it failed: an illustration of the method, not a test of "
            f"default prediction.")
    return {"text": text, "metrics": {"sigma_A": sA, "delta": dl, "pd_median_2021_end": ctx.summary["pd_median_2021_end"],
                                      "last_pd_median": float(last["pd_median"])}}


EXPERIMENT = Experiment(
    id="E9-credit", title="Latent credit risk: Wolfspeed before its 2025 Chapter 11",
    question="What does a Merton particle filter with trading noise say about a real issuer's default probability, "
             "week by week, as its equity collapses?", data_class="historical",
    method="weekly Compustat equity value and report-date debt 2018-2025; sigma_A and noise by profile particle "
           "likelihood on 2018-2021; 20,000-particle filter; one-year PD posterior vs deterministic inversion",
    expectation="Rising PD with wide uncertainty as equity becomes a deep out-of-the-money call; a case study only.",
    run=run, tags=("credit", "merton", "nonlinear", "real-data", "case-study"))
