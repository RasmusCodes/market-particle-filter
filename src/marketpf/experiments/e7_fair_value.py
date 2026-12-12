"""E7. Probabilistic fair value on real data: 53 US large caps (formed 2015-12-31) plus NVDA, NFLX and AAOI.

Fair value is unobservable, so the question "do multiple noisy observations improve fair-value estimates?" is asked
in its only testable form: do they improve what the model *predicts* about observable things?

Channels (all point in time, see apps/panel.py): weekly price (Compustat daily, split-adjusted), monthly I/B/E/S
median 12-month price target (STATPERS), sales and earnings anchors from first-reported SEC XBRL values at the
10-Q/10-K acceptance time.  The earlier run on Compustat's stored values at the report date (RDQ) is frozen in
results/experiments/E7-fairvalue/compustat_reference.json and compared in the table fundamentals_source_comparison.

Design
  * Parameters: pooled Gaussian maximum likelihood (exact Kalman likelihood) on 2008-2015 only, by Nelder-Mead
    with restarts until a restart gains less than one log-likelihood unit (see ``estimate``).
  * Filters: Kalman filter for every channel subset; particle filter with heavy-tailed mispricing, target and
    anchor errors for the full model.  Both run causally over each company's whole history.
  * Test 2019-01 .. 2026-11 (out of sample):
      1. price forecasts at 4, 13, 26 and 52 weeks from the posterior (fair value + decaying mispricing) versus a
         random walk with trailing volatility: CRPS, log score, 90% coverage, Diebold-Mariano on date-averaged
         losses (Newey-West, h-1 lags);
      2. channel value: the same scores for price-only, +targets, +anchors and all channels;
      3. the cross-sectional 'value gap' E[v] - p and the particle filter's P(price < value) against forward total
         returns: weekly rank IC with Newey-West t-statistics, quintile spread returns gross and after 40 bp per
         rebalance (both legs, both sides).
  * Showcase: posterior, credible intervals, P(price < value), scenario probabilities and channel sensitivity for
    NVDA, NFLX, AAOI and MSFT on the last date (2026-11-25 close).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy import stats

from marketpf.apps import fair_value as fv
from marketpf.apps.panel import PanelStore, active_range, build_company, fill_price_gaps, weekly_grid
from marketpf.core.diagnostics import crps_gaussian, diebold_mariano, holm_adjust
from marketpf.data import store
from marketpf.data.pipeline import load_universe
from marketpf.experiments.common import Context, Experiment

GRID_START, GRID_END = "2003-01-03", "2026-11-27"
FUND_SOURCE = "sec"      # first-reported XBRL fundamentals at filing acceptance; 'compustat' reproduces the earlier run
REFERENCE = store.REPO / "results" / "experiments" / "E7-fairvalue" / "compustat_reference.json"
TRAIN = ("2008-01-01", "2015-12-31")
TEST_START = "2019-01-01"
HORIZONS = (4, 13, 26, 52)
ALL = ("price", "target", "sales", "earnings")
VARIANTS = {"price only": (("price",), {}), "price + targets": (("price", "target"), {}),
            "price + anchors": (("price", "sales", "earnings"), {}), "all channels": (ALL, {}),
            "all channels, anchor errors assumed white": (ALL, {"persistent_anchor_error": False})}
SHOWCASE = ["NVDA", "NFLX", "AAOI", "MSFT"]


def heavy(p: fv.FairValueParams) -> fv.FairValueParams:
    """The particle filter's model: same scales, Student-t mispricing (5), target (5) and anchor (4) errors."""
    return replace(p, price_family="student_t", nu_m=5.0, target_family="student_t", anchor_family="student_t",
                   nu_anchor=4.0)


def slice_company(c, lo, hi):
    lp = fill_price_gaps(c["px"]["log_price"].values[lo:hi + 1])
    return lp, c["log_target"][lo:hi + 1], {k: v[lo:hi + 1] for k, v in c["anchors"].items()}


def predictive(mu_v, var_v, lp, p: fv.FairValueParams, h: int):
    """Gaussian h-week predictive of log price from the posterior of v (mean mu_v, var var_v) and the price lp."""
    a = p.phi ** h
    mean = (1 - a) * mu_v + a * lp + p.g * h
    var = (1 - a) ** 2 * var_v + h * p.sigma_v ** 2 + p.sigma_m ** 2 * (1 - a * a) / (1 - p.phi ** 2)
    return mean, var


MAXITER, RESTART_ITER, MAX_RESTARTS, GAIN_TOL = 900, 600, 6, 1.0
WORKERS = max(1, min(8, (os.cpu_count() or 2) - 2))


def _load_or_fit(path, run):
    if path.exists():
        c = json.loads(path.read_text(encoding="utf-8"))
        return fv.FairValueParams(**c["params"]), {**c["info"], "cached": True}
    fitted, info = run()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"params": fitted.to_dict(), "info": info}), encoding="utf-8")
    return fitted, {**info, "cached": False}


def estimate(series, base: fv.FairValueParams, fund_source: str, quick: bool) -> tuple[fv.FairValueParams, dict]:
    """Pooled Gaussian maximum likelihood on the training window.

    One Nelder-Mead pass from the default start (900 iterations), then restarts of the simplex from the best point
    (600 iterations each) until a restart gains less than GAIN_TOL log-likelihood units.  A single pass stops short
    on this 13-parameter surface: on the SEC training data a restart still gained 134 units and moved the
    mispricing half-life from 10 to 9 weeks.  Every pass is deterministic and cached under a key built from the
    training data, the settings and the previous pass, so a re-run with unchanged inputs reuses the frozen estimate."""
    h = hashlib.sha256()
    for lp, lt, an in series:
        for a in (lp, lt, an["sales"], an["earnings"]):
            h.update(np.nan_to_num(np.asarray(a, float), nan=-999.0).tobytes())
    maxiter = 150 if quick else MAXITER
    meta = {"base": base.to_dict(), "maxiter": maxiter}
    if fund_source != "compustat":            # the Compustat run's key predates this field; keep it reproducible
        meta["fund_source"] = fund_source
    h.update(json.dumps(meta, sort_keys=True).encode())
    key = h.hexdigest()[:20]
    cache = store.data_dir() / "cache"
    fitted, info0 = _load_or_fit(cache / f"e7_mle_{key}.json",
                                 lambda: fv.fit_gaussian_mle(series, base, maxiter, workers=WORKERS))
    passes = [{"pass": 0, "start": "default", "loglik": info0["loglik"], "iterations": info0["iterations"],
               "half_life_weeks": fitted.half_life_weeks(), "cache_key": key, "cached": info0["cached"]}]
    gain = float("inf")
    if not quick:
        for i in range(1, MAX_RESTARTS + 1):
            key = hashlib.sha256(f"{key}:restart:{RESTART_ITER}".encode()).hexdigest()[:20]
            start = fitted
            fitted, inf = _load_or_fit(cache / f"e7_mle_{key}.json",
                                       lambda: fv.fit_gaussian_mle(series, start, RESTART_ITER, workers=WORKERS))
            gain = inf["loglik"] - passes[-1]["loglik"]
            passes.append({"pass": i, "start": "previous pass", "loglik": inf["loglik"], "iterations": inf["iterations"],
                           "half_life_weeks": fitted.half_life_weeks(), "cache_key": key, "cached": inf["cached"]})
            if gain < GAIN_TOL:
                break
    info = {"loglik": passes[-1]["loglik"], "iterations": int(sum(p["iterations"] for p in passes)),
            "passes": passes, "converged": bool(gain < GAIN_TOL),
            "convergence_rule": f"a restart of the simplex gains less than {GAIN_TOL} log-likelihood unit",
            "n_series": info0.get("n_series"), "cache_key": key}
    return fitted, info


def compare_text(psens: pd.DataFrame, tr: dict, rw13: float) -> str:
    """The data-versus-estimate paragraph of the answer, every clause decided by the parameter_sensitivity table."""
    si = psens.set_index(["fundamentals", "parameters", "variant", "h"])
    cell = lambda dn, pn, v="all channels": si.loc[(dn, pn, v, 13)]
    # "improve" / "worsen" need the Holm-adjusted p-value (within the data x parameter combination) below 5%
    sgn = lambda r: int(r["crps_diff_vs_price_only"] < 0 and r["p_value_holm"] < 0.05) - \
        int(r["crps_diff_vs_price_only"] > 0 and r["p_value_holm"] < 0.05)
    verb = lambda r: {1: "improve", -1: "worsen", 0: "do not significantly change"}[sgn(r)]
    S, C = "SEC first reported", "Compustat stored"
    SF, CF, P1 = "fit on SEC data", "fit on Compustat data", "single-pass Compustat fit (published 2026-12-01)"
    ss, sc, cs, cc, cp = cell(S, SF), cell(S, CF), cell(C, SF), cell(C, CF), cell(C, P1)
    hl_s, hl_c, hl_1 = tr["fit_passes"][-1]["half_life_weeks"], tr["half_life_weeks_compustat_fit"], \
        tr["half_life_weeks_single_pass_compustat_fit"]
    pc = tr["fit_passes_compustat"]
    gain_c = pc[-1]["loglik"] - pc[0]["loglik"]
    out = (f"The earlier published run (Compustat's stored values, one 900-iteration Nelder-Mead pass, half-life "
           f"{hl_1:.0f} weeks) found that the channels {verb(cp)} the 13-week forecasts (DM t {cp['dm_t']:+.1f}). ")
    if sgn(cp) != sgn(cc):
        out += (f"That does not survive running the optimization to convergence: on the same Compustat data the fit "
                f"moves to a half-life of {hl_c:.0f} weeks (log-likelihood {gain_c:+.0f}) and the channels then "
                f"{verb(cc)} the forecasts (DM t {cc['dm_t']:+.1f}). ")
    else:
        out += (f"Run to convergence on the same data (half-life {hl_c:.0f} weeks, log-likelihood {gain_c:+.0f}), "
                f"the channels still {verb(cc)} the forecasts (DM t {cc['dm_t']:+.1f}). ")
    data_matters = sgn(ss) != sgn(cs) or sgn(sc) != sgn(cc)
    fit_matters = sgn(ss) != sgn(sc) or sgn(cs) != sgn(cc)
    if not data_matters:
        out += (f"Holding the converged parameters fixed, first prints and stored values give the same answer (DM t "
                f"{ss['dm_t']:+.1f} vs {cs['dm_t']:+.1f} with the SEC fit, {sc['dm_t']:+.1f} vs {cc['dm_t']:+.1f} with "
                f"the Compustat fit)")
        out += (f"; what differs is the estimate: XBRL filing began in 2009-2011, so the 2008-2015 window holds "
                f"{tr['anchors_in_training_window']:,} first-print anchor observations against "
                f"{tr['anchors_in_training_window_compustat']:,}, and the fits settle on half-lives of {hl_s:.0f} and "
                f"{hl_c:.0f} weeks. " if fit_matters else ". ")
    else:
        out += ("Holding the parameters fixed does not remove the difference between first prints and stored "
                "values, so it comes at least partly from the fundamentals' values (table parameter_sensitivity). ")
    # one channel at a time, each fit on its own data
    t_f, a_f = cell(S, SF, "price + targets"), cell(S, SF, "price + anchors")
    t_c, a_c = cell(C, CF, "price + targets"), cell(C, CF, "price + anchors")
    out += (f"One channel at a time: with the SEC fit, targets {verb(t_f)} the 13-week forecasts (DM t "
            f"{t_f['dm_t']:+.1f}) and anchors {verb(a_f)} them (t {a_f['dm_t']:+.1f}); with the Compustat fit, targets "
            f"{verb(t_c)} them (t {t_c['dm_t']:+.1f}, against {cc['dm_t']:+.1f} for both channels) and anchors "
            f"{verb(a_c)} them (t {a_c['dm_t']:+.1f}). ")
    none_beat_rw = bool((psens.loc[psens["h"] == 13, "crps"] > rw13).all())
    if none_beat_rw:
        out += ("Under every combination of data and parameters, every variant's 13-week CRPS is above the random "
                "walk's.")
    return out


def anchor_count(series) -> int:
    """Number of sales and earnings anchor observations in a list of (log price, log target, anchors) slices."""
    return int(sum(np.isfinite(an["sales"]).sum() + np.isfinite(an["earnings"]).sum() for _, _, an in series))


def kalman_crps(comps: dict, p: fv.FairValueParams, test0: int, variants, horizons) -> pd.DataFrame:
    """Out-of-sample CRPS of the Kalman variants for one data set and one parameter set (same design as section 3)."""
    rows = []
    for tk, c in comps.items():
        lo, hi = c["lo"], c["hi"]
        lp, lt, an = slice_company(c, lo, hi)
        lpx = fill_price_gaps(c["px"]["log_price"].values)
        steps = np.arange(lo, hi + 1)
        for vname in variants:
            ch, kw = VARIANTS[vname]
            k = fv.run_kalman(lp, p, lt, an, ch, **kw)
            mu, var = k.mean[:, 0], k.cov[:, 0, 0]
            for h in horizons:
                for i, t in enumerate(steps):
                    if t < test0 or t + h > hi or not np.isfinite(lpx[t + h]):
                        continue
                    m, v = predictive(mu[i], var[i], lpx[t], p, h)
                    rows.append((tk, vname, h, int(t), lpx[t + h], m, math.sqrt(v)))
    F = pd.DataFrame(rows, columns=["ticker", "variant", "h", "t", "y", "mean", "sd"])
    F["crps"] = crps_gaussian(F["mean"], F["sd"], F["y"])
    return F


def nw_tstat(x: np.ndarray, lags: int) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 10:
        return float("nan")
    m = x.mean()
    g0 = np.mean((x - m) ** 2)
    lrv = g0 + sum(2 * (1 - k / (lags + 1)) * np.mean((x[k:] - m) * (x[:-k] - m)) for k in range(1, lags + 1))
    return float(m / math.sqrt(lrv / n)) if lrv > 0 else float("nan")


def run(ctx: Context) -> dict:
    u = load_universe()
    firms = pd.DataFrame(u["fair_value"])
    if ctx.quick:
        firms = firms[firms["ticker"].isin(SHOWCASE + ["AAPL", "XOM", "JPM", "JNJ", "PG", "KO", "WMT", "INTC"])]
    grid = weekly_grid(GRID_START, GRID_END)
    ps = PanelStore(FUND_SOURCE)
    ctx.use_data("prices", store.obs_path("prices"), "WRDS Compustat secd", "licensed", "exchange_close")
    ctx.use_data("analyst_targets", store.obs_path("analyst_targets"), "WRDS I/B/E/S ptgsumu", "licensed", "ibes_statpers")
    if FUND_SOURCE == "sec":
        ctx.use_data("fundamentals_sec", store.obs_path("fundamentals_sec"), "SEC EDGAR XBRL companyfacts (first reported)",
                     "open", "sec_acceptance")
    else:
        ctx.use_data("fundamentals", store.obs_path("fundamentals"), "WRDS Compustat fundq", "licensed", "compustat_rdq")
    comps = {}
    for r in firms.itertuples():
        c = build_company(ps, r.gvkey, grid)
        lo, hi = active_range(c["px"])
        if hi - lo < 156:
            ctx.notes.append(f"{r.ticker}: fewer than 156 weekly prices, skipped")
            continue
        c.update(ticker=r.ticker, lo=lo, hi=hi, panel=bool(r.panel))
        comps[r.ticker] = c
    times = grid.tz_convert("America/New_York").tz_localize(None)
    tr_lo, tr_hi = np.searchsorted(times, pd.Timestamp(TRAIN[0])), np.searchsorted(times, pd.Timestamp(TRAIN[1]), "right") - 1
    test0 = int(np.searchsorted(times, pd.Timestamp(TEST_START)))

    # ---------------------------------------------------------------- 1. pooled MLE on the training window
    series, rets = [], []
    for c in comps.values():
        lo, hi = max(c["lo"], tr_lo), min(c["hi"], tr_hi)
        if hi - lo >= 156:
            s = slice_company(c, lo, hi)
            series.append(s)
            rets.append(np.diff(s[0]))
    g = float(np.mean(np.concatenate(rets)))
    base = fv.FairValueParams(g=g)
    fitted, info = estimate(series, base, FUND_SOURCE, ctx.quick)
    ctx.notes.append("Estimation passes (log-likelihood, half-life in weeks): " + "; ".join(
        f"pass {p['pass']} {p['loglik']:.1f}, {p['half_life_weeks']:.1f}" + (" (cached)" if p["cached"] else "")
        for p in info["passes"]) + (". Converged: " + info["convergence_rule"] + "." if info["converged"] else "."))
    ctx.notes.append("Model revision recorded before the full run: the development run (quick mode, 11 companies) "
                     "had no persistent anchor-error state; its fit set the sales-anchor noise to 2.4% and its 52-week "
                     "intervals covered 78%. Following E5 (persistent errors treated as white noise -> overconfidence), "
                     "a common AR(1) anchor error was added; the old specification is still reported as the variant "
                     "'all channels, anchor errors assumed white'.")
    ctx.config = {"train": TRAIN, "test_start": TEST_START, "companies": len(comps), "fit": info,
                  "params": fitted.to_dict(), "half_life_weeks": fitted.half_life_weeks(), "fund_source": FUND_SOURCE}
    ctx.table("parameters", pd.DataFrame([{"param": k, "value": v} for k, v in fitted.to_dict().items()
                                          if not isinstance(v, dict)] +
                                         [{"param": f"anchor_scale:{k}", "value": v} for k, v in fitted.anchor_scale.items()] +
                                         [{"param": f"anchor_bias:{k}", "value": v} for k, v in fitted.anchor_bias.items()]))

    # ---------------------------------------------------------------- 2. filters over each company's history
    post = {}          # (ticker, variant) -> (abs step index array, mean v, var v)
    pfres = {}
    hp = heavy(fitted)
    for tk, c in comps.items():
        lo, hi = c["lo"], c["hi"]
        lp, lt, an = slice_company(c, lo, hi)
        steps = np.arange(lo, hi + 1)
        for vname, (ch, kw) in VARIANTS.items():
            k = fv.run_kalman(lp, fitted, lt, an, ch, **kw)
            post[(tk, vname)] = (steps, k.mean[:, 0], k.cov[:, 0, 0])
        res = fv.run_filter(lp, hp, lt, an, N=1500 if ctx.quick else 4000, seed=ctx.seed,
                            quantiles=(0.05, 0.5, 0.95))
        pfres[tk] = res
        post[(tk, "all channels (PF, heavy tails)")] = (steps, res.mean[:, 0], res.var[:, 0])

    # ---------------------------------------------------------------- 3. out-of-sample price forecasts
    rows = []
    for (tk, vname), (steps, mu, var) in post.items():
        c = comps[tk]
        lpx = fill_price_gaps(c["px"]["log_price"].values)
        dr = np.diff(lpx, prepend=np.nan)
        for h in HORIZONS:
            for i, t in enumerate(steps):
                if t < test0 or t + h > c["hi"] or not np.isfinite(lpx[t + h]):
                    continue
                m, v = predictive(mu[i], var[i], lpx[t], fitted, h)
                y = lpx[t + h]
                rows.append({"ticker": tk, "variant": vname, "h": h, "t": int(t), "y": y, "mean": m, "sd": math.sqrt(v)})
                if vname == "price only":                      # benchmark once per (ticker, t, h)
                    hist = dr[max(1, t - 51):t + 1]
                    s = np.nanstd(hist) if np.isfinite(hist).sum() > 20 else fitted.sigma_v
                    rows.append({"ticker": tk, "variant": "random walk", "h": h, "t": int(t), "y": y,
                                 "mean": lpx[t] + g * h, "sd": float(s * math.sqrt(h))})
    F = pd.DataFrame(rows)
    F["crps"] = crps_gaussian(F["mean"], F["sd"], F["y"])
    F["logscore"] = stats.norm.logpdf(F["y"], F["mean"], F["sd"])
    F["covered90"] = (np.abs(F["y"] - F["mean"]) <= 1.645 * F["sd"]).astype(float)
    F["sq_err"] = (F["y"] - F["mean"]) ** 2
    summ = F.groupby(["variant", "h"]).agg(n=("crps", "size"), crps=("crps", "mean"), logscore=("logscore", "mean"),
                                           coverage90=("covered90", "mean"), rmse=("sq_err", lambda s: math.sqrt(s.mean()))).reset_index()
    dms = []
    for h in HORIZONS:
        b = F[(F["variant"] == "random walk") & (F["h"] == h)].set_index(["ticker", "t"])["crps"]
        for vname in list(VARIANTS) + ["all channels (PF, heavy tails)"]:
            a = F[(F["variant"] == vname) & (F["h"] == h)].set_index(["ticker", "t"])["crps"]
            j = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
            d = (j["a"] - j["b"]).groupby(level="t").mean().sort_index()
            dm = diebold_mariano(d.values, np.zeros(len(d)), h=h)
            dms.append({"variant": vname, "h": h, "crps_diff_vs_rw": dm.get("mean_diff"), "dm_t": dm.get("dm_stat"),
                        "p_value": dm.get("p_value"), "n_dates": dm.get("n")})
    summ = summ.merge(pd.DataFrame(dms), on=["variant", "h"], how="left")
    summ["p_value_holm"] = holm_adjust(summ["p_value"].to_numpy(dtype=float))   # over every variant x horizon vs the RW
    ctx.table("forecast_scores", summ)
    # does adding channels improve the model's own forecasts?  every variant against price only, same DM design
    vs = []
    for h in HORIZONS:
        b = F[(F["variant"] == "price only") & (F["h"] == h)].set_index(["ticker", "t"])["crps"]
        for vname in [v for v in list(VARIANTS) + ["all channels (PF, heavy tails)", "random walk"] if v != "price only"]:
            a = F[(F["variant"] == vname) & (F["h"] == h)].set_index(["ticker", "t"])["crps"]
            j = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
            d = (j["a"] - j["b"]).groupby(level="t").mean().sort_index()
            dm = diebold_mariano(d.values, np.zeros(len(d)), h=h)
            vs.append({"variant": vname, "h": h, "crps_diff_vs_price_only": dm.get("mean_diff"),
                       "dm_t": dm.get("dm_stat"), "p_value": dm.get("p_value")})
    VS = pd.DataFrame(vs)
    VS["p_value_holm"] = holm_adjust(VS["p_value"].to_numpy(dtype=float))     # over every variant x horizon
    VS = ctx.table("variants_vs_price_only", VS)
    fpath = store.data_dir() / "derived" / "e7_forecasts.parquet"     # row level, licensed prices: local only
    fpath.parent.mkdir(parents=True, exist_ok=True)
    F.to_parquet(fpath, index=False)

    # ---------------------------------------------------------------- 3b. the data or the estimate?
    # Same Kalman evaluation for {SEC first prints, Compustat stored values} x {parameters fitted on SEC data,
    # fitted on Compustat data, and the single-pass Compustat fit of the earlier published run}: separates the effect
    # of the fundamentals' values in the test window from the effect of the 2008-2015 estimate.
    psens, train_info = None, {"anchors_in_training_window": anchor_count(series),
                               "fit_passes": info["passes"]}
    PSETS = ("fit on SEC data", "fit on Compustat data", "single-pass Compustat fit (published 2026-12-01)")
    if FUND_SOURCE == "sec" and REFERENCE.exists() and not ctx.quick:
        ref0 = json.loads(REFERENCE.read_text(encoding="utf-8"))
        ref_params = fv.FairValueParams(**ref0["config"]["params"])
        ps_c = PanelStore("compustat")
        ctx.use_data("fundamentals", store.obs_path("fundamentals"), "WRDS Compustat fundq (comparison only)",
                     "licensed", "compustat_rdq")
        comps_c = {}
        for tk, c in comps.items():
            cc = build_company(ps_c, c["gvkey"], grid)
            cc.update(ticker=tk, lo=c["lo"], hi=c["hi"])
            comps_c[tk] = cc
        series_c = [slice_company(c, max(c["lo"], tr_lo), min(c["hi"], tr_hi)) for c in comps_c.values()
                    if min(c["hi"], tr_hi) - max(c["lo"], tr_lo) >= 156]
        fitted_c, info_c = estimate(series_c, base, "compustat", ctx.quick)
        train_info.update(anchors_in_training_window_compustat=anchor_count(series_c),
                          half_life_weeks_compustat_fit=fitted_c.half_life_weeks(),
                          half_life_weeks_single_pass_compustat_fit=ref_params.half_life_weeks(),
                          fit_passes_compustat=info_c["passes"], converged_compustat=info_c["converged"],
                          loglik_sec_data={"fit on SEC data": fv.pooled_loglik(series, fitted),
                                           "fit on Compustat data": fv.pooled_loglik(series, fitted_c)},
                          loglik_compustat_data={"fit on SEC data": fv.pooled_loglik(series_c, fitted),
                                                 "fit on Compustat data": fv.pooled_loglik(series_c, fitted_c)})
        ctx.config["params_compustat_fit"] = fitted_c.to_dict()
        sv = ["price only", "price + targets", "price + anchors", "all channels"]
        srows = []
        for dname, cs in [("SEC first reported", comps), ("Compustat stored", comps_c)]:
            for pname, p in zip(PSETS, (fitted, fitted_c, ref_params)):
                Fd = kalman_crps(cs, p, test0, sv, (13, 52))
                for h in (13, 52):
                    b = Fd[(Fd["variant"] == "price only") & (Fd["h"] == h)].set_index(["ticker", "t"])["crps"]
                    for vname in sv:
                        a = Fd[(Fd["variant"] == vname) & (Fd["h"] == h)].set_index(["ticker", "t"])["crps"]
                        j = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
                        d = (j["a"] - j["b"]).groupby(level="t").mean().sort_index()
                        dm = diebold_mariano(d.values, np.zeros(len(d)), h=h) if vname != "price only" else {}
                        srows.append({"fundamentals": dname, "parameters": pname, "variant": vname, "h": h,
                                      "crps": float(a.mean()), "crps_diff_vs_price_only": dm.get("mean_diff", 0.0),
                                      "dm_t": dm.get("dm_stat"), "p_value": dm.get("p_value")})
        S6 = pd.DataFrame(srows)
        # Holm within each data x parameter combination: its 3 variants x 2 horizons share one price-only baseline
        S6["p_value_holm"] = np.nan
        for _, ix in S6[S6["p_value"].notna()].groupby(["fundamentals", "parameters"]).groups.items():
            S6.loc[ix, "p_value_holm"] = holm_adjust(S6.loc[ix, "p_value"].to_numpy(dtype=float))
        psens = ctx.table("parameter_sensitivity", S6)
    ctx.config["training"] = train_info

    # ---------------------------------------------------------------- 4. cross-sectional value gap vs returns
    ic_rows, spread_rows = [], []
    T = len(grid)
    min_cs = min(20, max(8, len(comps) // 2))          # companies needed for a cross-sectional rank IC that week
    for signal in ["gap (Kalman, all channels)", "P(price < value) (PF)"]:
        mat = np.full((T, len(comps)), np.nan)
        for j, (tk, c) in enumerate(comps.items()):
            if signal.startswith("gap"):
                steps, mu, _ = post[(tk, "all channels")]
                lpx = fill_price_gaps(c["px"]["log_price"].values)
                mat[steps, j] = mu - lpx[steps]
            else:
                res = pfres[tk]
                steps = np.arange(c["lo"], c["hi"] + 1)
                mat[steps, j] = res.functionals["p_price_below_value"]["mean"]
        ltr = np.column_stack([fill_price_gaps(c["px"]["log_tr"].values) for c in comps.values()])
        for h in (4, 13, 52):
            fwd = np.full_like(ltr, np.nan)
            fwd[:-h] = ltr[h:] - ltr[:-h]
            ics = []
            for t in range(test0, T - h):
                ok = np.isfinite(mat[t]) & np.isfinite(fwd[t])
                if ok.sum() >= min_cs:
                    ics.append(stats.spearmanr(mat[t, ok], fwd[t, ok]).statistic)
            ics = np.array(ics)
            ic_rows.append({"signal": signal, "h": h, "n_weeks": int(ics.size), "mean_ic": float(np.nanmean(ics)),
                            "nw_t": nw_tstat(ics, h - 1), "share_positive": float(np.mean(ics > 0))})
            if h == 4:
                sp = []
                for t in range(test0, T - h, h):
                    ok = np.isfinite(mat[t]) & np.isfinite(fwd[t])
                    if ok.sum() < min_cs:
                        continue
                    q = pd.qcut(mat[t, ok], 5, labels=False, duplicates="drop")
                    r = np.expm1(fwd[t, ok])
                    sp.append(r[q == q.max()].mean() - r[q == 0].mean())
                sp = np.array(sp)
                spread_rows.append({"signal": signal, "rebalances": int(sp.size), "gross_mean_4w": float(sp.mean()),
                                    "net_mean_4w": float(sp.mean() - 0.004), "t_gross": nw_tstat(sp, 0),
                                    "annualized_net": float((1 + sp.mean() - 0.004) ** 13 - 1)})
    ctx.table("value_gap_ic", pd.DataFrame(ic_rows))
    ctx.table("value_gap_spread", pd.DataFrame(spread_rows))

    # ---------------------------------------------------------------- 5. showcase posteriors
    show = {}
    for tk in SHOWCASE:
        if tk not in comps:
            continue
        c = comps[tk]
        lp, lt, an = slice_company(c, c["lo"], c["hi"])
        N = 4000 if ctx.quick else 20000
        res = fv.run_filter(lp, hp, lt, an, N=N, seed=ctx.seed + 1, quantiles=(0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975))
        summary = fv.posterior_summary(res, lp)
        scen = fv.scenario_probabilities(res, hp, lp[-1], seed=ctx.seed)
        sens = fv.channel_sensitivity(lp, hp, lt, an, N=3000 if ctx.quick else 8000, seed=ctx.seed + 2)
        steps = np.arange(c["lo"], c["hi"] + 1)
        keep = times[steps] >= pd.Timestamp("2016-01-01")
        W = res.final_weights
        hist_v, edges = np.histogram(res.final_particles[:, 0] - lp[-1], bins=60, weights=W)
        show[tk] = {
            "as_of": str(times[c["hi"]].date()), "summary": summary, "scenarios": scen, "sensitivity": sens,
            "dates": [str(d.date()) for d in times[steps][keep]], "log_price": np.round(lp[keep], 5).tolist(),
            "fv_q": {str(q): np.round(res.quantiles[q][keep, 0], 5).tolist() for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
            "p_below": np.round(res.functionals["p_price_below_value"]["mean"][keep], 4).tolist(),
            "ess_frac": np.round(res.ess[keep] / N, 4).tolist(),
            "anchor_obs": {k: [None if not np.isfinite(x) else round(float(x - lpv), 4) for x, lpv in zip(v[keep], lp[keep])]
                           for k, v in an.items()},
            "target_observed": [bool(np.isfinite(x)) for x in lt[keep]],
            "posterior_gap_hist": {"edges": np.round(edges, 4).tolist(), "weights": np.round(hist_v, 6).tolist()},
        }
        ctx.table(f"showcase_{tk}_sensitivity", pd.DataFrame(sens))
    ctx.web = {"showcase": show}

    fs = summ.set_index(["variant", "h"])
    def g_(v, h, col):
        try:
            return float(fs.loc[(v, h), col])
        except KeyError:
            return float("nan")
    ic = pd.DataFrame(ic_rows).set_index(["signal", "h"])
    vsi = VS.set_index(["variant", "h"])
    # the same experiment on Compustat fundamentals (stored values at the report date), frozen before this run
    comp_txt, compare_rows = "", None
    if FUND_SOURCE == "sec" and REFERENCE.exists() and not ctx.quick:      # same 53 companies only in a full run
        ref = json.loads(REFERENCE.read_text(encoding="utf-8"))
        rs = pd.DataFrame(ref["summary"]["forecast_scores"]).set_index(["variant", "h"])
        ric = pd.DataFrame(ref["summary"]["ic"]).set_index(["signal", "h"])
        rows_c = []
        for v, hh in [("price only", 13), ("all channels", 13), ("random walk", 13), ("all channels", 52)]:
            rows_c.append({"metric": f"CRPS, {v}, {hh} weeks", "sec_first_reported": g_(v, hh, "crps"),
                           "compustat_reference": float(rs.loc[(v, hh), "crps"]) if (v, hh) in rs.index else None})
        rows_c.append({"metric": "90% coverage, all channels, 52 weeks", "sec_first_reported": g_("all channels", 52, "coverage90"),
                       "compustat_reference": float(rs.loc[("all channels", 52), "coverage90"])})
        rows_c.append({"metric": "rank IC of the value gap, 13 weeks",
                       "sec_first_reported": float(ic.loc[("gap (Kalman, all channels)", 13), "mean_ic"]),
                       "compustat_reference": float(ric.loc[("gap (Kalman, all channels)", 13), "mean_ic"])})
        rows_c.append({"metric": "mispricing half-life, weeks", "sec_first_reported": fitted.half_life_weeks(),
                       "compustat_reference": float(ref["config"]["half_life_weeks"])})
        cmp_df = ctx.table("fundamentals_source_comparison", pd.DataFrame(rows_c))
        compare_rows = cmp_df.to_dict("records")
        c13 = cmp_df.iloc[1]
        ref_rw_better = (rs.loc[("all channels", 13), "crps_diff_vs_rw"] > 0) and (rs.loc[("all channels", 13), "p_value"] < 0.05)
        now_rw_better = (g_("all channels", 13, "crps_diff_vs_rw") > 0) and (g_("all channels", 13, "p_value") < 0.05)
        ref_ic_sig = abs(float(ric.loc[("gap (Kalman, all channels)", 13), "nw_t"])) >= 2
        now_ic_sig = abs(float(ic.loc[("gap (Kalman, all channels)", 13), "nw_t"])) >= 2
        rvs = pd.DataFrame(ref["summary"]["variants_vs_price_only"]).set_index(["variant", "h"]).loc[("all channels", 13)]
        ref_ch_better = (rvs["crps_diff_vs_price_only"] < 0) and (rvs["p_value"] < 0.05)
        now_ch_better = (vsi.loc[("all channels", 13), "crps_diff_vs_price_only"] < 0) and (vsi.loc[("all channels", 13), "p_value"] < 0.05)
        same = (ref_rw_better == now_rw_better) and (ref_ic_sig == now_ic_sig) and (ref_ch_better == now_ch_better)
        comp_txt = (f" With Compustat's stored fundamentals at the report date instead (run {ref['run_id']}), the "
                    f"all-channel 13-week CRPS was {c13['compustat_reference']:.4f} against {c13['sec_first_reported']:.4f} "
                    f"with first-reported values (which arrive with the 10-Q/10-K, often after the earnings release): "
                    + ("the conclusions are the same." if same else "the conclusions differ; see the comparison table."))
        if psens is not None:
            comp_txt = " " + compare_text(psens, train_info, g_("random walk", 13, "crps"))
    beats_rw = [v for v in list(VARIANTS) if g_(v, 13, "crps_diff_vs_rw") < 0 and g_(v, 13, "p_value_holm") < 0.05]
    sp = pd.DataFrame(spread_rows).set_index("signal")
    ctx.summary = {"forecast_scores": summ.to_dict("records"), "variants_vs_price_only": VS.to_dict("records"), "ic": ic_rows,
                   "spread": spread_rows, "half_life_weeks": fitted.half_life_weeks(),
                   "showcase": {k: v["summary"] for k, v in show.items()}}
    # every qualitative statement below is decided by the numbers of this run; "better" / "worse" need the
    # Holm-adjusted p-value (all variant x horizon comparisons with the same baseline) to be below 5%
    vsi = VS.set_index(["variant", "h"])
    n_vs = int(VS["p_value"].notna().sum())
    sig = lambda d, p: (d < 0 and p < 0.05, d > 0 and p < 0.05)          # (significantly better, significantly worse)
    a13 = vsi.loc[("all channels", 13)]
    better13, worse13 = sig(a13["crps_diff_vs_price_only"], a13["p_value_holm"])
    wv = vsi.loc[("all channels, anchor errors assumed white", 13)]
    white_better, _ = sig(wv["crps_diff_vs_price_only"], wv["p_value_holm"])
    pf13 = vsi.loc[("all channels (PF, heavy tails)", 13)]
    pf_better, pf_worse = sig(pf13["crps_diff_vs_price_only"], pf13["p_value_holm"])
    verb = ("improves" if better13 else "worsens" if worse13 else "does not significantly change")
    nominal = (f"nominally {'better' if a13['crps_diff_vs_price_only'] < 0 else 'worse'}, "
               if not better13 and not worse13 and a13["p_value"] < 0.05 else "")
    s_white = ("" if not better13 else
               f"As in the simulations of E5, that gain depends on modelling the anchors' persistent error: treated as "
               f"white noise the same channels no longer improve on price alone (p {wv['p_value']:.2f}). " if not white_better
               else f"The gain survives treating the anchors' errors as white noise (p {wv['p_value']:.3f}). ")
    s_pf = (f"The heavy-tailed particle-filter version, run with the Gaussian fit's scales, forecasts worse than price "
            f"alone (DM t {pf13['dm_t']:+.1f}): scales estimated for Gaussian errors do not carry over to Student-t "
            f"errors. " if pf_worse else
            f"The heavy-tailed particle-filter version, run with the Gaussian fit's scales, forecasts better than price "
            f"alone (DM t {pf13['dm_t']:+.1f}). " if pf_better else
            f"The heavy-tailed particle-filter version, run with the Gaussian fit's scales, is not significantly "
            f"different from price alone (DM t {pf13['dm_t']:+.1f}). ")
    rw_d, rw_p = g_("all channels", 13, "crps_diff_vs_rw"), g_("all channels", 13, "p_value")
    s_rw = (("No variant beats a random walk" if not beats_rw else f"Only {', '.join(beats_rw)} beat a random walk")
            + f" ({g_('random walk', 13, 'crps'):.4f} at 13 weeks; all channels "
            + ("worse" if rw_d > 0 else "better") + f", DM p {rw_p:.3f})"
            + (": the mean reversion toward fair value that the 2008-2015 fit implies did not happen. "
               if rw_d > 0 and rw_p < 0.05 else ". "))
    gap_ic, gap_t = ic.loc[("gap (Kalman, all channels)", 13), "mean_ic"], ic.loc[("gap (Kalman, all channels)", 13), "nw_t"]
    s_gap = (("The value gap does not rank future returns" if abs(gap_t) < 2 else
              "The value gap ranks future returns" if gap_ic > 0 else "The value gap ranks future returns the wrong way")
             + f" (13-week rank IC {gap_ic:+.3f}, Newey-West t {gap_t:.2f}); its quintile spread earned "
             f"{sp.loc['gap (Kalman, all channels)', 'annualized_net']:+.1%} a year after costs.")
    text = (f"Fitted on 2008-2015, the model says mispricing has a half-life of {fitted.half_life_weeks():.0f} weeks. "
            f"Out of sample (2019-2026, {len(comps)} companies) adding both channels {verb} the model's own 13-week price "
            f"forecasts: CRPS {g_('price only', 13, 'crps'):.4f} with price only, {g_('all channels', 13, 'crps'):.4f} "
            f"with targets and anchors ({nominal}DM t {a13['dm_t']:.2f}, p {a13['p_value']:.3f}, Holm-adjusted over the "
            f"{n_vs} variant-horizon comparisons {a13['p_value_holm']:.3f}; 52 weeks: "
            f"{g_('price only', 52, 'crps'):.4f} vs {g_('all channels', 52, 'crps'):.4f}, p "
            f"{vsi.loc[('all channels', 52), 'p_value']:.3f}). " + s_white + s_pf + s_rw
            + f"90% intervals cover {g_('all channels', 13, 'coverage90'):.0%} at 13 weeks and "
            f"{g_('all channels', 52, 'coverage90'):.0%} at 52 (random walk {g_('random walk', 52, 'coverage90'):.0%}). "
            + s_gap + comp_txt)
    if FUND_SOURCE == "sec":
        ctx.summary["fundamentals_source_comparison"] = compare_rows
        ctx.summary["training"] = train_info
        if psens is not None:
            ctx.summary["parameter_sensitivity"] = psens[psens["variant"] != "price only"].to_dict("records")
    return {"text": text, "metrics": {"crps13_all": g_("all channels", 13, "crps"), "crps13_rw": g_("random walk", 13, "crps"),
                                      "dm_p13_all": g_("all channels", 13, "p_value"),
                                      "ic13_gap": float(ic.loc[("gap (Kalman, all channels)", 13), "mean_ic"]),
                                      "ic13_gap_t": float(ic.loc[("gap (Kalman, all channels)", 13), "nw_t"]),
                                      "half_life_weeks": fitted.half_life_weeks()}}


EXPERIMENT = Experiment(
    id="E7-fairvalue", title="Probabilistic fair value on 53 large caps",
    question="On real data, do analyst targets and fundamental anchors improve the fair-value posterior's forecasts "
             "of future prices, and does the estimated value gap predict returns out of sample?",
    data_class="historical",
    method="weekly point-in-time panel 2003-2026 (Compustat prices, I/B/E/S targets, first-reported SEC XBRL "
           "fundamentals); pooled Gaussian MLE on 2008-2015; Kalman and "
           "heavy-tailed particle filters; test 2019-2026: CRPS/log score/coverage vs random walk with DM tests, rank "
           "ICs and quintile spreads after costs",
    expectation="Calibrated intervals are achievable; beating a random walk on price forecasts or finding a robust "
                "value-gap return premium is unlikely.",
    run=run, tags=("fair-value", "real-data", "out-of-sample", "kalman", "smc"))
