"""E7. Probabilistic fair value on real data: 53 US large caps (formed 2015-12-31) plus NVDA, NFLX and AAOI.

Fair value is unobservable, so the question "do multiple noisy observations improve fair-value estimates?" is asked
in its only testable form: do they improve what the model *predicts* about observable things?

Channels (all point in time, see apps/panel.py): weekly price (Compustat daily, split-adjusted), monthly I/B/E/S
median 12-month price target (STATPERS), sales and earnings anchors at Compustat report dates (RDQ).

Design
  * Parameters: pooled Gaussian maximum likelihood (exact Kalman likelihood) on 2008-2015 only.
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

import math
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy import stats

from marketpf.apps import fair_value as fv
from marketpf.apps.panel import PanelStore, active_range, build_company, fill_price_gaps, weekly_grid
from marketpf.core.diagnostics import crps_gaussian, diebold_mariano
from marketpf.data import store
from marketpf.data.pipeline import load_universe
from marketpf.experiments.common import Context, Experiment

GRID_START, GRID_END = "2003-01-03", "2026-11-27"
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
    ps = PanelStore()
    for n in ["prices", "fundamentals", "analyst_targets"]:
        ctx.use_data(n, store.obs_path(n), "WRDS (Compustat secd/fundq, I/B/E/S ptgsumu)", "licensed",
                     "exchange_close / compustat_rdq / ibes_statpers")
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
    # the maximum-likelihood fit is deterministic given the training data and settings; it is cached under a key
    # built from both, so a re-run with unchanged inputs reuses the frozen estimate instead of re-optimizing
    import hashlib, json as _json
    h = hashlib.sha256()
    for lp, lt, an in series:
        for a in (lp, lt, an["sales"], an["earnings"]):
            h.update(np.nan_to_num(np.asarray(a, float), nan=-999.0).tobytes())
    h.update(_json.dumps({"base": base.to_dict(), "maxiter": 150 if ctx.quick else 900}, sort_keys=True).encode())
    key = h.hexdigest()[:20]
    cache = store.data_dir() / "cache" / f"e7_mle_{key}.json"
    if cache.exists():
        c = _json.loads(cache.read_text(encoding="utf-8"))
        fitted = fv.FairValueParams(**c["params"])
        info = {**c["info"], "cached": True, "cache_key": key}
        ctx.notes.append(f"Parameters loaded from the cached fit {key} (same training data and settings).")
    else:
        fitted, info = fv.fit_gaussian_mle(series, base, maxiter=150 if ctx.quick else 900)
        info = {**info, "cached": False, "cache_key": key}
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(_json.dumps({"params": fitted.to_dict(), "info": info}), encoding="utf-8")
    ctx.notes.append("Model revision recorded before the full run: the development run (quick mode, 11 companies) "
                     "had no persistent anchor-error state; its fit set the sales-anchor noise to 2.4% and its 52-week "
                     "intervals covered 78%. Following E5 (persistent errors treated as white noise -> overconfidence), "
                     "a common AR(1) anchor error was added; the old specification is still reported as the variant "
                     "'all channels, anchor errors assumed white'.")
    ctx.config = {"train": TRAIN, "test_start": TEST_START, "companies": len(comps), "fit": info,
                  "params": fitted.to_dict(), "half_life_weeks": fitted.half_life_weeks()}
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
    VS = ctx.table("variants_vs_price_only", pd.DataFrame(vs))
    fpath = store.data_dir() / "derived" / "e7_forecasts.parquet"     # row level, licensed prices: local only
    fpath.parent.mkdir(parents=True, exist_ok=True)
    F.to_parquet(fpath, index=False)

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
    beats_rw = [v for v in list(VARIANTS) if g_(v, 13, "crps_diff_vs_rw") < 0 and g_(v, 13, "p_value") < 0.05]
    sp = pd.DataFrame(spread_rows).set_index("signal")
    ctx.summary = {"forecast_scores": summ.to_dict("records"), "variants_vs_price_only": vs, "ic": ic_rows,
                   "spread": spread_rows, "half_life_weeks": fitted.half_life_weeks(),
                   "showcase": {k: v["summary"] for k, v in show.items()}}
    text = (f"Fitted on 2008-2015, the model says mispricing has a half-life of {fitted.half_life_weeks():.0f} weeks. "
            f"Out of sample (2019-2026, {len(comps)} companies) adding channels improves the model's own 13-week price "
            f"forecasts: CRPS {g_('price only', 13, 'crps'):.4f} with price only, {g_('all channels', 13, 'crps'):.4f} "
            f"with targets and anchors (DM t {vsi.loc[('all channels', 13), 'dm_t']:.2f}, p "
            f"{vsi.loc[('all channels', 13), 'p_value']:.3f}; 52 weeks: {g_('price only', 52, 'crps'):.4f} vs "
            f"{g_('all channels', 52, 'crps'):.4f}, p {vsi.loc[('all channels', 52), 'p_value']:.3f}). As in the "
            f"simulations of E5, that gain depends on modelling the anchors' persistent error: treated as white noise "
            f"the same channels no longer improve on price alone (p {vsi.loc[('all channels, anchor errors assumed white', 13), 'p_value']:.2f}). "
            f"The heavy-tailed particle-filter version, run with the Gaussian fit's scales, forecasts worse than price "
            f"alone (DM t {vsi.loc[('all channels (PF, heavy tails)', 13), 'dm_t']:+.1f}): scales estimated for Gaussian "
            f"errors do not carry over to Student-t errors. But "
            + ("no variant beats a random walk" if not beats_rw else f"only {beats_rw} beat a random walk")
            + f" ({g_('random walk', 13, 'crps'):.4f} at 13 weeks; all channels worse, DM p "
            f"{g_('all channels', 13, 'p_value'):.3f}): the mean reversion toward fair value that the 2008-2015 fit "
            f"implies did not happen. 90% intervals cover {g_('all channels', 13, 'coverage90'):.0%} at 13 weeks but "
            f"{g_('all channels', 52, 'coverage90'):.0%} at 52 (random walk {g_('random walk', 52, 'coverage90'):.0%}). The "
            f"value gap does not rank future returns (13-week rank IC "
            f"{ic.loc[('gap (Kalman, all channels)', 13), 'mean_ic']:+.3f}, Newey-West t "
            f"{ic.loc[('gap (Kalman, all channels)', 13), 'nw_t']:.2f}); its quintile spread earned "
            f"{sp.loc['gap (Kalman, all channels)', 'annualized_net']:+.1%} a year after costs.")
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
    method="weekly point-in-time panel 2003-2026 (Compustat, I/B/E/S); pooled Gaussian MLE on 2008-2015; Kalman and "
           "heavy-tailed particle filters; test 2019-2026: CRPS/log score/coverage vs random walk with DM tests, rank "
           "ICs and quintile spreads after costs",
    expectation="Calibrated intervals are achievable; beating a random walk on price forecasts or finding a robust "
                "value-gap return premium is unlikely.",
    run=run, tags=("fair-value", "real-data", "out-of-sample", "kalman", "smc"))
