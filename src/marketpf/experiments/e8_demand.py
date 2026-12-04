"""E8. Demand strength of 56 US hardware and semiconductor makers: does fusing six channels nowcast revenue?

The demand state is latent, but each quarter it is revealed (almost) exactly by reported revenue growth.  That
makes this the cleanest real-data test of channel fusion: one week before each revenue release, how well does the
filter's posterior predict the reported year-on-year growth?

Universe: Compustat NAICS 3341/3342/3344 with market cap >= $2bn on 2015-12-31 (survivorship-free: acquired and
delisted companies stay in until their last report) plus AAOI.  Channels: see apps/demand.py.  All observations
enter at their availability time (revenue: first-reported SEC XBRL value at the 10-Q/10-K acceptance; ALFRED
vintage, STATPERS, page-view month end + 2 days, weekly close).  The same evaluation is repeated on Compustat's
stored revenue at its report date (RDQ) as a comparison.

Design
  * Calibration on 2005-2016 only (Wikipedia channel on 2016-07 .. 2018-12, the first window with YoY data):
    pooled AR(1) of quarterly growth (firm means), pooled regressions of each channel on growth or its change.
  * Filters: exact Kalman filter for each channel set; Student-t-noise particle filter for the full set.
  * Test: every release from 2019-01 to 2026-11; nowcast made at the weekly step before the first public
    disclosure (the earnings announcement, or the filing if that came first), so it never contains the market's
    reaction to the announced number.
  * Baselines: random walk (last reported YoY growth) and a history-only AR(1).
  * Scores: RMSE / MAE in percentage points, CRPS (Gaussian approximation), 80% coverage, Diebold-Mariano on
    quarter-averaged squared-error differences against the AR(1) (Holm-adjusted over the ten configurations)
    and against the revenue-only Kalman nowcast (the value of fusion).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from marketpf.apps import demand as dm
from marketpf.apps.panel import PanelStore, step_of, weekly_grid
from marketpf.core.bootstrap import BootstrapFilter
from marketpf.core.diagnostics import crps_gaussian, diebold_mariano, holm_adjust
from marketpf.core.kalman import kalman_filter
from marketpf.data import store
from marketpf.data.pipeline import INDUSTRY_SERIES, load_universe
from marketpf.experiments.common import Context, Experiment

GRID_START, GRID_END = "2004-01-02", "2026-11-27"
TRAIN = ("2005-01-01", "2016-12-31")
ALT_TRAIN = ("2016-07-01", "2018-12-31")
TEST_START = "2019-01-01"
VARIANTS = {
    "revenue only": ("revenue",), "+ industry": ("revenue", "industry"), "+ peers": ("revenue", "peers"),
    "+ analyst revisions": ("revenue", "analyst"), "+ Wikipedia attention": ("revenue", "alt"),
    "+ stock returns": ("revenue", "returns"), "all channels": dm.CHANNELS,
}


def yoy_events(q: pd.DataFrame) -> pd.DataFrame:
    """YoY log growth per quarter, using only the year-earlier figure known at the report date."""
    rows = []
    for i in range(len(q)):
        pe, av, v = q.loc[i, "source_time"], q.loc[i, "available_time"], q.loc[i, "value"]
        if not (v > 0):
            continue
        cand = q[(q["available_time"] <= av) & ((q["source_time"] - (pe - pd.Timedelta(days=364))).abs() <= pd.Timedelta(days=25))]
        if len(cand) == 0 or not (cand["value"].iloc[-1] > 0):
            continue
        rows.append({"period_end": pe, "available": av, "g": math.log(v) - math.log(cand["value"].iloc[-1])})
    return pd.DataFrame(rows)


def build_inputs(ctx: Context, quick: bool, fund_source: str = "sec"):
    u = load_universe()
    firms = pd.DataFrame(u["demand"])
    firms = firms[firms["gvkey"].notna()].drop_duplicates("gvkey")
    if quick:
        firms = firms[firms["ticker"].isin(["INTC", "TXN", "NVDA", "AMD", "MU", "ADI", "CSCO", "JNPR", "ANET",
                                            "CIEN", "AAOI", "MCHP", "ON", "HPQ", "NTAP", "WDC"])]
    grid = weekly_grid(GRID_START, GRID_END)
    T = len(grid)
    ps = PanelStore(fund_source)
    ind = store.load_obs("industry")
    alt = store.load_obs("alt_attention")
    aeps = store.load_obs("analyst_eps")
    mret = store.load_obs("market_return")
    fund = (("fundamentals_sec", "SEC EDGAR XBRL companyfacts (first reported)", "open", "sec_acceptance")
            if fund_source == "sec" else ("fundamentals", "WRDS Compustat fundq", "licensed", "compustat_rdq"))
    for n, src, lic, basis in [fund,
                               ("prices", "WRDS Compustat secd", "licensed", "exchange_close"),
                               ("analyst_eps", "WRDS I/B/E/S statsumu_epsus", "licensed", "ibes_statpers"),
                               ("industry", "ALFRED first releases", "open", "alfred_vintage"),
                               ("alt_attention", "Wikimedia pageviews", "open", "wikimedia_monthly"),
                               ("market_return", "Ken French", "open", "french_library")]:
        if not any(d["dataset"] == n for d in ctx.data):
            ctx.use_data(n, store.obs_path(n), src, lic, basis)
    mk = step_of(mret["available_time"], grid)
    mkt_week = pd.Series(mret["value"].values).groupby(mk).sum().reindex(range(T)).to_numpy(dtype=float, copy=True)
    last_mkt = int(np.max(mk[mk < T])) if np.any(mk < T) else -1
    mkt_week[last_mkt + 1:] = np.nan                    # no market return after the French file ends
    # First public disclosure of each quarter's revenue.  A 10-Q/10-K is often filed days or weeks after the earnings
    # press release; a nowcast made the week before the *filing* would already contain the market's and analysts'
    # reaction to the announced number.  So the nowcast origin is the week before the earnings announcement (Compustat
    # RDQ) whenever that comes first, while the filter itself learns each quarter's revenue only at the filing.
    rdq = {}
    if fund_source == "sec" and store.available("fundamentals"):
        c = store.load_obs("fundamentals")
        c = c[c["series"] == "saleq"][["entity", "source_time", "available_time"]].copy()
        c["entity"] = c["entity"].astype(object).astype(str)
        rdq = {gv: g.sort_values("source_time").reset_index(drop=True) for gv, g in c.groupby("entity")}
        if not any(d["dataset"] == "fundamentals" for d in ctx.data):
            ctx.use_data("fundamentals", store.obs_path("fundamentals"), "WRDS Compustat fundq (report dates only)",
                         "licensed", "compustat_rdq")

    data = {}
    for r in firms.itertuples():
        q = ps.quarterly(r.gvkey, ps.series("sales"))
        if len(q) < 12:
            continue
        ev = yoy_events(q)
        if len(ev) < 12:
            continue
        if fund_source == "sec":
            # growth as reported: the filing's own year-ago comparative (like for like) where the filing has it
            lfl = ps.quarterly(r.gvkey, "revenue_yoy_lfl")
            if len(lfl):
                m = pd.Series(lfl["value"].values, index=lfl["source_time"].values)
                ev["g"] = [float(m.get(pe, g)) if np.isfinite(m.get(pe, np.nan)) else g
                           for pe, g in zip(ev["period_end"].values, ev["g"].values)]
        ev["public"] = ev["available"]
        g_rdq = rdq.get(str(r.gvkey))
        if g_rdq is not None and len(g_rdq):
            pub = []
            for pe, av in zip(ev["period_end"], ev["available"]):
                near = g_rdq[(g_rdq["source_time"] - pe).abs() <= pd.Timedelta(days=10)]["available_time"]
                pub.append(min(av, near.min()) if len(near) else av)
            ev["public"] = pd.to_datetime(pd.Series(pub, index=ev.index), utc=True)
        ev["k_avail"] = step_of(ev["available"], grid)
        ev["k_end"] = step_of(ev["period_end"], grid)
        ev["delay"] = ev["k_avail"] - ev["k_end"]
        ev["k_pub"] = step_of(ev["public"], grid)
        ev["delay_pub"] = ev["k_pub"] - ev["k_end"]
        px = ps.weekly_prices(r.gvkey, grid)
        ret = np.diff(px["log_tr"].values, prepend=np.nan) - mkt_week
        data[r.gvkey] = {"ticker": r.ticker, "industry": str(r.industry_naics), "ev": ev, "px": px, "ret": ret}

    # industry YoY events by NAICS
    ind_ev = {}
    for naics, sid in INDUSTRY_SERIES.items():
        s = ind[ind["series"] == f"{sid}:yoy"]
        e = pd.DataFrame({"k_avail": step_of(s["available_time"], grid), "k_end": step_of(s["source_time"], grid),
                          "value": s["value"].values, "period_end": s["source_time"].values})
        e["delay"] = e["k_avail"] - e["k_end"]
        ind_ev[naics] = e
    # Wikipedia YoY
    alt_ev = {}
    for gv, g in alt.groupby("entity"):
        g = g.sort_values("source_time")
        v = pd.Series(g["value"].values, index=g["source_time"].dt.tz_convert(None).dt.to_period("M"))
        yoy = np.log(v / v.shift(12))
        e = pd.DataFrame({"k_avail": step_of(g["available_time"], grid), "k_end": step_of(g["source_time"], grid),
                          "value": yoy.values, "period_end": g["source_time"].values}).dropna()
        e["delay"] = e["k_avail"] - e["k_end"]
        alt_ev[gv] = e
    # analyst revisions of the next-quarter EPS consensus, scaled by price
    an_ev = {}
    a6 = aeps[aeps["series"].str.startswith("eps_fpi6:")]
    for gv, g in a6.groupby("entity"):
        if gv not in data:
            continue
        rows = []
        px = data[gv]["px"]
        for ser, h in g.groupby("series"):
            h = h.sort_values("available_time")
            k = step_of(h["available_time"], grid)
            vals = h["value"].values
            t = h["available_time"].values
            for i in range(1, len(h)):
                gap = (t[i] - t[i - 1]) / np.timedelta64(1, "D")
                if gap <= 40 and k[i] < T and np.isfinite(px["close_unadj"].iloc[k[i]]) and px["close_unadj"].iloc[k[i]] > 0:
                    rows.append((int(k[i]), 0, float((vals[i] - vals[i - 1]) / px["close_unadj"].iloc[k[i]])))
        an_ev[gv] = rows
    return grid, data, ind_ev, alt_ev, an_ev


def peer_events(gv, data):
    """Per week: median YoY growth and median delay of same-industry companies reporting that week."""
    me = data[gv]
    peers = [d["ev"] for g, d in data.items() if g != gv and d["industry"] == me["industry"]]
    if not peers:
        return pd.DataFrame(columns=["k_avail", "delay", "value", "period_end"])
    p = pd.concat(peers, ignore_index=True)
    agg = p.groupby("k_avail").agg(value=("g", "median"), delay=("delay", "median"), period_end=("period_end", "max")).reset_index()
    agg["delay"] = agg["delay"].round().astype(int)
    return agg


def quarterly_table(grid, data, ind_ev, alt_ev, an_ev):
    """One row per firm-quarter with every channel aggregated to the quarter (for calibration)."""
    rows = []
    for gv, d in data.items():
        ev = d["ev"].sort_values("period_end").reset_index(drop=True)
        ie = ind_ev.get(d["industry"], ind_ev.get("334"))
        pe = peer_events(gv, data)
        ae = alt_ev.get(gv)
        an = pd.DataFrame(an_ev.get(gv, []), columns=["k", "z", "v"])
        for i in range(1, len(ev)):
            e, prev = ev.loc[i], ev.loc[i - 1]
            if (e["period_end"] - prev["period_end"]).days > 120:
                continue
            k0, k1 = int(e["k_end"]) - 12, int(e["k_end"])
            row = {"gvkey": gv, "ticker": d["ticker"], "period_end": e["period_end"], "g": e["g"], "g_prev": prev["g"],
                   "dg": e["g"] - prev["g"]}
            sel = ie[(ie["k_end"] > k0) & (ie["k_end"] <= k1)]
            row["ind"] = sel["value"].mean() if len(sel) else np.nan
            selp = pe[(pd.to_datetime(pe["period_end"]) - e["period_end"]).abs() <= pd.Timedelta(days=45)] if len(pe) else pe
            row["peer"] = selp["value"].median() if len(selp) else np.nan
            row["peer_weeks"] = float(len(selp)) if len(selp) else np.nan
            if ae is not None:
                sa = ae[(ae["k_end"] > k0) & (ae["k_end"] <= k1)]
                row["alt"] = sa["value"].mean() if len(sa) else np.nan
            else:
                row["alt"] = np.nan
            row["an"] = an[(an["k"] > k0) & (an["k"] <= k1)]["v"].sum() if len(an) else np.nan
            rr = d["ret"][max(k0, 0):k1 + 1]
            row["ret"] = np.nansum(rr) if np.isfinite(rr).sum() >= 10 else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def ols(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 20:
        return 0.0, 0.0, float(np.nanstd(y)) if y.size else 1.0, int(x.size)
    X = np.column_stack([np.ones_like(x), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return float(beta[0]), float(beta[1]), float(np.std(resid, ddof=2)), int(x.size)


def calibrate(Q: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    tr = Q[(Q["period_end"] >= TRAIN[0]) & (Q["period_end"] <= TRAIN[1])].copy()
    mu_f = tr.groupby("gvkey")["g"].mean()
    pooled_mu = float(tr["g"].mean())
    tr["mu"] = tr["gvkey"].map(mu_f).fillna(pooled_mu)
    x = (tr["g_prev"] - tr["mu"]).values; y = (tr["g"] - tr["mu"]).values
    _, rho_q, _, _ = ols(x, y)
    rho_q = float(np.clip(rho_q, 0.05, 0.97))
    var_g = float(np.var(y[np.isfinite(y)]))
    ia, ib, isd, n_i = ols(tr["g"].values, tr["ind"].values)
    pa, pb, psd, n_p = ols(tr["g"].values, tr["peer"].values)
    _, rb, rsd, n_r = ols(tr["dg"].values, tr["ret"].values)
    _, ab, asd, n_a = ols(tr["dg"].values, tr["an"].values)
    at = Q[(Q["period_end"] >= ALT_TRAIN[0]) & (Q["period_end"] <= ALT_TRAIN[1])]
    wa, wb, wsd, n_w = ols(at["g"].values, at["alt"].values)
    rho_w = rho_q ** (1 / 13)
    # peers report in several different weeks of each quarter; those weekly medians share the quarter's common
    # shock, so (like the monthly channels) their noise is inflated by sqrt(mean number of reporting weeks per quarter)
    peer_weeks = float(tr["peer_weeks"].mean()) if "peer_weeks" in tr and tr["peer_weeks"].notna().any() else 1.0
    params = {"rho_q": rho_q, "rho_w": rho_w, "sigma_w": math.sqrt(var_g * (1 - rho_w ** 2)), "pooled_mu": pooled_mu,
              "peer_weeks_per_quarter": peer_weeks,
              "ind_a": ia, "ind_b": ib, "ind_scale": isd * math.sqrt(3), "peer_a": pa, "peer_b": pb,
              "peer_scale": psd * math.sqrt(max(1.0, peer_weeks)),
              "ret_b": rb, "ret_scale": rsd / math.sqrt(13), "an_b": ab, "an_scale": max(asd / math.sqrt(3), 1e-5),
              "alt_a": wa, "alt_b": wb, "alt_scale": wsd * math.sqrt(3)}
    reg = pd.DataFrame([{"channel": "industry", "intercept": ia, "slope": ib, "resid_sd": isd, "n": n_i, "on": "g"},
                        {"channel": "peers", "intercept": pa, "slope": pb, "resid_sd": psd, "n": n_p, "on": "g"},
                        {"channel": "returns (quarterly sum)", "intercept": 0.0, "slope": rb, "resid_sd": rsd, "n": n_r, "on": "dg"},
                        {"channel": "analyst revisions (quarterly sum)", "intercept": 0.0, "slope": ab, "resid_sd": asd, "n": n_a, "on": "dg"},
                        {"channel": "Wikipedia YoY", "intercept": wa, "slope": wb, "resid_sd": wsd, "n": n_w, "on": "g"},
                        {"channel": "AR(1) quarterly", "intercept": pooled_mu, "slope": rho_q, "resid_sd": math.sqrt(var_g), "n": int(np.isfinite(y).sum()), "on": "g_prev"}])
    return {"params": params, "mu_firm": mu_f.to_dict()}, reg


def run(ctx: Context) -> dict:
    """Headline on SEC first-reported revenue (strictly point in time); the same evaluation on Compustat's stored
    values at the report date is kept as a comparison (it shows what restatements and earlier timing are worth)."""
    comp = _evaluate(ctx, "compustat")
    sec = _evaluate(ctx, "sec")
    rows = []
    keys = [("all channels", "Kalman"), ("revenue only", "Kalman"), ("all channels", "particle (Student-t channels)"),
            ("AR(1), history only", "baseline"), ("random walk (last YoY)", "baseline")]
    si, ci = sec["S"].set_index(["variant", "filter"]), comp["S"].set_index(["variant", "filter"])

    def val(t, k, c, cast=float):
        return cast(t.loc[k, c]) if k in t.index and pd.notna(t.loc[k, c]) else None
    for k in keys:
        rows.append({"variant": k[0], "filter": k[1],
                     "rmse_pp_sec": val(si, k, "rmse_pp"), "rmse_pp_compustat": val(ci, k, "rmse_pp"),
                     "p_vs_ar1_sec": val(si, k, "p_vs_ar1"), "p_vs_ar1_compustat": val(ci, k, "p_vs_ar1"),
                     "p_vs_revenue_only_sec": val(si, k, "p_vs_revenue_only"),
                     "p_vs_revenue_only_compustat": val(ci, k, "p_vs_revenue_only"),
                     "n_sec": val(si, k, "n", int), "n_compustat": val(ci, k, "n", int)})
    cmp = ctx.table("fundamentals_source_comparison", pd.DataFrame(rows))
    ctx.summary["fundamentals_source_comparison"] = cmp.to_dict("records")
    nq = lambda res: int(res["reg"].loc[res["reg"]["channel"] == "AR(1) quarterly", "n"].iloc[0])
    ctx.notes.append(f"Training sample ({TRAIN[0][:4]}-{TRAIN[1][:4]}): {nq(sec)} firm-quarters with first-reported "
                     f"SEC revenue against {nq(comp)} on Compustat. XBRL filing began in 2009-2011, so the SEC "
                     f"calibration rests on fewer and later quarters; the test window is the same for both.")
    ctx.web["source_comparison"] = cmp.to_dict("records")
    a = cmp.iloc[0]
    sig = lambda p: p is not None and np.isfinite(p) and p < 0.05
    s_sec, s_cmp = sig(a["p_vs_ar1_sec"]), sig(a["p_vs_ar1_compustat"])
    verdict = ("in both cases it beats the AR(1) at the 5% level." if s_sec and s_cmp else
               "in neither case does it beat the AR(1) at the 5% level." if not s_sec and not s_cmp else
               f"it beats the AR(1) at the 5% level only on {'SEC' if s_sec else 'Compustat'} data.")
    text = (sec["text"] + f" On Compustat's stored values (which can include later restatements and recasts) the "
            f"all-channel Kalman nowcast scores {a['rmse_pp_compustat']:.1f} pp against {a['rmse_pp_sec']:.1f} pp on "
            f"first-reported SEC values; " + verdict)
    return {"text": text, "metrics": {**sec["metrics"], "rmse_all_kalman_compustat": float(a["rmse_pp_compustat"])}}


def _evaluate(ctx: Context, fund_source: str) -> dict:
    suffix = "" if fund_source == "sec" else f"_{fund_source}"
    grid, data, ind_ev, alt_ev, an_ev = build_inputs(ctx, ctx.quick, fund_source)
    T = len(grid)
    times = grid.tz_convert("America/New_York").tz_localize(None)
    Q = quarterly_table(grid, data, ind_ev, alt_ev, an_ev)
    cal, reg = calibrate(Q)
    ctx.table("calibration_regressions" + suffix, reg)
    P = cal["params"]
    if fund_source == "sec":
        ctx.notes.append("Model revision recorded before the full run: in the development run (quick mode, 16 companies) "
                         "the peers channel used the quarterly residual sd for every weekly peer median, which counts the "
                         "same quarter several times (RMSE 15.7 pp vs 13.7 revenue-only). Its noise is now inflated by "
                         "sqrt(mean reporting weeks per quarter) measured on the training window, as for the monthly channels.")
        ctx.notes.append("Revenue = first-reported SEC XBRL values, available to the filter only at the 10-Q/10-K "
                         "acceptance time; growth is like for like (the filing's own year-ago comparative). Each nowcast "
                         "is made the week before the number's first public disclosure: the earnings announcement "
                         "(Compustat report date) when it precedes the filing, as it usually does, so no nowcast "
                         "contains the market's or analysts' reaction to the announced number.")
        ctx.config.update({"train": TRAIN, "alt_train": ALT_TRAIN, "test_start": TEST_START, "firms": len(data),
                           "params": P, "fund_source": "sec (headline); compustat (comparison)"})
    else:
        ctx.config["params_compustat"] = P
    test0 = int(np.searchsorted(times, pd.Timestamp(TEST_START)))

    rows = []
    track = {}
    for gv, d in data.items():
        mu = cal["mu_firm"].get(gv, P["pooled_mu"])
        base = dm.DemandParams(mu=mu, rho_w=P["rho_w"], sigma_w=P["sigma_w"], rev_scale=0.01,
                               ind_a=P["ind_a"], ind_b=P["ind_b"], ind_scale=P["ind_scale"],
                               peer_a=P["peer_a"], peer_b=P["peer_b"], peer_scale=P["peer_scale"],
                               alt_a=P["alt_a"], alt_b=P["alt_b"], alt_scale=P["alt_scale"],
                               an_b=P["an_b"], an_scale=P["an_scale"], ret_b=P["ret_b"], ret_scale=P["ret_scale"])
        ev = d["ev"]
        events = {"revenue": [(int(r.k_avail), int(r.delay), float(r.g)) for r in ev.itertuples()]}
        ie = ind_ev.get(d["industry"], ind_ev["334"])
        events["industry"] = [(int(r.k_avail), int(r.delay), float(r.value)) for r in ie.itertuples()]
        pe = peer_events(gv, data)
        events["peers"] = [(int(r.k_avail), int(r.delay), float(r.value)) for r in pe.itertuples()]
        ae = alt_ev.get(gv)
        events["alt"] = [] if ae is None else [(int(r.k_avail), int(r.delay), float(r.value)) for r in ae.itertuples()]
        events["analyst"] = an_ev.get(gv, [])
        events["returns"] = [(k, 0, float(v)) for k, v in enumerate(d["ret"]) if np.isfinite(v)]
        # releases in the test window and their origins (the weekly step before the first public disclosure)
        rel = ev[(ev["k_pub"] >= test0) & (ev["k_pub"] < T) & (ev["delay_pub"].between(1, 16))].copy()
        if rel.empty:
            continue
        first = int(max(0, ev["k_end"].min() - 13))
        model = dm.build_model(base)
        origins = {int(r.k_pub) - 1: dm.nowcast_lags(int(r.delay_pub)) for r in rel.itertuples()}
        prev_g = {}
        evs = ev.sort_values("k_avail")
        for r in rel.itertuples():
            known = evs[evs["k_avail"] < r.k_pub]          # reported (filed) before the origin
            prev_g[int(r.k_pub)] = float(known["g"].iloc[-1]) if len(known) else np.nan
        for vname, ch in VARIANTS.items():
            y = dm.assemble(T, events, model, ch)[first:]
            kf = kalman_filter(y, model.linear_gaussian())
            n = model.process.dim
            for r in rel.itertuples():
                o = int(r.k_pub) - 1 - first
                lags = dm.nowcast_lags(int(r.delay_pub))
                h = np.zeros(kf.mean.shape[1])
                for l in lags:
                    h[l * n] += 1 / 13
                m = float(h @ kf.mean[o]); s = math.sqrt(max(float(h @ kf.cov[o] @ h), 1e-12) + base.rev_scale ** 2)
                rows.append({"ticker": d["ticker"], "gvkey": gv, "period_end": r.period_end, "release": r.public,
                             "variant": vname, "filter": "Kalman", "nowcast": m, "sd": s, "actual": float(r.g)})
            if vname in ("revenue only", "all channels"):
                hp = dm.DemandParams(**{**base.to_dict(), "family": "student_t"})
                pm = dm.build_model(hp)
                yy = dm.assemble(T, events, pm, ch)[first:]
                orig_rel = {o - first: lags for o, lags in origins.items()}
                fn = {"nowcast": lambda t, X, hist, orig_rel=orig_rel: (hist[orig_rel[t], :, 0].mean(axis=0)
                                                                       if t in orig_rel else None)}
                res = BootstrapFilter(pm, 1000 if ctx.quick else 2500, seed=ctx.seed, quantiles=None,
                                      functionals=fn).run(yy)
                for r in rel.itertuples():
                    o = int(r.k_pub) - 1 - first
                    m = res.functionals["nowcast"]["mean"][o]; s = res.functionals["nowcast"]["sd"][o]
                    rows.append({"ticker": d["ticker"], "gvkey": gv, "period_end": r.period_end, "release": r.public,
                                 "variant": vname, "filter": "particle (Student-t channels)", "nowcast": float(m),
                                 "sd": float(math.sqrt(s ** 2 + base.rev_scale ** 2)), "actual": float(r.g)})
                if vname == "all channels" and d["ticker"] in ("AAOI", "NVDA", "INTC", "CSCO", "MU", "ANET"):
                    track[d["ticker"]] = {"firm": d["ticker"], "kalman_mean": kf.mean[:, 0], "kalman_sd": kf.sd[:, 0],
                                          "first": first}
        sd_ar = math.sqrt(P["sigma_w"] ** 2 / (1 - P["rho_w"] ** 2) * (1 - P["rho_q"] ** 2))
        for r in rel.itertuples():
            g0 = prev_g[int(r.k_pub)]
            rows.append({"ticker": d["ticker"], "gvkey": gv, "period_end": r.period_end, "release": r.public,
                         "variant": "random walk (last YoY)", "filter": "baseline", "nowcast": g0,
                         "sd": math.sqrt(2) * sd_ar, "actual": float(r.g)})
            rows.append({"ticker": d["ticker"], "gvkey": gv, "period_end": r.period_end, "release": r.public,
                         "variant": "AR(1), history only", "filter": "baseline", "nowcast": mu + P["rho_q"] * (g0 - mu),
                         "sd": sd_ar, "actual": float(r.g)})
    F = pd.DataFrame(rows).dropna(subset=["nowcast", "actual"])
    F["err"] = F["nowcast"] - F["actual"]
    F["crps"] = crps_gaussian(F["nowcast"], F["sd"], F["actual"])
    F["cov80"] = (np.abs(F["err"]) <= 1.2816 * F["sd"]).astype(float)
    ctx.table("nowcasts" + suffix, F[["ticker", "period_end", "release", "variant", "filter", "nowcast", "sd", "actual", "err"]])
    S = F.groupby(["variant", "filter"]).agg(n=("err", "size"), rmse_pp=("err", lambda e: 100 * math.sqrt(np.mean(e ** 2))),
                                             mae_pp=("err", lambda e: 100 * np.mean(np.abs(e))), crps_pp=("crps", lambda c: 100 * c.mean()),
                                             coverage80=("cov80", "mean")).reset_index()
    base_err = F[F["variant"] == "AR(1), history only"].set_index(["gvkey", "period_end"])["err"]
    rev_err = F[(F["variant"] == "revenue only") & (F["filter"] == "Kalman")].set_index(["gvkey", "period_end"])["err"]

    def dm_vs(g, b):
        """DM on quarter-averaged squared-error differences (forecasts in one quarter share the macro shock)."""
        a = g.set_index(["gvkey", "period_end"])["err"]
        j = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
        qtr = pd.to_datetime(j.index.get_level_values("period_end")).to_period("Q")
        d = (j["a"] ** 2 - j["b"] ** 2).groupby(qtr).mean().sort_index()
        return diebold_mariano(d.values, np.zeros(len(d)), h=2)
    dms = []
    for (v, f), g in F.groupby(["variant", "filter"]):
        r, r2 = dm_vs(g, base_err), dm_vs(g, rev_err)
        dms.append({"variant": v, "filter": f, "dm_t_vs_ar1": r.get("dm_stat"), "p_vs_ar1": r.get("p_value"),
                    "msfe_diff_vs_ar1": r.get("mean_diff"), "dm_t_vs_revenue_only": r2.get("dm_stat"),
                    "p_vs_revenue_only": r2.get("p_value")})
    S = S.merge(pd.DataFrame(dms), on=["variant", "filter"], how="left").sort_values("rmse_pp")
    S["p_vs_ar1_holm"] = holm_adjust(S["p_vs_ar1"].values)       # ten configurations are tested against the AR(1)
    ctx.table("scores" + suffix, S)

    web_tracks = {}
    for tk, tr in track.items():
        f0 = tr["first"]
        keep = np.arange(len(tr["kalman_mean"]))
        tt = times[f0 + keep]
        sel = tt >= pd.Timestamp("2015-01-01")
        actual = F[(F["ticker"] == tk) & (F["variant"] == "all channels") & (F["filter"] == "Kalman")]
        web_tracks[tk] = {"dates": [str(x.date()) for x in tt[sel]][::2],
                          "mean": np.round(tr["kalman_mean"][sel], 4).tolist()[::2],
                          "sd": np.round(tr["kalman_sd"][sel], 4).tolist()[::2],
                          "releases": [{"date": str(pd.Timestamp(r.release).date()), "actual": round(r.actual, 4),
                                        "nowcast": round(r.nowcast, 4)} for r in actual.itertuples()]}
    if fund_source == "sec":
        ctx.web = {"scores": S.to_dict("records"), "tracks": web_tracks, "calibration": reg.to_dict("records")}
    s = S.set_index(["variant", "filter"])
    def g_(v, f, c):
        try:
            return float(s.loc[(v, f), c])
        except KeyError:
            return float("nan")
    a_pf = F[(F["variant"] == "revenue only") & (F["filter"].str.startswith("particle"))].set_index(["gvkey", "period_end"])["nowcast"]
    a_kf = F[(F["variant"] == "revenue only") & (F["filter"] == "Kalman")].set_index(["gvkey", "period_end"])["nowcast"]
    jj = pd.concat([a_pf, a_kf], axis=1, keys=["pf", "kf"]).dropna()
    approx_pp = float(100 * np.sqrt(np.mean((jj["pf"] - jj["kf"]) ** 2))) if len(jj) else float("nan")
    allk = g_("all channels", "Kalman", "rmse_pp"); ar = g_("AR(1), history only", "baseline", "rmse_pp")
    rw = g_("random walk (last YoY)", "baseline", "rmse_pp"); rev = g_("revenue only", "Kalman", "rmse_pp")
    best_single = S[S["variant"].str.startswith("+")].sort_values("rmse_pp").iloc[0]
    if fund_source == "sec":
        ctx.summary = {"scores": S.to_dict("records"), "calibration": reg.to_dict("records"), "n_firms": len(data)}
    pf_rev = g_("revenue only", "particle (Student-t channels)", "rmse_pp")
    p_ar, p_fuse = g_("all channels", "Kalman", "p_vs_ar1"), g_("all channels", "Kalman", "p_vs_revenue_only")
    beat = S[(S["p_vs_ar1"] < 0.05) & (S["msfe_diff_vs_ar1"] < 0)]
    n_conf = int(S["p_vs_ar1"].notna().sum())
    if beat.empty:
        sig = f"No configuration beats the history-only AR(1) at the 5% level (best p = {S['p_vs_ar1'].min():.2f})."
    else:
        names = "; ".join(f"{r.variant}, {r.filter}: p = {r.p_vs_ar1:.3f}" for r in beat.itertuples())
        surv = beat[beat["p_vs_ar1_holm"] < 0.05]
        sig = (f"{len(beat)} of {n_conf} configurations beat the history-only AR(1) at the 5% level ({names}); "
               + (f"none survives a Holm correction for the {n_conf} comparisons (smallest adjusted p = "
                  f"{beat['p_vs_ar1_holm'].min():.2f})." if surv.empty else
                  f"{len(surv)} survive a Holm correction for the {n_conf} comparisons."))
        if ("revenue only", "Kalman") in set(zip(beat["variant"], beat["filter"])):
            sig += (" The revenue-only state-space model is among them, so part of the gain comes from the weekly "
                    "state-space structure (firm mean, 13-week aggregation), not from the extra channels.")
    if allk < rev:
        fuse = (f"Adding the five other channels to revenue lowers the Kalman RMSE from {rev:.1f} to {allk:.1f} pp "
                f"(DM p = {p_fuse:.3f} against revenue only)")
        fuse += (", but the revenue-only state-space model starts behind the AR(1), so the fused nowcast only draws "
                 "level with it." if rev > ar and not (allk < ar and p_ar < 0.05) else ".")
    else:
        fuse = f"Adding the five other channels to revenue does not lower the Kalman RMSE ({allk:.1f} vs {rev:.1f} pp)."
    text = (f"Out of sample (releases 2019-2026, {int(g_('all channels', 'Kalman', 'n'))} firm-quarters, nowcast the "
            f"week before each first public disclosure), the all-channel Kalman nowcast of year-on-year revenue growth "
            f"has RMSE {allk:.1f} pp against {ar:.1f} pp for a history-only AR(1) (DM p = {p_ar:.3f}) and {rw:.1f} pp "
            f"for the random walk; revenue-only state-space {rev:.1f} pp. {fuse} The most useful single extra channel "
            f"is '{best_single['variant'][2:]}' ({best_single['rmse_pp']:.1f} pp). Heavy-tailed particle filter, all "
            f"channels: {g_('all channels', 'particle (Student-t channels)', 'rmse_pp'):.1f} pp; 80% intervals cover "
            f"{g_('all channels', 'Kalman', 'coverage80'):.0%} (Kalman) and "
            f"{g_('all channels', 'particle (Student-t channels)', 'coverage80'):.0%} (particle). With the revenue "
            f"channel alone both filters target the same posterior (revenue noise is Gaussian in both), so their "
            f"difference is pure particle approximation error: the particle nowcasts differ from the exact Kalman ones "
            f"by {approx_pp:.1f} pp (RMS) and score {pf_rev:.1f} pp against {rev:.1f} pp. The error is large because a "
            f"quarterly figure is a 13-week average published up to 16 weeks late, evaluated on states up to 28 weeks "
            f"back where the particles' ancestry has collapsed (E2)"
            + ("; that it lowered the RMSE here is not something the method promises: the exact posterior mean of "
               "the same model is the Kalman nowcast, so the gain is an accidental correlation between approximation "
               "error and model error in this sample. " if pf_rev < rev else ". ") + sig)
    return {"text": text, "S": S, "reg": reg, "metrics": {"rmse_all_kalman": allk, "rmse_ar1": ar, "rmse_rw": rw,
                                              "rmse_revenue_only_kalman": rev,
                                              "dm_p_all_vs_ar1": p_ar, "dm_p_all_vs_revenue_only": p_fuse,
                                              "rmse_all_pf": g_("all channels", "particle (Student-t channels)", "rmse_pp")}}


EXPERIMENT = Experiment(
    id="E8-demand", title="Demand strength of hardware and semiconductor makers",
    question="Does fusing industry production, peers' results, analyst revisions, Wikipedia attention and stock "
             "returns into a latent demand state nowcast reported revenue growth better than history alone?",
    data_class="historical",
    method="56 companies (formed 2015-12-31), weekly point-in-time channels with delays and mixed frequencies; "
           "revenue as first filed with the SEC (Compustat's stored values as a comparison); calibration 2005-2016; "
           "nowcasts the week before each 2019-2026 first public disclosure; Kalman and particle filters",
    expectation="Peers and industry data help a little; returns and attention add little; nothing replaces the "
                "company's own guidance (not in this data set).",
    run=run, tags=("demand", "nowcasting", "real-data", "mixed-frequency", "delayed-observations"))
