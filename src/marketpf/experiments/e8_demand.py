"""E8. Demand strength of 56 US hardware and semiconductor makers: does fusing six channels nowcast revenue?

The demand state is latent, but each quarter it is revealed (almost) exactly by reported revenue growth.  That
makes this the cleanest real-data test of channel fusion: one week before each revenue release, how well does the
filter's posterior predict the reported year-on-year growth?

Universe: Compustat NAICS 3341/3342/3344 with market cap >= $2bn on 2015-12-31 (survivorship-free: acquired and
delisted companies stay in until their last report) plus AAOI.  Channels: see apps/demand.py.  All observations
enter at their availability time (RDQ, ALFRED vintage, STATPERS, page-view month end + 2 days, weekly close).

Design
  * Calibration on 2005-2016 only (Wikipedia channel on 2016-07 .. 2018-12, the first window with YoY data):
    pooled AR(1) of quarterly growth (firm means), pooled regressions of each channel on growth or its change.
  * Filters: exact Kalman filter for each channel set; Student-t-noise particle filter for the full set.
  * Test: every release from 2019-01 to 2026-11; nowcast made at the weekly step before the release.
  * Baselines: random walk (last reported YoY growth) and a history-only AR(1).
  * Scores: RMSE / MAE in percentage points, CRPS (Gaussian approximation), 80% coverage, Diebold-Mariano on
    quarter-averaged squared-error differences against the AR(1).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from marketpf.apps import demand as dm
from marketpf.apps.panel import PanelStore, step_of, weekly_grid
from marketpf.core.bootstrap import BootstrapFilter
from marketpf.core.diagnostics import crps_gaussian, diebold_mariano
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


def build_inputs(ctx: Context, quick: bool):
    u = load_universe()
    firms = pd.DataFrame(u["demand"])
    firms = firms[firms["gvkey"].notna()].drop_duplicates("gvkey")
    if quick:
        firms = firms[firms["ticker"].isin(["INTC", "TXN", "NVDA", "AMD", "MU", "ADI", "CSCO", "JNPR", "ANET",
                                            "CIEN", "AAOI", "MCHP", "ON", "HPQ", "NTAP", "WDC"])]
    grid = weekly_grid(GRID_START, GRID_END)
    T = len(grid)
    ps = PanelStore()
    ind = store.load_obs("industry")
    alt = store.load_obs("alt_attention")
    aeps = store.load_obs("analyst_eps")
    mret = store.load_obs("market_return")
    for n, src, lic, basis in [("fundamentals", "WRDS Compustat fundq", "licensed", "compustat_rdq"),
                               ("prices", "WRDS Compustat secd", "licensed", "exchange_close"),
                               ("analyst_eps", "WRDS I/B/E/S statsumu_epsus", "licensed", "ibes_statpers"),
                               ("industry", "ALFRED first releases", "open", "alfred_vintage"),
                               ("alt_attention", "Wikimedia pageviews", "open", "wikimedia_monthly"),
                               ("market_return", "Ken French", "open", "french_library")]:
        ctx.use_data(n, store.obs_path(n), src, lic, basis)
    mk = step_of(mret["available_time"], grid)
    mkt_week = pd.Series(mret["value"].values).groupby(mk).sum().reindex(range(T)).to_numpy(dtype=float, copy=True)
    last_mkt = int(np.max(mk[mk < T])) if np.any(mk < T) else -1
    mkt_week[last_mkt + 1:] = np.nan                    # no market return after the French file ends

    data = {}
    for r in firms.itertuples():
        q = ps.quarterly(r.gvkey, "saleq")
        if len(q) < 12:
            continue
        ev = yoy_events(q)
        if len(ev) < 12:
            continue
        ev["k_avail"] = step_of(ev["available"], grid)
        ev["k_end"] = step_of(ev["period_end"], grid)
        ev["delay"] = ev["k_avail"] - ev["k_end"]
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
    grid, data, ind_ev, alt_ev, an_ev = build_inputs(ctx, ctx.quick)
    T = len(grid)
    times = grid.tz_convert("America/New_York").tz_localize(None)
    Q = quarterly_table(grid, data, ind_ev, alt_ev, an_ev)
    cal, reg = calibrate(Q)
    ctx.table("calibration_regressions", reg)
    P = cal["params"]
    ctx.notes.append("Model revision recorded before the full run: in the development run (quick mode, 16 companies) "
                     "the peers channel used the quarterly residual sd for every weekly peer median, which counts the "
                     "same quarter several times (RMSE 15.7 pp vs 13.7 revenue-only). Its noise is now inflated by "
                     "sqrt(mean reporting weeks per quarter) measured on the training window, as for the monthly channels.")
    ctx.config = {"train": TRAIN, "alt_train": ALT_TRAIN, "test_start": TEST_START, "firms": len(data), "params": P}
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
        # releases in the test window and their origins (the weekly step before the release step)
        rel = ev[(ev["k_avail"] >= test0) & (ev["k_avail"] < T) & (ev["delay"].between(1, 16))].copy()
        if rel.empty:
            continue
        first = int(max(0, ev["k_end"].min() - 13))
        model = dm.build_model(base)
        origins = {int(r.k_avail) - 1: dm.nowcast_lags(int(r.delay)) for r in rel.itertuples()}
        prev_g = {}
        evs = ev.sort_values("k_avail")
        for r in rel.itertuples():
            known = evs[evs["k_avail"] < r.k_avail]
            prev_g[int(r.k_avail)] = float(known["g"].iloc[-1]) if len(known) else np.nan
        for vname, ch in VARIANTS.items():
            y = dm.assemble(T, events, model, ch)[first:]
            kf = kalman_filter(y, model.linear_gaussian())
            n = model.process.dim
            for r in rel.itertuples():
                o = int(r.k_avail) - 1 - first
                lags = dm.nowcast_lags(int(r.delay))
                h = np.zeros(kf.mean.shape[1])
                for l in lags:
                    h[l * n] += 1 / 13
                m = float(h @ kf.mean[o]); s = math.sqrt(max(float(h @ kf.cov[o] @ h), 1e-12) + base.rev_scale ** 2)
                rows.append({"ticker": d["ticker"], "gvkey": gv, "period_end": r.period_end, "release": r.available,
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
                    o = int(r.k_avail) - 1 - first
                    m = res.functionals["nowcast"]["mean"][o]; s = res.functionals["nowcast"]["sd"][o]
                    rows.append({"ticker": d["ticker"], "gvkey": gv, "period_end": r.period_end, "release": r.available,
                                 "variant": vname, "filter": "particle (Student-t channels)", "nowcast": float(m),
                                 "sd": float(math.sqrt(s ** 2 + base.rev_scale ** 2)), "actual": float(r.g)})
                if vname == "all channels" and d["ticker"] in ("AAOI", "NVDA", "INTC", "CSCO", "MU", "ANET"):
                    track[d["ticker"]] = {"firm": d["ticker"], "kalman_mean": kf.mean[:, 0], "kalman_sd": kf.sd[:, 0],
                                          "first": first}
        sd_ar = math.sqrt(P["sigma_w"] ** 2 / (1 - P["rho_w"] ** 2) * (1 - P["rho_q"] ** 2))
        for r in rel.itertuples():
            g0 = prev_g[int(r.k_avail)]
            rows.append({"ticker": d["ticker"], "gvkey": gv, "period_end": r.period_end, "release": r.available,
                         "variant": "random walk (last YoY)", "filter": "baseline", "nowcast": g0,
                         "sd": math.sqrt(2) * sd_ar, "actual": float(r.g)})
            rows.append({"ticker": d["ticker"], "gvkey": gv, "period_end": r.period_end, "release": r.available,
                         "variant": "AR(1), history only", "filter": "baseline", "nowcast": mu + P["rho_q"] * (g0 - mu),
                         "sd": sd_ar, "actual": float(r.g)})
    F = pd.DataFrame(rows).dropna(subset=["nowcast", "actual"])
    F["err"] = F["nowcast"] - F["actual"]
    F["crps"] = crps_gaussian(F["nowcast"], F["sd"], F["actual"])
    F["cov80"] = (np.abs(F["err"]) <= 1.2816 * F["sd"]).astype(float)
    ctx.table("nowcasts", F[["ticker", "period_end", "release", "variant", "filter", "nowcast", "sd", "actual", "err"]])
    S = F.groupby(["variant", "filter"]).agg(n=("err", "size"), rmse_pp=("err", lambda e: 100 * math.sqrt(np.mean(e ** 2))),
                                             mae_pp=("err", lambda e: 100 * np.mean(np.abs(e))), crps_pp=("crps", lambda c: 100 * c.mean()),
                                             coverage80=("cov80", "mean")).reset_index()
    base_err = F[F["variant"] == "AR(1), history only"].set_index(["gvkey", "period_end"])["err"]
    dms = []
    for (v, f), g in F.groupby(["variant", "filter"]):
        a = g.set_index(["gvkey", "period_end"])["err"]
        j = pd.concat([a, base_err], axis=1, keys=["a", "b"]).dropna()
        qtr = pd.to_datetime(j.index.get_level_values("period_end")).to_period("Q")
        d = (j["a"] ** 2 - j["b"] ** 2).groupby(qtr).mean().sort_index()
        r = diebold_mariano(d.values, np.zeros(len(d)), h=2)
        dms.append({"variant": v, "filter": f, "dm_t_vs_ar1": r.get("dm_stat"), "p_vs_ar1": r.get("p_value"),
                    "msfe_diff_vs_ar1": r.get("mean_diff")})
    S = S.merge(pd.DataFrame(dms), on=["variant", "filter"], how="left").sort_values("rmse_pp")
    ctx.table("scores", S)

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
    ctx.summary = {"scores": S.to_dict("records"), "calibration": reg.to_dict("records"), "n_firms": len(data)}
    text = (f"Out of sample (releases 2019-2026, {int(g_('all channels', 'Kalman', 'n'))} firm-quarters), the "
            f"all-channel Kalman nowcast of year-on-year revenue growth has RMSE {allk:.1f} pp against {ar:.1f} pp for a "
            f"history-only AR(1) (DM p = {g_('all channels', 'Kalman', 'p_vs_ar1'):.3f}) and {rw:.1f} pp for the random "
            f"walk; revenue-only state-space {rev:.1f} pp. The most useful single extra channel is "
            f"'{best_single['variant'][2:]}' ({best_single['rmse_pp']:.1f} pp). Heavy-tailed particle filter, all channels: "
            f"{g_('all channels', 'particle (Student-t channels)', 'rmse_pp'):.1f} pp; 80% intervals cover "
            f"{g_('all channels', 'Kalman', 'coverage80'):.0%} (Kalman) and "
            f"{g_('all channels', 'particle (Student-t channels)', 'coverage80'):.0%} (particle). With the revenue "
            f"channel alone both filters target the same posterior, so their difference is pure particle approximation "
            f"error: the particle nowcasts differ from the exact Kalman ones by {approx_pp:.1f} pp (RMS) and score "
            f"{g_('revenue only', 'particle (Student-t channels)', 'rmse_pp'):.1f} pp against {rev:.1f} pp. The error is "
            f"large because a quarterly figure is a 13-week average published up to 16 weeks late, evaluated on states "
            f"up to 28 weeks back where the particles' ancestry has collapsed (E2); that it lowered the RMSE in this "
            f"sample is luck, not a property of the method. No configuration beats the history-only AR(1) at the 5% "
            f"level (best p = {S['p_vs_ar1'].min():.2f}).")
    return {"text": text, "metrics": {"rmse_all_kalman": allk, "rmse_ar1": ar, "rmse_rw": rw,
                                      "dm_p_all_vs_ar1": g_("all channels", "Kalman", "p_vs_ar1"),
                                      "rmse_all_pf": g_("all channels", "particle (Student-t channels)", "rmse_pp")}}


EXPERIMENT = Experiment(
    id="E8-demand", title="Demand strength of hardware and semiconductor makers",
    question="Does fusing industry production, peers' results, analyst revisions, Wikipedia attention and stock "
             "returns into a latent demand state nowcast reported revenue growth better than history alone?",
    data_class="historical",
    method="56 companies (formed 2015-12-31), weekly point-in-time channels with delays and mixed frequencies; "
           "calibration 2005-2016; nowcasts one week before each 2019-2026 release; Kalman and particle filters",
    expectation="Peers and industry data help a little; returns and attention add little; nothing replaces the "
                "company's own guidance (not in this data set).",
    run=run, tags=("demand", "nowcasting", "real-data", "mixed-frequency", "delayed-observations"))
