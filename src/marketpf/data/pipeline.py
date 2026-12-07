"""Fetch and build every real-data table, stage by stage (each stage caches and can be rerun on its own).

    python -m marketpf fetch universe   formation-date universes (fair-value panel, demand panel) -> config/*.json
    python -m marketpf fetch wrds       CRSP/Compustat/I-B-E-S pulls for both universes -> data/raw/wrds/*.parquet
    python -m marketpf fetch alfred     first-release industrial production by industry -> data/obs/industry.parquet
    python -m marketpf fetch wiki       monthly Wikipedia page views of the demand panel -> data/obs/alt_attention.parquet
    python -m marketpf fetch french     daily US market returns -> data/obs/market_return.parquet
    python -m marketpf build            WRDS raw tables -> observation tables in the common schema
    python -m marketpf fetch sec        first-reported SEC fundamentals (needs SEC_USER_AGENT) + Compustat comparison
    python -m marketpf fetch price_check  stored daily prices vs the S&P 500 (FRED), summary in results/data_quality/

Universes are formed with information available at the formation date (2015-12-31) and kept fixed afterwards,
including companies that were later acquired or delisted, so the test period (2019 on) has no survivorship bias.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from marketpf.data import alfred, open_sources, store, wrds
from marketpf.data.schema import make_obs, ny_to_utc

REPO = store.REPO
CONFIG = REPO / "config"
FORMATION = "2015-12-31"
DATA_START = "2002-01-01"
SHOWCASE_EXTRA = [("NVDA", 86580), ("NFLX", 89393), ("AAOI", 14145)]
DEMAND_NAICS = ["3341", "3342", "3344"]          # computers, communications equipment, semiconductors/components
INDUSTRY_SERIES = {"3341": "IPG3341S", "3342": "IPG3342S", "3344": "IPG3344S", "3345": "IPG3345S", "334": "IPG334S"}


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")


def universe() -> dict:
    con = wrds.connect()
    try:
        fv = wrds.top_market_cap(FORMATION, 50, con)
        extra = [p for _, p in SHOWCASE_EXTRA if p not in set(fv["permno"])]
        fv_l = wrds.links(list(fv["permno"]) + extra, FORMATION, con)
        fv_rows = fv[["permno", "ticker", "dlycap"]].merge(fv_l, on="permno", how="left")
        ex = fv_l[fv_l["permno"].isin(extra)].copy()
        ex["ticker"] = [dict((p, t) for t, p in SHOWCASE_EXTRA)[p] for p in ex["permno"]]
        ex["dlycap"] = np.nan
        fv_rows["panel"] = True
        ex["panel"] = False
        fv_all = pd.concat([fv_rows, ex], ignore_index=True)

        dm = wrds.sector_members(FORMATION, DEMAND_NAICS, 2000.0, con)
        aaoi = wrds.links([14145], FORMATION, con).assign(ticker="AAOI", dlycap=np.nan, permco=np.nan)
        dm_l = wrds.links(list(dm["permno"]), FORMATION, con)[["permno", "ibes_ticker", "cik", "priusa"]]
        dm = dm.merge(dm_l, on="permno", how="left")
        dm = pd.concat([dm, aaoi[[c for c in aaoi.columns if c in dm.columns or c == "ticker"]]], ignore_index=True)
        dm = dm.drop_duplicates("permno")
        dm["naics"] = dm["naics"].astype("string").fillna("334413")   # AAOI: optical transceivers (lasers) -> 3344
        dm["industry_naics"] = dm["naics"].str[:4]
    finally:
        con.close()
    # the committed universe keeps identifiers only (vendor market caps were used to select, not stored)
    drop = ["dlycap", "permco", "score"]
    fv_all = fv_all.drop(columns=[c for c in drop if c in fv_all.columns])
    dm = dm.drop(columns=[c for c in drop if c in dm.columns])
    out = {"formation_date": FORMATION,
           "rule": {"fair_value": "50 largest US common stocks by market cap on the formation date (CRSP), one share "
                                  "class per company, plus NVDA, NFLX, AAOI as showcases (panel=false)",
                    "demand": "Compustat NAICS 3341/3342/3344 with market cap >= $2bn on the formation date, plus AAOI"},
           "fair_value": fv_all.astype(object).where(fv_all.notna(), None).to_dict("records"),
           "demand": dm.astype(object).where(dm.notna(), None).to_dict("records")}
    _write_json(CONFIG / "universe.json", out)
    return out


def load_universe() -> dict:
    p = CONFIG / "universe.json"
    if not p.exists():
        raise FileNotFoundError("config/universe.json missing: run `python -m marketpf fetch universe`")
    return json.loads(p.read_text(encoding="utf-8"))


def pull_wrds() -> None:
    u = load_universe()
    firms = pd.DataFrame(u["fair_value"] + u["demand"]).drop_duplicates("gvkey")
    firms = firms[firms["gvkey"].notna()]
    con = wrds.connect()
    try:
        raw = store.raw_dir("wrds")
        if "priusa" not in firms.columns or firms["priusa"].isna().any():
            c = wrds.read_sql(f"select gvkey, priusa from comp.company where gvkey in {wrds._in(firms['gvkey'])}", con)
            firms = firms.drop(columns=["priusa"], errors="ignore").merge(c, on="gvkey", how="left")
        tickers = firms["ibes_ticker"].dropna().unique()
        jobs = {
            "secd": lambda: wrds.prices_daily(firms, DATA_START, con),
            "fundq": lambda: wrds.fundamentals_quarterly(firms["gvkey"], DATA_START, con),
            "ptg": lambda: wrds.price_targets(tickers, DATA_START, con),
            "eps_cons": lambda: wrds.eps_consensus(tickers, DATA_START, con=con),
            "eps_act": lambda: wrds.eps_actuals(tickers, DATA_START, con),
        }
        for name, fn in jobs.items():
            df = fn()
            store.save_frame(df, raw / f"{name}.parquet", f"wrds:{name}", "licensed")
            print(f"wrds {name}: {len(df):,} rows")
        store.save_frame(firms, raw / "firms.parquet", "wrds:links", "licensed")
    finally:
        con.close()


def build_wrds_observations() -> None:
    raw = store.raw_dir("wrds")
    firms = pd.read_parquet(raw / "firms.parquet")
    key = firms.set_index("gvkey")["ticker"].to_dict()
    ib2gv = firms.dropna(subset=["ibes_ticker"]).set_index("ibes_ticker")["gvkey"].to_dict()

    px = pd.read_parquet(raw / "secd.parquet")
    px = px[px["prccd"].notna() & px["ajexdi"].notna() & (px["ajexdi"] > 0)].copy()
    px["datadate"] = pd.to_datetime(px["datadate"])
    close = ny_to_utc(px["datadate"], 16, 0).values
    adj = px["prccd"].astype(float) / px["ajexdi"].astype(float)
    tri = px["prccd"].astype(float) * px["trfd"].astype(float).fillna(1.0) / px["ajexdi"].astype(float)
    base = dict(source="wrds.comp.secd", timestamp_basis="exchange_close", license="licensed")
    ref = px["gvkey"] + "/" + px["datadate"].dt.strftime("%Y-%m-%d")
    frames = [
        pd.DataFrame({"entity": px["gvkey"], "series": "adj_close", "channel": "price", "source_time": close,
                      "available_time": close, "value": adj.values, "unit": "USD (split-adjusted)", "source_ref": ref,
                      **base}),
        pd.DataFrame({"entity": px["gvkey"], "series": "total_return_index", "channel": "price_tr",
                      "source_time": close, "available_time": close, "value": tri.values, "unit": "index",
                      "source_ref": ref, **base}),
        pd.DataFrame({"entity": px["gvkey"], "series": "shares_out", "channel": "shares", "source_time": close,
                      "available_time": close, "value": px["cshoc"].astype(float).values,
                      "unit": "shares (unadjusted)", "source_ref": ref, **base}),
        pd.DataFrame({"entity": px["gvkey"], "series": "close_unadj", "channel": "price_unadj", "source_time": close,
                      "available_time": close, "value": px["prccd"].astype(float).values, "unit": "USD",
                      "source_ref": ref, **base}),
    ]
    store.save_obs(make_obs(pd.concat(frames, ignore_index=True)), "prices", "wrds.comp.secd", "licensed")

    fq = pd.read_parquet(raw / "fundq.parquet")
    fq = fq[fq["rdq"].notna()].copy()                    # no report date -> no availability timestamp -> unusable
    fq["datadate"] = pd.to_datetime(fq["datadate"]); fq["rdq"] = pd.to_datetime(fq["rdq"])
    fq = fq[fq["rdq"] >= fq["datadate"]]
    rows = []
    for col, unit in [("saleq", "USD m"), ("epspxq", "USD/share"), ("cshoq", "m shares"), ("ceqq", "USD m"),
                      ("dlcq", "USD m"), ("dlttq", "USD m"), ("niq", "USD m"), ("oibdpq", "USD m")]:
        sub = fq[fq[col].notna()]
        rows.append(pd.DataFrame({
            "entity": sub["gvkey"], "series": col, "channel": "fundamental", "source_time": ny_to_utc(sub["datadate"]).values,
            "available_time": ny_to_utc(sub["rdq"]).values, "value": sub[col].astype(float).values, "unit": unit,
            "source": "wrds.comp.fundq", "source_ref": sub["gvkey"] + "/" + sub["datadate"].dt.strftime("%Y-%m-%d"),
            "timestamp_basis": "compustat_rdq", "license": "licensed"}))
    store.save_obs(make_obs(pd.concat(rows, ignore_index=True)), "fundamentals", "wrds.comp.fundq", "licensed")

    pt = pd.read_parquet(raw / "ptg.parquet")
    pt = pt[(pt["curr"] == "USD") & pt["medptg"].notna()].copy()
    pt["statpers"] = pd.to_datetime(pt["statpers"])
    pt["entity"] = pt["ticker"].map(ib2gv)
    pt = pt[pt["entity"].notna()]
    t_obs = []
    for col in ["medptg", "meanptg", "numest", "stdev"]:
        t_obs.append(pd.DataFrame({
            "entity": pt["entity"], "series": col, "channel": "analyst_target",
            "source_time": ny_to_utc(pt["statpers"]).values, "available_time": ny_to_utc(pt["statpers"]).values,
            "value": pt[col].astype(float).values, "unit": "USD/share" if col != "numest" else "count",
            "source": "wrds.ibes.ptgsumu", "source_ref": pt["ticker"] + "/" + pt["statpers"].dt.strftime("%Y-%m-%d"),
            "timestamp_basis": "ibes_statpers", "license": "licensed"}))
    store.save_obs(make_obs(pd.concat(t_obs, ignore_index=True)), "analyst_targets", "wrds.ibes.ptgsumu", "licensed")

    ec = pd.read_parquet(raw / "eps_cons.parquet")
    ec = ec[ec["meanest"].notna()].copy()
    ec["statpers"] = pd.to_datetime(ec["statpers"]); ec["fpedats"] = pd.to_datetime(ec["fpedats"])
    ec["entity"] = ec["ticker"].map(ib2gv)
    ec = ec[ec["entity"].notna()]
    e_obs = pd.DataFrame({
        "entity": ec["entity"], "series": "eps_fpi" + ec["fpi"].astype(str) + ":" + ec["fpedats"].dt.strftime("%Y-%m-%d"),
        "channel": "analyst_eps", "source_time": ny_to_utc(ec["statpers"]).values,
        "available_time": ny_to_utc(ec["statpers"]).values, "value": ec["meanest"].astype(float).values,
        "unit": "USD/share", "source": "wrds.ibes.statsumu_epsus",
        "source_ref": ec["ticker"] + "/" + ec["statpers"].dt.strftime("%Y-%m-%d") + "/fpi" + ec["fpi"].astype(str),
        "timestamp_basis": "ibes_statpers", "license": "licensed"})
    store.save_obs(make_obs(e_obs), "analyst_eps", "wrds.ibes.statsumu_epsus", "licensed")

    ea = pd.read_parquet(raw / "eps_act.parquet")
    ea = ea[ea["value"].notna() & ea["anndats"].notna()].copy()
    ea["pends"] = pd.to_datetime(ea["pends"]); ea["anndats"] = pd.to_datetime(ea["anndats"])
    tm = pd.to_timedelta(ea["anntims"].fillna("23:59:00").astype(str))
    avail = (ea["anndats"] + tm).dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="shift_forward")
    ea["entity"] = ea["ticker"].map(ib2gv)
    ok = ea["entity"].notna() & avail.notna()
    # I/B/E/S PENDS is the calendar month-end of the fiscal period; for 52/53-week fiscal years (e.g. PepsiCo) the
    # true period end is up to four weeks earlier and the release can precede PENDS.  Cap the period date at the
    # announcement date so that source_time <= available_time holds by construction (no look-ahead either way).
    src = ny_to_utc(ea["pends"]).dt.tz_convert("UTC")
    av = avail.dt.tz_convert("UTC")
    src = src.where(src <= av, av)
    a_obs = pd.DataFrame({
        "entity": ea.loc[ok, "entity"], "series": "eps_actual", "channel": "eps_actual",
        "source_time": src[ok].values, "available_time": av[ok].values,
        "value": ea.loc[ok, "value"].astype(float).values, "unit": "USD/share", "source": "wrds.ibes.actu_epsus",
        "source_ref": ea.loc[ok, "ticker"] + "/" + ea.loc[ok, "pends"].dt.strftime("%Y-%m-%d"),
        "timestamp_basis": "ibes_announcement", "license": "licensed"})
    store.save_obs(make_obs(a_obs), "eps_actuals", "wrds.ibes.actu_epsus", "licensed")
    print("built: prices, fundamentals, analyst_targets, analyst_eps, eps_actuals for", len(key), "firms")


def fetch_alfred() -> None:
    frames = []
    for naics, sid in INDUSTRY_SERIES.items():
        fr = alfred.first_releases(sid, start="2005-01-01")
        frames.append(alfred.to_observations(fr, channel="industry", entity=f"NAICS{naics}"))
        print(f"alfred {sid}: {len(fr)} periods, first vintage {fr['vintage_date'].min().date()}")
    store.save_obs(pd.concat(frames, ignore_index=True), "industry", "alfred", "open",
                   "first-release industrial production indexes (Federal Reserve G.17) by NAICS industry")


def fetch_wiki() -> None:
    mapping_path = CONFIG / "wikipedia_articles.json"
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    frames = []
    for gvkey, titles in mapping.items():
        titles = [titles] if isinstance(titles, str) else list(titles or [])
        parts = [open_sources.wiki_monthly(t) for t in titles]
        parts = [p for p in parts if len(p)]
        if not parts:
            continue
        # renamed articles: views of the old and the new title are summed month by month
        df = pd.concat(parts).groupby("month", as_index=False)["views"].sum()
        df["article"] = " + ".join(titles)
        frames.append(open_sources.wiki_observations(df, gvkey))
    store.save_obs(pd.concat(frames, ignore_index=True), "alt_attention", "wikimedia", "open",
                   "monthly English-Wikipedia page views (agent=user) of each company's article")


def fetch_french() -> None:
    df = open_sources.french_daily(refresh=True)
    store.save_obs(open_sources.french_observations(df), "market_return", "french", "open",
                   "Ken French data library: daily Mkt-RF + RF (value-weighted US market)")
    print(f"french: {len(df):,} days, {df['date'].min().date()} .. {df['date'].max().date()}")


def fetch_sec() -> None:
    """First-reported revenue and net income from EDGAR XBRL for both panels, and a comparison with Compustat."""
    from marketpf.data import sec
    u = load_universe()
    firms = pd.DataFrame(u["fair_value"] + u["demand"]).drop_duplicates("gvkey")
    firms = firms[firms["gvkey"].notna() & firms["cik"].notna()]
    obs, log = sec.build_observations(firms)
    store.save_obs(obs, "fundamentals_sec", "sec.companyfacts", "open",
                   "first-reported quarterly revenue and net income (XBRL), available at filing acceptance")
    log.to_csv(store.raw_dir("sec") / "build_log.csv", index=False)
    rev = log[log["series"] == "revenue"]
    print(f"sec: {len(firms)} companies, revenue for {int((rev['quarters'] > 0).sum())}, "
          f"{int(rev['quarters'].sum())} quarters ({int(rev.get('derived_q4', pd.Series(dtype=float)).sum())} derived Q4)")
    sec_quality(obs)


def sec_quality(obs: pd.DataFrame | None = None) -> None:
    """Compare the stored SEC first prints with Compustat (reads data/obs only; rewrites nothing in it)."""
    u = load_universe()
    firms = pd.DataFrame(u["fair_value"] + u["demand"]).drop_duplicates("gvkey")
    firms = firms[firms["gvkey"].notna() & firms["cik"].notna()]
    if obs is None:
        obs = store.load_obs("fundamentals_sec")
    if store.available("fundamentals"):
        cmp = compare_with_compustat(obs)
        fin = set(firms.loc[firms["naics"].astype(str).str.startswith("52"), "gvkey"])
        cmp["financial"] = cmp["entity"].isin(fin)        # banks/insurers: XBRL and Compustat define revenue differently
        cmp["ticker"] = cmp["entity"].map(dict(zip(firms["gvkey"], firms["ticker"])))
        # row level stays local: SEC value x (1 + rel_diff) would reproduce Compustat's licensed values
        local = store.data_dir() / "derived"
        local.mkdir(parents=True, exist_ok=True)
        cmp.to_parquet(local / "sec_vs_compustat_revenue.parquet", index=False)
        out = REPO / "results" / "data_quality"
        out.mkdir(parents=True, exist_ok=True)
        for old in out.glob("sec_vs_compustat_revenue.csv"):
            old.unlink()
        summary = sec_comparison_summary(cmp)
        summary["overall"].to_csv(out / "sec_vs_compustat_summary.csv", index=False, lineterminator="\n")
        summary["by_year"].to_csv(out / "sec_vs_compustat_by_year.csv", index=False, lineterminator="\n")
        summary["by_company"].to_csv(out / "sec_vs_compustat_by_company.csv", index=False, lineterminator="\n")
        d = cmp.loc[~cmp["financial"], "rel_diff"].abs()
        print(f"sec vs compustat revenue (non-financial): {len(d)} matched quarters; |diff| <= 0.5%: "
              f"{(d <= 0.005).mean():.1%}, <= 2%: {(d <= 0.02).mean():.1%}, > 5%: {(d > 0.05).mean():.1%}")


def sec_comparison_summary(cmp: pd.DataFrame) -> dict:
    """Aggregate agreement statistics (publishable; no row-level values)."""
    def stats_(g):
        d = g["rel_diff"].abs()
        return pd.Series({"quarters": int(len(g)), "share_within_0.5pct": float((d <= 0.005).mean()),
                          "share_within_2pct": float((d <= 0.02).mean()), "share_above_5pct": float((d > 0.05).mean()),
                          "median_filing_lag_vs_report_date_days": float(g["sec_lag_days_vs_rdq"].median()),
                          "share_derived_q4": float(g["derived"].fillna("").astype(str).str.len().gt(0).mean())})
    grp = cmp.assign(group=np.where(cmp["financial"], "banks and insurers", "non-financial"))
    overall = grp.groupby("group").apply(stats_, include_groups=False).reset_index()
    nf = grp[~grp["financial"]].assign(year=lambda x: x["period_end"].str[:4])
    by_year = nf.groupby("year").apply(stats_, include_groups=False).reset_index()
    by_company = grp.groupby(["ticker", "group"]).apply(stats_, include_groups=False).reset_index()
    by_company = by_company.sort_values(["share_above_5pct", "ticker"], ascending=[False, True])
    out = {"overall": overall, "by_year": by_year, "by_company": by_company}
    for df in out.values():
        df["quarters"] = df["quarters"].astype(int)
    return out


def compare_with_compustat(sec_obs: pd.DataFrame) -> pd.DataFrame:
    """Match first-reported SEC revenue with Compustat saleq by company and period end (within 10 days)."""
    comp = store.load_obs("fundamentals")
    c = comp[comp["series"] == "saleq"][["entity", "source_time", "value", "available_time"]].rename(
        columns={"value": "compustat", "available_time": "compustat_available"})
    s = sec_obs[sec_obs["series"] == "revenue"][["entity", "source_time", "value", "available_time", "vintage"]].rename(
        columns={"value": "sec_first_reported", "available_time": "sec_available", "vintage": "derived"})
    c["entity"] = c["entity"].astype(object).astype(str)       # the two tables use different string dtypes
    s["entity"] = s["entity"].astype(object).astype(str)
    m = pd.merge_asof(s.sort_values("source_time"), c.sort_values("source_time"), on="source_time", by="entity",
                      tolerance=pd.Timedelta(days=10), direction="nearest").dropna(subset=["compustat"])
    m["rel_diff"] = m["compustat"] / m["sec_first_reported"] - 1.0
    m["sec_lag_days_vs_rdq"] = (m["sec_available"] - m["compustat_available"]).dt.total_seconds() / 86400
    m["period_end"] = m["source_time"].dt.strftime("%Y-%m-%d")
    return m[["entity", "period_end", "rel_diff", "sec_lag_days_vs_rdq", "derived"]]


SP500_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500"
PRICE_FLAG_GAP = 0.03          # flag a day when the panel's median return and the index return differ by > 3 pp


def panel_vs_index(adj_close: pd.DataFrame, index_level: pd.Series, min_firms: int = 20,
                   flag_gap: float = PRICE_FLAG_GAP) -> tuple[dict, pd.DataFrame]:
    """Compare the cross-sectional median daily log return of a price panel (dates x companies, split-adjusted)
    with an index's daily log return.  A large panel of large caps tracks the index closely; a vendor-wide error
    (a stale day, a missed adjustment) shows up as a day where the two part.  Returns summary statistics and the
    per-day comparison."""
    r = np.log(adj_close.sort_index()).diff()
    n = r.notna().sum(axis=1)
    med = r.median(axis=1)[n >= min_firms]
    idx = np.log(index_level.sort_index()).diff().dropna()
    j = pd.concat([med.rename("panel_median"), idx.rename("index"), n.rename("n_firms")], axis=1, join="inner").dropna()
    j["gap"] = j["panel_median"] - j["index"]
    j["flag"] = j["gap"].abs() > flag_gap
    worst = j["gap"].abs().idxmax() if len(j) else None
    summary = {"first_day": str(j.index.min().date()) if len(j) else None,
               "last_day": str(j.index.max().date()) if len(j) else None, "days": int(len(j)),
               "correlation": float(j["panel_median"].corr(j["index"])) if len(j) > 2 else float("nan"),
               "sign_agreement": float((np.sign(j["panel_median"]) == np.sign(j["index"])).mean()) if len(j) else float("nan"),
               "median_abs_gap": float(j["gap"].abs().median()) if len(j) else float("nan"),
               "p99_abs_gap": float(j["gap"].abs().quantile(0.99)) if len(j) else float("nan"),
               "max_abs_gap": float(j["gap"].abs().max()) if len(j) else float("nan"),
               "max_gap_day": str(worst.date()) if worst is not None else None,
               "flagged_days": int(j["flag"].sum()), "flag_rule": f"|panel median - index| > {flag_gap:.0%} in one day"}
    return summary, j


def price_check() -> None:
    """Market-level check of the stored daily prices against the S&P 500 (FRED download, no key needed).

    Only the summary is written to results/data_quality/ (the per-day comparison, which contains index returns,
    stays in data/derived/: S&P index data may not be redistributed).  Flagged days need a look at the source."""
    import io

    from marketpf.data.http import cached_get
    sp = pd.read_csv(io.BytesIO(cached_get(SP500_URL, "fred", suffix=".csv", refresh=True)))
    sp.columns = ["date", "sp500"]
    sp["sp500"] = pd.to_numeric(sp["sp500"], errors="coerce")
    sp = sp.dropna().assign(date=lambda x: pd.to_datetime(x["date"])).set_index("date")["sp500"]
    p = store.load_obs("prices")
    p = p[p["series"] == "adj_close"]
    p = p.assign(date=p["source_time"].dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize())
    wide = p.pivot_table(index="date", columns="entity", values="value", aggfunc="last")
    summary, per_day = panel_vs_index(wide, sp)
    local = store.data_dir() / "derived"
    local.mkdir(parents=True, exist_ok=True)
    per_day.to_parquet(local / "prices_vs_sp500.parquet")
    out = REPO / "results" / "data_quality"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([summary]).to_csv(out / "prices_vs_sp500_summary.csv", index=False, lineterminator="\n")
    print(f"prices vs S&P 500: {summary['days']} days {summary['first_day']}..{summary['last_day']}, correlation "
          f"{summary['correlation']:.3f}, largest gap {summary['max_abs_gap']:.2%} on {summary['max_gap_day']}, "
          f"flagged days {summary['flagged_days']}")
    if summary["flagged_days"]:
        print("flagged:", [str(d.date()) for d in per_day.index[per_day["flag"]]])


STAGES = {"universe": universe, "wrds": pull_wrds, "alfred": fetch_alfred, "wiki": fetch_wiki, "french": fetch_french,
          "build": build_wrds_observations, "sec": fetch_sec, "sec_quality": sec_quality, "price_check": price_check}
