"""Check every stored daily close against two independent records on WRDS.

    python scripts/check_prices_wrds.py            # pull (cached under data/raw/wrds/price_check/) and compare
    python scripts/check_prices_wrds.py --offline  # compare from the cached pulls only

References
  * CRSP daily official closes (crsp.dsf_v2.dlyprc), 2002-2025, for the CRSP issue that the CRSP-Compustat link
    (crsp.ccmxpf_lnkhist) assigns to the stored Compustat issue (gvkey, primary US issue) on each date, so share
    classes are matched issue to issue (Alphabet's stored series is class A).
  * TAQ closing prices (WRDS intraday indicators, taqm_YYYY.wrds_iid_YYYY.cprc), September 2003 to date, under the
    symbol the TAQ-CRSP daily link (wrdsapps.taqmclink) gives that CRSP issue; after the link's last day the CRSP
    ticker of the day is used.  TAQ's closing price is derived from trades and can differ from the official close on
    days when the closing auction moves the price; CRSP decides those cases.

Needs a WRDS login (the same pgpass username as the rest of the pipeline; WRDS may ask for a Duo approval).
Only aggregate agreement is written to results/data_quality/compustat_vs_crsp_taq.csv; the row-level comparison
stays in data/derived/ because it contains licensed prices.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from marketpf.data import store  # noqa: E402

CACHE = store.data_dir() / "raw" / "wrds" / "price_check"
CRSP_END = pd.Timestamp("2025-12-31")      # last day of the CRSP daily file used here


def sec_tickers() -> dict:
    """gvkey -> the company's current ticker from its SEC filing index (cached by `fetch sec`); used only after
    CRSP's last day, to follow renames such as CommScope -> Vistance Networks (COMM -> VISN, January 2026)."""
    import json
    firms = pd.read_parquet(store.data_dir() / "raw" / "wrds" / "firms.parquet").drop_duplicates("gvkey")
    out = {}
    for gv, cik in zip(firms["gvkey"], firms["cik"]):
        if not isinstance(cik, str):
            continue
        path = store.data_dir() / "raw" / "sec" / f"submissions_{str(int(cik)).zfill(10)}.json"
        if path.exists():
            t = json.loads(path.read_text(encoding="utf-8")).get("tickers") or []
            if t:
                out[gv] = t[0]
    return out
OUT = REPO / "results" / "data_quality" / "compustat_vs_crsp_taq.csv"
TAQ_START, LAST_YEAR = 2003, 2026


def pull() -> None:
    from marketpf.data import wrds
    CACHE.mkdir(parents=True, exist_ok=True)
    firms = pd.read_parquet(store.data_dir() / "raw" / "wrds" / "firms.parquet").drop_duplicates("gvkey")
    t0 = time.time()
    print("connecting to WRDS (approve a Duo push if one arrives) ...", flush=True)
    con = wrds.connect()
    con.autocommit = True
    print(f"connected after {time.time() - t0:.0f}s", flush=True)
    q = lambda sql, params=None: pd.read_sql(sql, con, params=params)     # noqa: E731
    ccm = q("select gvkey, liid, lpermno, linkdt, linkenddt, linktype, linkprim from crsp.ccmxpf_lnkhist "
            "where gvkey = any(%(g)s) and linktype in ('LU', 'LC')", {"g": firms["gvkey"].tolist()})
    ccm.to_parquet(CACHE / "ccm_link.parquet", index=False)
    permnos = sorted(int(p) for p in ccm["lpermno"].dropna().unique())
    print(f"CCM links: {len(ccm)} rows, {len(permnos)} CRSP issues", flush=True)
    q("select permno, dlycaldt, dlyprc, dlyprcflg from crsp.dsf_v2 where permno = any(%(p)s) and dlycaldt >= '2002-01-01'",
      {"p": permnos}).to_parquet(CACHE / "crsp_dsf_v2.parquet", index=False)
    link = q("select date, sym_root, sym_suffix, permno, match_lvl from wrdsapps.taqmclink where permno = any(%(p)s)",
             {"p": permnos})
    link.to_parquet(CACHE / "taqmclink.parquet", index=False)
    names = q("select permno, namedt, nameenddt, ticker from crsp.stocknames where permno = any(%(p)s)", {"p": permnos})
    names.to_parquet(CACHE / "stocknames.parquet", index=False)
    roots = set(link["sym_root"].dropna()) | set(names["ticker"].dropna().str.split(".").str[0])
    roots |= {t.split(".")[0].split("-")[0] for t in sec_tickers().values()}
    roots = sorted(roots | {r[:4] for r in roots if len(r) == 5})     # TAQ stores e.g. GOOGL as root GOOG, suffix L
    frames = []
    for y in range(TAQ_START, LAST_YEAR + 1):
        frames.append(q(f"select date, sym_root, sym_suffix, cprc from taqm_{y}.wrds_iid_{y} where sym_root = any(%(r)s)",
                        {"r": roots}))
    pd.concat(frames, ignore_index=True).to_parquet(CACHE / "taq_iid.parquet", index=False)
    con.close()
    print(f"pulled in {time.time() - t0:.0f}s; disconnected", flush=True)


def _link_permno(stored: pd.DataFrame, ccm: pd.DataFrame, iid_of: dict) -> pd.Series:
    """CRSP permno of the stored issue on each date (CCM link valid that day; primary links first)."""
    ccm = ccm.copy()
    ccm["linkdt"] = pd.to_datetime(ccm["linkdt"])
    ccm["linkenddt"] = pd.to_datetime(ccm["linkenddt"]).fillna(pd.Timestamp("2099-12-31"))
    ccm["rank"] = ccm["linkprim"].map({"P": 0, "C": 1, "J": 2}).fillna(3)
    out = pd.Series(np.nan, index=stored.index)
    for gv, g in stored.groupby("gvkey"):
        links = ccm[(ccm["gvkey"] == gv) & (ccm["liid"] == iid_of.get(gv))].sort_values("rank")
        if links.empty:
            links = ccm[ccm["gvkey"] == gv].sort_values("rank")
        for row in links.itertuples():
            inside = g.index[(g["date"] >= row.linkdt) & (g["date"] <= row.linkenddt)]
            todo = inside[out.loc[inside].isna()]
            out.loc[todo] = row.lpermno
    return out


def compare() -> pd.DataFrame:
    firms = pd.read_parquet(store.data_dir() / "raw" / "wrds" / "firms.parquet").drop_duplicates("gvkey")
    iid_of = dict(zip(firms["gvkey"], firms["priusa"]))
    p = store.load_obs("prices")
    p = p[p["series"] == "close_unadj"][["entity", "source_time", "value"]].rename(columns={"entity": "gvkey", "value": "compustat"})
    p["date"] = p["source_time"].dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    p = p.drop(columns="source_time").reset_index(drop=True)
    p["permno"] = _link_permno(p, pd.read_parquet(CACHE / "ccm_link.parquet"), iid_of)

    crsp = pd.read_parquet(CACHE / "crsp_dsf_v2.parquet")
    crsp["date"] = pd.to_datetime(crsp["dlycaldt"])
    crsp["crsp"] = pd.to_numeric(crsp["dlyprc"], errors="coerce").abs()
    p = p.merge(crsp[["permno", "date", "crsp", "dlyprcflg"]], on=["permno", "date"], how="left")

    link = pd.read_parquet(CACHE / "taqmclink.parquet")
    link["date"] = pd.to_datetime(link["date"])
    link["sym_suffix"] = link["sym_suffix"].fillna("").astype(str)
    link = link.sort_values(["permno", "date", "match_lvl", "sym_suffix"]).drop_duplicates(["permno", "date"])
    p = p.merge(link[["permno", "date", "sym_root", "sym_suffix"]], on=["permno", "date"], how="left")
    last = link.sort_values("date").groupby("permno").tail(1).set_index("permno")
    names = pd.read_parquet(CACHE / "stocknames.parquet").dropna(subset=["ticker"])
    names["namedt"], names["nameenddt"] = pd.to_datetime(names["namedt"]), pd.to_datetime(names["nameenddt"])
    after = p["sym_root"].isna() & p["permno"].notna() & (p["date"] > p["permno"].map(last["date"]))
    for i in p.index[after]:
        perm, d = p.at[i, "permno"], p.at[i, "date"]
        n = names[names["permno"] == perm].sort_values("namedt")
        valid = n[(n["namedt"] <= d) & (n["nameenddt"] >= d)]
        tic = valid["ticker"].iat[-1] if len(valid) else (n["ticker"].iat[-1] if len(n) else None)
        root, suf = last.at[perm, "sym_root"], last.at[perm, "sym_suffix"]
        same = tic in (root, root + suf, f"{root}.{suf}")
        p.at[i, "sym_root"], p.at[i, "sym_suffix"] = (root, suf) if same else (tic, "")
    # issues the TAQ link does not cover at all (e.g. Comcast's CMCSA): CRSP's ticker of the day
    nolink = p["sym_root"].isna() & p["permno"].notna()
    for perm, idx in p[nolink].groupby("permno").groups.items():
        n = names[names["permno"] == perm].sort_values("namedt")
        if n.empty:
            continue
        d = p.loc[idx, "date"]
        pos = np.searchsorted(n["namedt"].values, d.values, side="right") - 1
        tick = np.where(pos >= 0, n["ticker"].values[np.clip(pos, 0, None)], None)
        p.loc[idx, "sym_root"] = [t.split(".")[0] if isinstance(t, str) else None for t in tick]
        p.loc[idx, "sym_suffix"] = ""
    taq = pd.read_parquet(CACHE / "taq_iid.parquet")
    taq["date"] = pd.to_datetime(taq["date"])
    taq["sym_suffix"] = taq["sym_suffix"].fillna("").astype(str)
    taq["taq"] = pd.to_numeric(taq["cprc"], errors="coerce")
    taq = taq.dropna(subset=["taq"]).drop_duplicates(["date", "sym_root", "sym_suffix"])
    p = p.merge(taq[["date", "sym_root", "sym_suffix", "taq"]], on=["date", "sym_root", "sym_suffix"], how="left")
    # the link and the indicator tables spell five-letter symbols differently (GOOGL vs root GOOG + suffix L)
    def fill(mask, root, suffix):
        if mask.any():
            a = p.loc[mask, ["date"]].assign(sym_root=root[mask].values, sym_suffix=suffix[mask].values)
            a = a.merge(taq[["date", "sym_root", "sym_suffix", "taq"]], on=["date", "sym_root", "sym_suffix"], how="left")
            p.loc[mask, "taq"] = a["taq"].values
    fill(p["taq"].isna() & (p["sym_root"].str.len() == 5) & (p["sym_suffix"] == ""), p["sym_root"].str[:4], p["sym_root"].str[4])
    # after CRSP's last day, a renamed company trades under its current SEC ticker
    cur = p["gvkey"].map(sec_tickers()).fillna("").str.split(".").str[0]
    late = p["taq"].isna() & (p["date"] > CRSP_END) & (cur != "") & (cur != p["sym_root"])
    fill(late, cur, pd.Series("", index=p.index))
    fill(p["taq"].isna() & late & (cur.str.len() == 5), cur.str[:4], cur.str[4:5])
    p["rel_crsp"] = p["compustat"] / p["crsp"] - 1
    p["rel_taq"] = p["compustat"] / p["taq"] - 1
    local = store.data_dir() / "derived"
    local.mkdir(parents=True, exist_ok=True)
    p.to_parquet(local / "compustat_vs_crsp_taq.parquet", index=False)
    return p


def summarize(p: pd.DataFrame) -> pd.DataFrame:
    rows = []
    has_c = p["crsp"].notna() & (p["crsp"] > 0)
    delist = p["crsp"].notna() & (p["crsp"] == 0)
    c = p.loc[has_c, "rel_crsp"].abs()
    rows.append({"reference": "CRSP official close", "period": f"{p.loc[has_c, 'date'].min():%Y-%m-%d} to {p.loc[has_c, 'date'].max():%Y-%m-%d}",
                 "company_days": int(has_c.sum()), "within_0.1pct": float((c <= 0.001).mean()),
                 "within_1pct": float((c <= 0.01).mean()), "over_1pct": int((c > 0.01).sum()), "over_5pct": int((c > 0.05).sum()),
                 "note": f"{int(delist.sum())} delisting days where CRSP records no price are left out"})
    has_t = p["taq"].notna()
    t = p.loc[has_t, "rel_taq"].abs()
    off = p[has_t & (p["rel_taq"].abs() > 0.01)]
    judged = off[off["crsp"].notna() & (off["crsp"] > 0)]
    comp_right = int(((judged["compustat"] / judged["crsp"] - 1).abs() <= 0.001).sum())
    taq_right = int(((judged["taq"] / judged["crsp"] - 1).abs() <= 0.001).sum())
    rows.append({"reference": "TAQ closing price", "period": f"{p.loc[has_t, 'date'].min():%Y-%m-%d} to {p.loc[has_t, 'date'].max():%Y-%m-%d}",
                 "company_days": int(has_t.sum()), "within_0.1pct": float((t <= 0.001).mean()),
                 "within_1pct": float((t <= 0.01).mean()), "over_1pct": int((t > 0.01).sum()), "over_5pct": int((t > 0.05).sum()),
                 "note": f"of the {len(off)} days over 1%: CRSP has {len(judged)}, equals Compustat on {comp_right}, TAQ on {taq_right}"})
    recent = p[has_t & (p["date"] >= "2025-01-01")]
    r = recent["rel_taq"].abs()
    rows.append({"reference": "TAQ closing price, 2025-2026 (after CRSP's last day)",
                 "period": f"{recent['date'].min():%Y-%m-%d} to {recent['date'].max():%Y-%m-%d}",
                 "company_days": int(len(recent)), "within_0.1pct": float((r <= 0.001).mean()),
                 "within_1pct": float((r <= 0.01).mean()), "over_1pct": int((r > 0.01).sum()), "over_5pct": int((r > 0.05).sum()),
                 "note": "max |difference| {:.2%}".format(float(r.max()))})
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true", help="compare from the cached pulls only")
    a = ap.parse_args()
    if not a.offline:
        pull()
    s = summarize(compare())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    s.to_csv(OUT, index=False, lineterminator="\n")
    pd.set_option("display.width", 220)
    print(s.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
