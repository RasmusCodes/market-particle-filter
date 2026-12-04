"""SEC EDGAR XBRL: quarterly fundamentals as FIRST REPORTED, available from the filing's acceptance time.

Why: Compustat stores the latest version of each quarterly figure, so a value used "as of" 2019 may contain a
restatement published in 2021.  EDGAR's companyfacts API keeps every fact *per filing*: the same quarter appears in
the original 10-Q and again, possibly restated, as a comparative in later filings.  Taking each period's value from
the earliest filing that reports it gives the number the market actually saw, and the filing's acceptance timestamp
(submissions API, to the second) says exactly when.

Rules
  * revenue tag priority per period, among the facts of the first filing: Revenues, RevenueFromContractWithCustomer
    ExcludingAssessedTax, SalesRevenueNet, RevenueFromContractWithCustomerIncludingAssessedTax, SalesRevenueGoodsNet,
    RevenuesNetOfInterestExpense; net income: NetIncomeLoss, ProfitLoss.
  * revenue facts that are zero or negative are ignored (pre-merger holding-company shells report zero revenue).
  * quarters are 80-100-day durations.  A fiscal fourth quarter that no filing tags separately is derived as
    first-reported fiscal year (10-K) minus the first-reported nine-month year-to-date (third-quarter 10-Q), available
    at the 10-K's acceptance; derived values that are non-positive revenue or more than four times the average of the
    other three quarters are dropped as basis breaks.
  * year-on-year revenue growth "like for like": the current filing's own comparative figure for the year-ago quarter
    (same accession), so restated bases (discontinued operations, accounting changes) are compared with each other.

Access: data.sec.gov requires a User-Agent that identifies the requester.  It is read from the environment variable
SEC_USER_AGENT at run time and is never written to any file, log or result (the repository documents only the
variable's name).  Requests are spaced to stay well under SEC's 10-per-second limit and cached under data/raw/sec/.
"""
from __future__ import annotations

import json
import os
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from marketpf.data.schema import make_obs, ny_to_utc
from marketpf.data.store import raw_dir

REVENUE_TAGS = ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueGoodsNet",
                "RevenuesNetOfInterestExpense"]
NET_INCOME_TAGS = ["NetIncomeLoss", "ProfitLoss"]
FORMS = {"10-Q", "10-K", "10-KT", "10-Q/A", "10-K/A", "10-KT/A"}
_last = [0.0]


def user_agent() -> str:
    ua = os.environ.get("SEC_USER_AGENT", "").strip()
    if not ua:
        raise RuntimeError("SEC data needs a declared User-Agent: set the environment variable SEC_USER_AGENT "
                           "(read at run time only; see docs/DATA.md)")
    return ua


def sec_json(url: str, name: str, refresh: bool = False, min_interval: float = 0.15) -> dict:
    path: Path = raw_dir("sec") / name
    if path.exists() and not refresh:
        return json.loads(path.read_text(encoding="utf-8"))
    for attempt in range(5):
        wait = _last[0] + min_interval - time.time()
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        try:
            r = requests.get(url, headers={"User-Agent": user_agent(), "Accept-Encoding": "gzip, deflate"}, timeout=60)
        except requests.RequestException:
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 404:
            return {}
        if r.status_code in (403, 429) or r.status_code >= 500:
            time.sleep(min(30, 3 * 2 ** attempt))
            continue
        r.raise_for_status()
        path.write_text(r.text, encoding="utf-8")
        return r.json()
    raise RuntimeError(f"SEC request failed after retries: {url.split('?')[0]}")


def cik10(cik) -> str:
    return str(int(str(cik))).zfill(10)


def acceptance_times(cik) -> pd.DataFrame:
    """accession -> form, filing date, acceptance time (UTC) for every filing, including the older-filings pages."""
    c = cik10(cik)
    sub = sec_json(f"https://data.sec.gov/submissions/CIK{c}.json", f"submissions_{c}.json")
    if not sub:
        return pd.DataFrame(columns=["accn", "form", "filingDate", "acceptance"])
    pages = [sub.get("filings", {}).get("recent", {})]
    for f in sub.get("filings", {}).get("files", []):
        pages.append(sec_json(f"https://data.sec.gov/submissions/{f['name']}", f["name"]))
    rows = []
    for p in pages:
        if not p:
            continue
        rows.append(pd.DataFrame({"accn": p.get("accessionNumber", []), "form": p.get("form", []),
                                  "filingDate": p.get("filingDate", []), "acceptance": p.get("acceptanceDateTime", [])}))
    df = pd.concat(rows, ignore_index=True).drop_duplicates("accn")
    df["acceptance"] = pd.to_datetime(df["acceptance"], utc=True, errors="coerce")
    return df


def facts(cik, tags) -> pd.DataFrame:
    return _facts(cik10(cik), tuple(tags)).copy()


@lru_cache(maxsize=8)
def _facts(c: str, tags: tuple) -> pd.DataFrame:
    cf = sec_json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{c}.json", f"companyfacts_{c}.json")
    g = (cf or {}).get("facts", {}).get("us-gaap", {})
    rows = []
    for pri, tag in enumerate(tags):
        for unit, items in g.get(tag, {}).get("units", {}).items():
            if unit != "USD":
                continue
            for it in items:
                if it.get("form") not in FORMS or "start" not in it:
                    continue
                rows.append({"tag": tag, "priority": pri, "start": it["start"], "end": it["end"], "val": it["val"],
                             "accn": it["accn"], "form": it["form"], "filed": it["filed"]})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for col in ("start", "end", "filed"):
        df[col] = pd.to_datetime(df[col])
    df["days"] = (df["end"] - df["start"]).dt.days + 1
    return df


def first_reported(df: pd.DataFrame, lo: int, hi: int) -> pd.DataFrame:
    """Per (start, end) period of the given duration: the value from the earliest filing, best tag in that filing."""
    d = df[(df["days"] >= lo) & (df["days"] <= hi)]
    if d.empty:
        return d
    d = d.sort_values(["start", "end", "filed", "accn", "priority"])
    first_accn = d.groupby(["start", "end"])["accn"].transform("first")
    return d[d["accn"] == first_accn].groupby(["start", "end"], as_index=False).first()


def quarterly_series(cik, tags, positive: bool) -> pd.DataFrame:
    """First-reported quarterly values (with derived fiscal fourth quarters) for one company and concept."""
    df = facts(cik, tags)
    if positive and not df.empty:
        # a zero or negative revenue fact is not a first print of revenue: holding-company shells file 10-Qs with
        # zero revenue before a merger closes (Walgreens Boots Alliance 2014, Qorvo 2014, ARRIS plc 2015)
        df = df[df["val"] > 0]
    if df.empty:
        return pd.DataFrame()
    q = first_reported(df, 80, 100)
    q["derived"] = False
    fy = first_reported(df, 350, 380)
    nine = first_reported(df, 260, 290)
    extra = []
    for r in fy.itertuples():
        if ((q["end"] - r.end).abs() <= pd.Timedelta(days=5)).any():
            continue                                     # the fourth quarter is tagged directly
        m = nine[((nine["start"] - r.start).abs() <= pd.Timedelta(days=5)) & (nine["end"] < r.end)]
        if m.empty:
            continue
        m = m.iloc[-1]
        q4 = float(r.val) - float(m["val"])
        others = q[(q["start"] >= r.start - pd.Timedelta(days=5)) & (q["end"] <= m["end"] + pd.Timedelta(days=5))]["val"]
        if positive and (q4 <= 0 or (len(others) and q4 > 4 * float(np.mean(others)))):
            continue
        extra.append({"tag": r.tag, "priority": r.priority, "start": m["end"] + pd.Timedelta(days=1), "end": r.end,
                      "val": q4, "accn": r.accn, "form": r.form, "filed": r.filed, "days": (r.end - m["end"]).days,
                      "derived": True})
    if extra:
        q = pd.concat([q, pd.DataFrame(extra)], ignore_index=True)
    q = q.sort_values(["end", "filed"]).reset_index(drop=True)
    # predecessor/successor periods (fresh-start accounting) and 52/53-week calendars can tag one quarter twice with
    # ends a few days apart: keep the first-reported of any ends within 10 days of each other
    keep, last_end = [], None
    for i, e in enumerate(q["end"]):
        if last_end is not None and (e - last_end).days <= 10:
            if q.loc[i, "filed"] < q.loc[keep[-1], "filed"]:
                keep[-1] = i
            continue
        keep.append(i)
        last_end = e
    return q.loc[keep].reset_index(drop=True)


def like_for_like_yoy(cik, q: pd.DataFrame) -> pd.Series:
    """log(current quarter / year-ago quarter) with the year-ago figure taken from the SAME filing when it is there."""
    df = facts(cik, REVENUE_TAGS)
    out = []
    for r in q.itertuples():
        same = df[(df["accn"] == r.accn) & (df["days"].between(80, 100)) & (df["tag"] == r.tag)
                  & ((df["end"] - (r.end - pd.DateOffset(years=1))).abs() <= pd.Timedelta(days=10))]
        if len(same) and r.val > 0 and same["val"].iloc[0] > 0:
            out.append(np.log(r.val / same["val"].iloc[0]))
        else:
            out.append(np.nan)
    return pd.Series(out, index=q.index)


def build_observations(firms: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Observation rows (entity = GVKEY) for revenue, net income and like-for-like revenue growth, plus a log."""
    rows, log = [], []
    for f in firms.itertuples():
        if not getattr(f, "cik", None) or not getattr(f, "gvkey", None):
            continue
        acc = acceptance_times(f.cik).set_index("accn")
        for series, tags, positive in [("revenue", REVENUE_TAGS, True), ("net_income", NET_INCOME_TAGS, False)]:
            q = quarterly_series(f.cik, tags, positive)
            if q.empty:
                log.append({"gvkey": f.gvkey, "ticker": f.ticker, "series": series, "quarters": 0})
                continue
            av = q["accn"].map(acc["acceptance"]) if len(acc) else pd.Series(pd.NaT, index=q.index)
            fallback = ny_to_utc(q["filed"]).set_axis(q.index)
            av = av.where(av.notna(), fallback)
            base = {"entity": f.gvkey, "channel": "fundamental", "source": "sec.companyfacts",
                    "timestamp_basis": "sec_acceptance", "license": "open"}
            rows.append(pd.DataFrame({**base, "series": series, "source_time": ny_to_utc(q["end"]).values,
                                      "available_time": av.values, "value": q["val"].astype(float).values / 1e6,
                                      "unit": "USD m", "source_ref": (q["accn"] + ":" + q["tag"]).values,
                                      "vintage": np.where(q["derived"], "derived Q4 = FY - 9M", "")}))
            if series == "revenue":
                yoy = like_for_like_yoy(f.cik, q)
                ok = yoy.notna()
                rows.append(pd.DataFrame({**base, "series": "revenue_yoy_lfl",
                                          "source_time": ny_to_utc(q.loc[ok, "end"]).values,
                                          "available_time": av[ok].values, "value": yoy[ok].values,
                                          "unit": "log growth, same filing", "source_ref": q.loc[ok, "accn"].values,
                                          "vintage": ""}))
            log.append({"gvkey": f.gvkey, "ticker": f.ticker, "series": series, "quarters": int(len(q)),
                        "derived_q4": int(q["derived"].sum()), "first": str(q["end"].min().date()),
                        "last": str(q["end"].max().date()),
                        "tags": ",".join(sorted(q["tag"].unique()))})
    obs = make_obs(pd.concat(rows, ignore_index=True)) if rows else pd.DataFrame()
    return obs, pd.DataFrame(log)
