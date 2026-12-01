"""Open data connectors: Ken French daily market returns and Wikimedia pageviews (alternative data).

Ken French data library (Dartmouth): daily Fama-French factors since 1926.  The market return is Mkt-RF + RF
(value-weighted CRSP universe).  Used for the stochastic-volatility study; it is open, long and reproducible.

Wikimedia REST API: monthly page views of a company's English Wikipedia article (agent=user, from July 2015).
A crude attention / consumer-interest proxy, i.e. the 'alternative data' channel; its value is tested, not assumed.
"""
from __future__ import annotations

import io
import json
import zipfile
from urllib.parse import quote

import numpy as np
import pandas as pd

from marketpf.data.http import cached_get
from marketpf.data.schema import make_obs, ny_to_utc

FRENCH_DAILY = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip"
WIKI = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/"
        "{article}/monthly/{start}/{end}")


def french_daily(refresh: bool = False) -> pd.DataFrame:
    raw = cached_get(FRENCH_DAILY, "french", refresh=refresh, suffix=".zip")
    zf = zipfile.ZipFile(io.BytesIO(raw))
    text = zf.read(zf.namelist()[0]).decode("latin-1")
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.strip().lower().startswith(",mkt-rf"))
    rows = []
    for ln in lines[start + 1:]:
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) < 5 or not parts[0].isdigit() or len(parts[0]) != 8:
            if rows:
                break
            continue
        rows.append(parts[:5])
    df = pd.DataFrame(rows, columns=["date", "mkt_rf", "smb", "hml", "rf"])
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    for c in ["mkt_rf", "smb", "hml", "rf"]:
        df[c] = pd.to_numeric(df[c]) / 100.0
    df["mkt"] = df["mkt_rf"] + df["rf"]
    return df


def french_observations(df: pd.DataFrame) -> pd.DataFrame:
    close = ny_to_utc(df["date"], 16, 0)
    obs = pd.DataFrame({"entity": "US_market", "series": "mkt", "channel": "market_return",
                        "source_time": close.values, "available_time": close.values,
                        "value": np.log1p(df["mkt"].values), "unit": "log return", "source": "french",
                        "source_ref": "F-F_Research_Data_Factors_daily", "timestamp_basis": "french_library",
                        "license": "open"})
    return make_obs(obs)


def wiki_monthly(article: str, start: str = "2015070100", end: str = "2026103100") -> pd.DataFrame:
    url = WIKI.format(article=quote(article.replace(" ", "_"), safe=""), start=start, end=end)
    try:
        raw = cached_get(url, "wikimedia", min_interval=1.2, suffix=".json")
    except Exception:
        return pd.DataFrame(columns=["month", "views", "article"])
    items = json.loads(raw.decode("utf-8")).get("items", [])
    df = pd.DataFrame({"month": pd.to_datetime([it["timestamp"][:8] for it in items], format="%Y%m%d"),
                       "views": [it["views"] for it in items]})
    df["article"] = article
    return df


def wiki_observations(df: pd.DataFrame, entity: str) -> pd.DataFrame:
    month_end = df["month"] + pd.offsets.MonthEnd(0)
    avail = (month_end + pd.Timedelta(days=2)).dt.tz_localize("UTC")
    obs = pd.DataFrame({"entity": entity, "series": "pageviews:" + df["article"].astype(str), "channel": "alt_attention",
                        "source_time": ny_to_utc(month_end).values, "available_time": avail.values,
                        "value": df["views"].astype(float).values, "unit": "views/month", "source": "wikimedia",
                        "source_ref": df["article"].astype(str).values, "timestamp_basis": "wikimedia_monthly",
                        "license": "open"})
    return make_obs(obs)
