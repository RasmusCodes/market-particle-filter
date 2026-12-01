"""ALFRED (Archival FRED, St. Louis Fed): series as they were published, vintage by vintage.

Macro data are revised.  Industrial production for March is first published in mid-April and revised for months
afterwards; using today's value for March in an April nowcast leaks the revisions.  ALFRED keeps every published
vintage, so for each period we can recover the *first-release* value and the date it was published.

Access (no API key needed): the series' download page lists every vintage date; ``alfredgraph.csv?id=X,X,...&
vintage_date=d1,d2,...`` returns the series as published on up to 12 vintages per request (more are silently dropped,
so requests are batched by 12).  Output rows: (period, vintage_date, value) for the first vintage containing each
period, plus optionally every later revision.
"""
from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd

from marketpf.data.http import cached_get
from marketpf.data.schema import make_obs, ny_to_utc

VINTAGES_URL = "https://alfred.stlouisfed.org/series/downloaddata?seid={sid}"
CSV_URL = "https://alfred.stlouisfed.org/graph/alfredgraph.csv?id={ids}&vintage_date={dates}"
BATCH = 12


def vintage_dates(series_id: str, refresh: bool = True) -> list[pd.Timestamp]:
    html = cached_get(VINTAGES_URL.format(sid=series_id), "alfred_meta", refresh=refresh, suffix=".html").decode(
        "utf-8", "replace")
    m = re.search(r'id="form_selected_vintage_dates"(.*?)</select>', html, re.S)
    if not m:
        raise RuntimeError(f"no vintage list on the ALFRED page of {series_id}")
    dates = sorted({pd.Timestamp(d) for d in re.findall(r'value="(\d{4}-\d{2}-\d{2})"', m.group(1))})
    return dates


def first_releases(series_id: str, start: str = "2005-01-01", refresh_list: bool = True) -> pd.DataFrame:
    """For every period from ``start``: the first published value and its vintage date, and the latest value."""
    vds = [d for d in vintage_dates(series_id, refresh=refresh_list) if d >= pd.Timestamp(start)]
    frames = []
    for k in range(0, len(vds), BATCH):
        chunk = vds[k:k + BATCH]
        url = CSV_URL.format(ids=",".join([series_id] * len(chunk)),
                             dates=",".join(d.strftime("%Y-%m-%d") for d in chunk))
        raw = cached_get(url, "alfred", min_interval=0.6, suffix=".csv")
        df = pd.read_csv(io.BytesIO(raw), na_values=["."])
        if df.shape[1] - 1 != len(chunk):
            raise RuntimeError(f"ALFRED returned {df.shape[1] - 1} vintages for {len(chunk)} requested ({series_id})")
        long = df.melt(id_vars=df.columns[0], var_name="col", value_name="value").dropna(subset=["value"])
        long["period"] = pd.to_datetime(long[df.columns[0]])
        long["vintage_date"] = pd.to_datetime(long["col"].str.rsplit("_", n=1).str[1], format="%Y%m%d")
        frames.append(long[["period", "vintage_date", "value"]])
    allv = pd.concat(frames, ignore_index=True).sort_values(["period", "vintage_date"])
    allv = allv[allv["period"] >= pd.Timestamp(start) - pd.DateOffset(years=2)]
    first = allv.groupby("period", as_index=False).first()
    last = allv.groupby("period", as_index=False).last().rename(columns={"value": "latest_value",
                                                                          "vintage_date": "latest_vintage"})
    out = first.merge(last, on="period")
    # year-on-year growth *within the vintage that first published the period*: both months come from the same
    # release, so index rebasing and benchmark revisions between vintages cannot distort the growth rate
    lookup = allv.set_index(["period", "vintage_date"])["value"]
    prev = [lookup.get((p - pd.DateOffset(years=1), v), np.nan) for p, v in zip(out["period"], out["vintage_date"])]
    out["yoy_same_vintage"] = np.log(out["value"].values) - np.log(np.asarray(prev, dtype=float))
    out["series"] = series_id
    return out


def to_observations(fr: pd.DataFrame, channel: str, entity: str = "US", unit: str = "index") -> pd.DataFrame:
    """First-release values (and same-vintage YoY log growth) as observations: source_time = period end (month
    end), available = vintage date."""
    period_end = fr["period"] + pd.offsets.MonthEnd(0)
    common = {"entity": entity, "channel": channel, "source_time": ny_to_utc(period_end).values,
              "available_time": ny_to_utc(fr["vintage_date"]).values,
              "vintage": fr["vintage_date"].dt.strftime("%Y-%m-%d").values, "source": "alfred",
              "source_ref": (fr["series"] + "@" + fr["vintage_date"].dt.strftime("%Y-%m-%d")).values,
              "timestamp_basis": "alfred_vintage", "license": "open"}
    lvl = pd.DataFrame({**common, "series": fr["series"].values, "value": fr["value"].values, "unit": unit})
    parts = [lvl]
    if "yoy_same_vintage" in fr:
        parts.append(pd.DataFrame({**common, "series": (fr["series"] + ":yoy").values,
                                   "value": fr["yoy_same_vintage"].values, "unit": "log growth, 12 months"}))
    return make_obs(pd.concat(parts, ignore_index=True))
