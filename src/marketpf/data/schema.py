"""The observation schema: every input value carries when it refers to and when it became knowable.

A filter that uses a number before it was published is not estimating anything; it is reading the answer.  Every
real observation in this project is therefore stored as one row of

    entity           what the value is about (a company key, 'US', 'market')
    series           the series name inside its source (e.g. 'saleq', 'IPG3344S', 'medptg')
    channel          the model channel it feeds (e.g. 'revenue', 'industry', 'analyst_target', 'price')
    source_time      the time the value refers to (UTC): a quarter end, a trading-day close, a month end
    available_time   the time it became public (UTC): an announcement time, a vintage date, a market close
    value, unit
    vintage          for revised series: the vintage that carried this value (ALFRED), else empty
    source           provider (wrds.comp.fundq, wrds.ibes.ptgsumu, alfred, wikimedia, french, synthetic ...)
    source_ref       a key that finds the record again (gvkey/datadate, IBES ticker/statpers, series/vintage)
    timestamp_basis  how available_time was determined (see TIMESTAMP_BASES)
    license          'open' (public domain or open terms) or 'licensed' (vendor data: never redistributed raw)

``as_of(obs, t)`` is the only way the applications read data: rows with available_time <= t.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

OBS_COLUMNS = ["entity", "series", "channel", "source_time", "available_time", "value", "unit", "vintage",
               "source", "source_ref", "timestamp_basis", "license"]

TIMESTAMP_BASES = {
    "exchange_close": "16:00 America/New_York on the trading date (closing prices are public at the close)",
    "ibes_announcement": "I/B/E/S announcement date and time of the actual (ANNDATS + ANNTIMS, US Eastern)",
    "ibes_statpers": "I/B/E/S summary statistics date (STATPERS), taken as available at 23:59 ET that day",
    "compustat_rdq": "Compustat report date of quarterly earnings (RDQ); no time given, so 23:59 ET (next session)",
    "sec_acceptance": "EDGAR acceptance time of the 10-Q/10-K that first reported the value (to the second, UTC)",
    "alfred_vintage": "ALFRED vintage date (the day the value was first published in FRED), 23:59 ET",
    "wikimedia_monthly": "monthly pageview total, complete after the month ends; taken as 00:00 UTC + 2 days",
    "french_library": "Ken French data library return; realized market fact, available at the daily close",
    "synthetic": "simulated data: availability is part of the simulation design",
}

NY = "America/New_York"


def ny_to_utc(dates, hour: int = 23, minute: int = 59) -> pd.Series:
    """Local New York wall-clock time on each date -> UTC timestamps (DST-aware)."""
    d = pd.to_datetime(pd.Series(dates)).dt.normalize()
    local = d + pd.Timedelta(hours=hour, minutes=minute)
    return local.dt.tz_localize(NY, ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC")


def to_utc(ts) -> pd.Series:
    s = pd.to_datetime(pd.Series(ts))
    if s.dt.tz is None:
        return s.dt.tz_localize("UTC")
    return s.dt.tz_convert("UTC")


def make_obs(df: pd.DataFrame, **const) -> pd.DataFrame:
    """Complete and validate an observation frame (fills constants, orders columns, checks timestamps)."""
    out = df.copy()
    for k, v in const.items():
        out[k] = v
    for c in OBS_COLUMNS:
        if c not in out.columns:
            out[c] = "" if c in ("vintage", "source_ref", "unit") else np.nan
    out["source_time"] = to_utc(out["source_time"]).set_axis(out.index)       # keep tz-aware UTC
    out["available_time"] = to_utc(out["available_time"]).set_axis(out.index)
    out["value"] = pd.to_numeric(out["value"], errors="coerce")
    out = out[OBS_COLUMNS].dropna(subset=["value", "source_time", "available_time"])
    validate(out)
    return out.sort_values(["entity", "channel", "available_time", "source_time"]).reset_index(drop=True)


def validate(obs: pd.DataFrame) -> None:
    missing = [c for c in OBS_COLUMNS if c not in obs.columns]
    if missing:
        raise ValueError(f"observation frame lacks columns {missing}")
    bad = obs["available_time"] < obs["source_time"] - pd.Timedelta(days=1)
    if bad.any():
        ex = obs.loc[bad, ["entity", "series", "source_time", "available_time"]].head(3).to_dict("records")
        raise ValueError(f"{int(bad.sum())} rows become available before the period they describe, e.g. {ex}")
    unknown = set(obs["timestamp_basis"].unique()) - set(TIMESTAMP_BASES)
    if unknown:
        raise ValueError(f"unknown timestamp_basis values {unknown}")


def as_of(obs: pd.DataFrame, t, channels: Iterable[str] | None = None) -> pd.DataFrame:
    """Rows knowable at time t (available_time <= t)."""
    t = pd.Timestamp(t)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    m = obs["available_time"] <= t
    if channels is not None:
        m &= obs["channel"].isin(list(channels))
    return obs.loc[m]


def latest_known(obs: pd.DataFrame, t) -> pd.DataFrame:
    """For each (entity, series, source_time) the latest vintage known at t (real-time data set)."""
    k = as_of(obs, t)
    return k.sort_values("available_time").groupby(["entity", "series", "source_time"], as_index=False).last()
