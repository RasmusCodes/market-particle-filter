"""Weekly point-in-time panels built from the observation store.

The filter runs on a weekly grid: step k is the close of week k (Friday, or the last trading day of that week).
An observation with availability time a enters at the first step whose close time is >= a, so nothing is used
before it was public.  A quarterly figure reported on Tuesday evening is used at that Friday's step; a consensus
computed on Thursday enters that Friday; a price enters at its own week's close.

Per company:
    log_price      log split-adjusted close at each step (comp.secd)
    log_tr         log total-return index (dividends reinvested) for return calculations
    mcap           market capitalization (unadjusted close x unadjusted shares outstanding)
    log_target     log median 12-month price target, converted to split-adjusted units, at its STATPERS step
    anchors        sales / earnings anchors at report steps (see ``anchor_series``)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from marketpf.data import store

NY = "America/New_York"


def weekly_grid(start: str, end: str) -> pd.DatetimeIndex:
    """Fridays at 16:00 New York time, as UTC timestamps."""
    fr = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="W-FRI")
    return (fr + pd.Timedelta(hours=16)).tz_localize(NY).tz_convert("UTC")


def step_of(available: pd.Series, grid: pd.DatetimeIndex) -> np.ndarray:
    """Index of the first grid step at or after each availability time (len(grid) if after the last step)."""
    return np.searchsorted(grid.values, pd.to_datetime(available, utc=True).values, side="left")


FUND_SERIES = {"compustat": {"sales": "saleq", "earnings": "niq"},          # latest stored values, RDQ timing
               "sec": {"sales": "revenue", "earnings": "net_income"}}         # first reported, filing acceptance


class PanelStore:
    """Loads the observation tables once and serves per-company weekly series.

    ``fund_source`` picks the fundamentals: 'sec' (first-reported XBRL values, available at the 10-Q/10-K acceptance
    time; strictly point in time) or 'compustat' (Compustat's stored values at the earnings report date, which can
    include later restatements)."""

    def __init__(self, fund_source: str = "sec"):
        if fund_source not in FUND_SERIES:
            raise ValueError(f"fund_source must be one of {list(FUND_SERIES)}")
        self.fund_source = fund_source
        self.prices = store.load_obs("prices")
        self.fund = store.load_obs("fundamentals_sec" if fund_source == "sec" else "fundamentals")
        self.targets = store.load_obs("analyst_targets") if store.available("analyst_targets") else None

    def series(self, kind: str) -> str:
        return FUND_SERIES[self.fund_source][kind]

    def weekly_prices(self, gvkey: str, grid: pd.DatetimeIndex) -> pd.DataFrame:
        p = self.prices[self.prices["entity"] == gvkey]
        wide = p.pivot_table(index="available_time", columns="series", values="value", aggfunc="last").sort_index()
        k = step_of(pd.Series(wide.index), grid)
        wide = wide.assign(step=k)
        wide = wide[wide["step"] < len(grid)]
        last = wide.groupby("step").last()
        out = pd.DataFrame(index=np.arange(len(grid)))
        for c in ["adj_close", "total_return_index", "shares_out", "close_unadj"]:
            out[c] = last[c] if c in last else np.nan
        out["log_price"] = np.log(out["adj_close"])
        out["log_tr"] = np.log(out["total_return_index"])
        out["mcap"] = out["close_unadj"] * out["shares_out"]
        out["adj_factor"] = out["close_unadj"] / out["adj_close"]       # = Compustat ajexdi at that week
        out["time"] = grid
        return out

    def quarterly(self, gvkey: str, series: str) -> pd.DataFrame:
        f = self.fund[(self.fund["entity"] == gvkey) & (self.fund["series"] == series)]
        f = f.sort_values(["source_time", "available_time"]).drop_duplicates("source_time", keep="first")
        return f[["source_time", "available_time", "value"]].reset_index(drop=True)

    def ttm_events(self, gvkey: str, series: str) -> pd.DataFrame:
        """Trailing-twelve-month sums known at each report: for every new quarter, the sum of the four latest
        quarters known at that report's availability time (requires four quarters spanning <= 380 days)."""
        q = self.quarterly(gvkey, series)
        rows = []
        for i in range(len(q)):
            avail = q.loc[i, "available_time"]
            known = q[q["available_time"] <= avail].sort_values("source_time").tail(4)
            if len(known) < 4:
                continue
            span = (known["source_time"].iloc[-1] - known["source_time"].iloc[0]).days
            if span > 380:
                continue
            rows.append({"available_time": avail, "period_end": known["source_time"].iloc[-1],
                         "ttm": float(known["value"].sum())})
        return pd.DataFrame(rows).drop_duplicates("available_time", keep="last")

    def weekly_targets(self, gvkey: str, grid: pd.DatetimeIndex, px: pd.DataFrame, min_analysts: int = 2) -> np.ndarray:
        out = np.full(len(grid), np.nan)
        if self.targets is None:
            return out
        t = self.targets[self.targets["entity"] == gvkey]
        med = t[t["series"] == "medptg"].set_index("source_ref")["value"]
        num = t[t["series"] == "numest"].set_index("source_ref")["value"]
        tm = t[t["series"] == "medptg"].set_index("source_ref")["available_time"]
        df = pd.DataFrame({"med": med, "num": num, "avail": tm}).dropna(subset=["med", "avail"])
        df = df[(df["num"].fillna(0) >= min_analysts) & (df["med"] > 0)]
        k = step_of(df["avail"], grid)
        for kk, mv in zip(k, df["med"].values):
            if kk < len(grid) and np.isfinite(px["adj_factor"].iloc[kk]) and px["adj_factor"].iloc[kk] > 0:
                out[kk] = np.log(mv / px["adj_factor"].iloc[kk])       # unadjusted target -> split-adjusted units
        return out


def anchor_series(px: pd.DataFrame, events: pd.DataFrame, grid: pd.DatetimeIndex, window: int = 260,
                  min_hist: int = 104, positive_only: bool = False) -> np.ndarray:
    """Fundamental anchor at report steps: log p + median_{trailing window}(log multiple) - log multiple_now.

    multiple_s = market cap / TTM fundamental known at step s.  The anchor is the price at which the stock would
    trade at its own trailing median multiple.  Only report steps carry an observation (otherwise the same
    information would be counted every week)."""
    T = len(grid)
    out = np.full(T, np.nan)
    if events is None or len(events) == 0:
        return out
    k = step_of(events["available_time"], grid)
    ttm_known = np.full(T, np.nan)
    for kk, v in zip(k, events["ttm"].values):
        if kk < T:
            ttm_known[kk:] = v
    with np.errstate(divide="ignore", invalid="ignore"):
        mult = np.where(ttm_known > 0, px["mcap"].values / ttm_known, np.nan) if positive_only else \
            np.where(ttm_known > 0, px["mcap"].values / ttm_known, np.nan)
        logm = np.log(mult)
    s = pd.Series(logm)
    med = s.rolling(window, min_periods=min_hist).median().shift(1).values   # strictly past weeks
    for kk in np.unique(k[k < T]):
        if np.isfinite(med[kk]) and np.isfinite(logm[kk]) and np.isfinite(px["log_price"].iloc[kk]):
            out[kk] = px["log_price"].iloc[kk] + med[kk] - logm[kk]
    return out


def build_company(ps: PanelStore, gvkey: str, grid: pd.DatetimeIndex) -> dict:
    px = ps.weekly_prices(gvkey, grid)
    sales = ps.ttm_events(gvkey, ps.series("sales"))
    earn = ps.ttm_events(gvkey, ps.series("earnings"))
    return {"gvkey": gvkey, "px": px, "log_target": ps.weekly_targets(gvkey, grid, px),
            "anchors": {"sales": anchor_series(px, sales, grid), "earnings": anchor_series(px, earn, grid, positive_only=True)}}


def active_range(px: pd.DataFrame) -> tuple[int, int]:
    """First and last step with a price (a company's filter runs only over its listed life)."""
    ok = np.flatnonzero(np.isfinite(px["log_price"].values))
    return (int(ok[0]), int(ok[-1])) if ok.size else (0, -1)


def fill_price_gaps(lp: np.ndarray) -> np.ndarray:
    """Forward-fill isolated missing weekly prices inside the active range (trading halts); documented limitation."""
    return pd.Series(lp).ffill().values
