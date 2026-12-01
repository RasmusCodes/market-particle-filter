"""WRDS connector (licensed data; used locally, never redistributed raw).

Connection: the standard PostgreSQL password file (%APPDATA%\\postgresql\\pgpass.conf, or ~/.pgpass) written once
by the user's own WRDS login.  This module reads only the *username* from the WRDS line of that file (or from
WRDS_USERNAME); libpq reads the password itself.  Without the file the WRDS-mode experiments are skipped and the
open-data and synthetic modes still run.

Tables used (all with their own availability timestamps, see schema.TIMESTAMP_BASES):
    crsp.dsf_v2                 universe formation by market capitalization (survivorship-free)
    crsp.ccmxpf_lnkhist         PERMNO -> GVKEY links valid at the formation date
    wrdsapps_link_crsp_ibes.ibcrsphist   PERMNO -> I/B/E/S ticker links
    comp.company, comp.secd     company names/NAICS; daily prices, adjustment and total-return factors (to Nov 2026)
    comp.fundq                  quarterly revenue, EPS, shares, equity, with RDQ (report date)
    ibes.ptgsumu                monthly consensus 12-month price targets (STATPERS)
    ibes.statsumu_epsus         monthly EPS consensus, next quarter (FPI 6) and fiscal year 1 (FPI 1)
    ibes.actu_epsus             quarterly EPS actuals with announcement date and time
"""
from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Iterable

import pandas as pd

HOST, PORT, DB = "wrds-pgdata.wharton.upenn.edu", 9737, "wrds"
# identifiers keep their leading zeros and letters: never let the CSV reader turn them into numbers
TEXT_COLUMNS = ["gvkey", "iid", "priusa", "cik", "naics", "sic", "ticker", "ibes_ticker", "cusip", "ncusip",
                "hdrcusip", "oftic", "conm", "cname", "curr", "curcode", "curr_act", "fpi", "measure", "pdicity",
                "linkprim", "linktype", "curcdq", "anntims", "acttims"]


def pgpass_path() -> Path:
    return Path(os.environ["APPDATA"]) / "postgresql" / "pgpass.conf" if os.name == "nt" else Path.home() / ".pgpass"


def username() -> str | None:
    if os.environ.get("WRDS_USERNAME"):
        return os.environ["WRDS_USERNAME"]
    p = pgpass_path()
    if not p.exists():
        return None
    for ln in p.read_text(encoding="utf-8").splitlines():
        if ln.startswith(f"{HOST}:{PORT}:{DB}:"):
            return ln.split(":")[3]
    return None


def available() -> bool:
    return username() is not None


def connect():
    import psycopg2
    user = username()
    if not user:
        raise RuntimeError("No WRDS login found (pgpass file or WRDS_USERNAME): WRDS mode is unavailable")
    return psycopg2.connect(host=HOST, port=PORT, dbname=DB, user=user, sslmode="require", connect_timeout=90)


def read_sql(sql: str, con=None) -> pd.DataFrame:
    """One query through COPY ... TO STDOUT (fast, low memory)."""
    own = con is None
    con = con or connect()
    try:
        buf = io.StringIO()
        with con.cursor() as cur:
            cur.copy_expert(f"COPY ({sql}) TO STDOUT WITH (FORMAT csv, HEADER true)", buf)
        buf.seek(0)
        header = buf.readline().strip().split(",")
        buf.seek(0)
        dtypes = {c: "string" for c in header if c in TEXT_COLUMNS}
        df = pd.read_csv(buf, keep_default_na=False, na_values=[""], dtype=dtypes)
        return df
    finally:
        if own:
            con.close()


def _in(values: Iterable) -> str:
    vals = sorted({str(v) for v in values})
    return "(" + ",".join("'" + v.replace("'", "''") + "'" for v in vals) + ")"


# ------------------------------------------------------------------------------------------------ universes
def top_market_cap(date: str, n: int, con=None) -> pd.DataFrame:
    """The n largest US common stocks (one security per company) on the last trading day <= date."""
    sql = f"""
      with d as (select max(dlycaldt) as dt from crsp.dsf_v2 where dlycaldt <= '{date}')
      select s.permno, s.permco, s.ticker, s.dlycap, s.siccd, s.dlycaldt
      from crsp.dsf_v2 s, d
      where s.dlycaldt = d.dt and s.sharetype = 'NS' and s.securitytype = 'EQTY' and s.securitysubtype = 'COM'
        and s.usincflg = 'Y' and s.issuertype in ('ACOR', 'CORP') and s.primaryexch in ('N', 'Q', 'A')
        and s.dlycap is not null"""
    df = read_sql(sql, con)
    df = df.sort_values("dlycap", ascending=False).drop_duplicates("permco")
    return df.head(n).reset_index(drop=True)


def sector_members(date: str, naics_prefixes: Iterable[str], min_cap_musd: float, con=None) -> pd.DataFrame:
    """US common stocks whose Compustat NAICS starts with one of the prefixes, above a market cap ($M) at date."""
    likes = " or ".join(f"c.naics like '{p}%%'" for p in naics_prefixes).replace("%%", "%")
    sql = f"""
      with d as (select max(dlycaldt) as dt from crsp.dsf_v2 where dlycaldt <= '{date}')
      select s.permno, s.permco, s.ticker, s.dlycap, l.gvkey, c.naics, c.conm
      from crsp.dsf_v2 s join d on s.dlycaldt = d.dt
      join crsp.ccmxpf_lnkhist l on l.lpermno = s.permno and l.linktype in ('LU','LC') and l.linkprim in ('P','C')
           and l.linkdt <= d.dt and (l.linkenddt is null or l.linkenddt >= d.dt)
      join comp.company c on c.gvkey = l.gvkey
      where s.sharetype = 'NS' and s.securitytype = 'EQTY' and s.securitysubtype = 'COM' and s.usincflg = 'Y'
        and s.primaryexch in ('N','Q','A') and s.dlycap >= {min_cap_musd * 1000.0} and ({likes})"""
    df = read_sql(sql, con)
    return df.sort_values("dlycap", ascending=False).drop_duplicates("permco").reset_index(drop=True)


def links(permnos: Iterable[int], date: str, con=None) -> pd.DataFrame:
    """GVKEY, I/B/E/S ticker, company name, CIK and NAICS for each PERMNO, as linked at ``date``."""
    p = ",".join(str(int(x)) for x in permnos)
    g = read_sql(f"""select lpermno as permno, gvkey, linkprim from crsp.ccmxpf_lnkhist where lpermno in ({p})
                     and linktype in ('LU','LC') and linkdt <= '{date}'
                     and (linkenddt is null or linkenddt >= '{date}')""", con)
    # primary links first; a secondary share class (e.g. Alphabet class C, linkprim 'J') falls back to its own link
    g["rank"] = g["linkprim"].map({"P": 0, "C": 1, "J": 2}).fillna(3)
    g = g.sort_values(["permno", "rank"]).drop_duplicates("permno")[["permno", "gvkey"]]
    i = read_sql(f"""select permno, ticker as ibes_ticker, score from wrdsapps_link_crsp_ibes.ibcrsphist
                     where permno in ({p}) and sdate <= '{date}' and edate >= '{date}'""", con)
    i = i.sort_values("score").drop_duplicates("permno")[["permno", "ibes_ticker"]]
    out = g.merge(i, on="permno", how="left")
    if len(out):
        c = read_sql(f"select gvkey, conm, cik, naics, priusa from comp.company where gvkey in {_in(out['gvkey'])}", con)
        out = out.merge(c, on="gvkey", how="left")
    return out


# ------------------------------------------------------------------------------------------------ pulls
def prices_daily(gvkey_iid: pd.DataFrame, start: str, con=None) -> pd.DataFrame:
    """comp.secd for each (gvkey, primary US issue id): close, split factor, total-return factor, shares."""
    parts = []
    for gv, iid in gvkey_iid[["gvkey", "priusa"]].itertuples(index=False):
        if pd.isna(iid):
            continue
        parts.append(f"(gvkey = '{gv}' and iid = '{iid}')")
    out = []
    for k in range(0, len(parts), 40):
        cond = " or ".join(parts[k:k + 40])
        out.append(read_sql(f"""select gvkey, iid, datadate, prccd, ajexdi, trfd, cshoc, cshtrd from comp.secd
                                where ({cond}) and datadate >= '{start}' and prccd is not null""", con))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def fundamentals_quarterly(gvkeys: Iterable[str], start: str, con=None) -> pd.DataFrame:
    return read_sql(f"""select gvkey, datadate, rdq, fyearq, fqtr, fyr, saleq, epspxq, epsfxq, cshoq, ceqq, atq, ltq,
                               dlcq, dlttq, oibdpq, niq, curcdq
                        from comp.fundq where gvkey in {_in(gvkeys)} and indfmt = 'INDL' and datafmt = 'STD'
                        and popsrc = 'D' and consol = 'C' and datadate >= '{start}'""", con)


def price_targets(tickers: Iterable[str], start: str, con=None) -> pd.DataFrame:
    return read_sql(f"""select ticker, statpers, numest, meanptg, medptg, stdev, ptghigh, ptglow, curr, usfirm
                        from ibes.ptgsumu where ticker in {_in(tickers)} and statpers >= '{start}'""", con)


def eps_consensus(tickers: Iterable[str], start: str, fpis=("1", "6"), con=None) -> pd.DataFrame:
    f = ",".join(f"'{x}'" for x in fpis)
    return read_sql(f"""select ticker, statpers, fpi, fpedats, numest, meanest, medest, stdev, curcode, usfirm
                        from ibes.statsumu_epsus where ticker in {_in(tickers)} and measure = 'EPS'
                        and fpi in ({f}) and statpers >= '{start}'""", con)


def eps_actuals(tickers: Iterable[str], start: str, con=None) -> pd.DataFrame:
    return read_sql(f"""select ticker, pends, pdicity, anndats, anntims, actdats, acttims, value, curr_act
                        from ibes.actu_epsus where ticker in {_in(tickers)} and pdicity = 'QTR' and measure = 'EPS'
                        and pends >= '{start}'""", con)
