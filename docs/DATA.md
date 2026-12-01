# Data: sources, timestamps and what is (not) in this repository

Every real observation is one row of the observation schema (`src/marketpf/data/schema.py`,
`schemas/observation.schema.json`): the time the value **refers to** (`source_time`) and the time it **became
public** (`available_time`), both UTC, plus source, a key to find the record again, the rule used to set the
availability time (`timestamp_basis`) and a licence flag. Filters only ever read data through `as_of(t)`.

## Sources

| table (data/obs/) | source | licence | availability time | used by |
|---|---|---|---|---|
| `prices` | Compustat daily security file `comp.secd` (WRDS): split-adjusted close, total-return index, shares | licensed | 16:00 New York on the trading day | E7, E8 |
| `fundamentals` | Compustat quarterly `comp.fundq` (WRDS): sales, net income, EPS, shares, equity, debt | licensed | report date RDQ, 23:59 New York (rows without RDQ are dropped) | E7, E8 |
| `analyst_targets` | I/B/E/S price-target summary `ibes.ptgsumu` (WRDS) | licensed | STATPERS, 23:59 New York | E7 |
| `analyst_eps` | I/B/E/S EPS consensus `ibes.statsumu_epsus`, next quarter and FY1 (WRDS) | licensed | STATPERS | E8 |
| `eps_actuals` | I/B/E/S EPS actuals `ibes.actu_epsus` with announcement date and time (WRDS) | licensed | ANNDATS + ANNTIMS | stored for extensions |
| `industry` | ALFRED first releases of industrial production by NAICS (Federal Reserve G.17): 3341, 3342, 3344, 3345, 334 | open | vintage date (first publication) | E8 |
| `alt_attention` | Wikimedia REST API, monthly English-Wikipedia page views of each company's article (agent=user) | open | month end + 2 days | E8 |
| `market_return` | Ken French data library, daily Mkt-RF + RF | open | daily close | E6, E8 |

## Point-in-time rules and known limitations

- **Universes are formed in the past and kept.** The fair-value panel is the 50 largest US common stocks on
  2015-12-31 (CRSP), the demand panel every Compustat NAICS 3341/3342/3344 company above $2bn on the same date.
  Companies acquired or delisted later (EMC, Linear Technology, Atmel, Celgene, ...) stay in until their last data.
- **Vintages.** Industrial production uses each month's first-release value and same-vintage year-on-year growth.
  ALFRED's vintage history for these series starts in February 2015, so months before that are only available at
  the 2015-02-18 vintage: in a strict replay they are unknown before that date, and the demand filter correctly
  sees no industry data before 2015. Calibration on 2005-2016 uses those revised values (stated in E8).
- **Compustat values are the latest stored values**, not first prints; the timing (RDQ) is point in time, the
  values may include later restatements. For revenue this is usually immaterial; it is a limitation.
- **I/B/E/S fiscal periods** are calendar-month-rounded; for 52/53-week fiscal years an announcement can precede the
  rounded period end, so the period date is capped at the announcement (no look-ahead either way).
- **This I/B/E/S subscription has no revenue (SAL) estimates**, so the demand model's analyst channel uses
  revisions of the next-quarter EPS consensus instead of revenue consensus.
- **SEC EDGAR** now rejects requests without a declared contact User-Agent; the project does not send personal
  contact details, so SEC XBRL is not used (Compustat covers the same fundamentals with report dates).

## What is in the repository

- Everything synthetic: full results, tables and figures.
- Open data results (E6) in full; the raw French and ALFRED files are re-downloaded by `python -m marketpf fetch`.
- Licensed data (WRDS): **no raw rows**. Published results are derived: model parameters, aggregate forecast
  scores, information coefficients, nowcast errors (year-on-year revenue growth is public company information),
  and posterior summaries for four showcase companies. The terminal shows their weekly split-adjusted closing
  prices as chart context; I/B/E/S target values are used in the model but not redistributed.

## Rebuilding

```
python -m marketpf fetch universe wrds build      # needs a WRDS login (pgpass file); ~2 minutes
python -m marketpf fetch alfred wiki french       # open data; cached under data/raw/
python -m marketpf experiment all                 # E1..E8 (full: about 2-3 hours on a laptop)
python -m marketpf export                         # web bundle, indexes, metadata
```

The WRDS connector reads only the username from the standard PostgreSQL password file
(`%APPDATA%\postgresql\pgpass.conf` or `~/.pgpass`, written by your own WRDS login) or `WRDS_USERNAME`; libpq reads
the password itself and the code never handles it. Without WRDS access the synthetic and open-data experiments
(E1-E6) still run and the real-data tests are skipped.
