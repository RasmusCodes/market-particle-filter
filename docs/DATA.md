# Data: sources, timestamps and what is (not) in this repository

Every real observation is one row of the observation schema (`src/marketpf/data/schema.py`,
`schemas/observation.schema.json`): the time the value **refers to** (`source_time`) and the time it **became
public** (`available_time`), both UTC, plus source, a key to find the record again, the rule used to set the
availability time (`timestamp_basis`) and a licence flag. Filters only ever read data through `as_of(t)`.

## Sources

| table (data/obs/) | source | licence | availability time | used by |
|---|---|---|---|---|
| `prices` | Compustat daily security file `comp.secd` (WRDS): split-adjusted close, total-return index, shares | licensed | 16:00 New York on the trading day | E7, E8 |
| `fundamentals_sec` | SEC EDGAR XBRL company facts + filing index (`data.sec.gov`): **first-reported** quarterly revenue and net income, like-for-like YoY revenue growth | open (US government data) | acceptance time of the 10-Q/10-K that first reported the value, to the second | E7 (anchors), E8 (revenue, peers, target) |
| `fundamentals` | Compustat quarterly `comp.fundq` (WRDS): sales, net income, EPS, shares, equity, debt | licensed | report date RDQ, 23:59 New York (rows without RDQ are dropped) | E9 (debt); E7 and E8 comparison runs; E8 earnings-announcement dates |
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
- **Fundamentals are first prints.** E7 and E8 use the value of each quarter as the company first filed it with
  the SEC, available at that filing's EDGAR acceptance time. Compustat stores the latest values, which can
  include later restatements and recasts for discontinued operations; both experiments repeat their evaluation
  on Compustat as a comparison (E7 against the frozen run `results/experiments/E7-fairvalue/compustat_reference.json`).
  How first prints are built (`src/marketpf/data/sec.py`):
  - for every period (start, end) the earliest 10-Q/10-K (or amendment) that reported it wins; inside that filing
    the first revenue concept present in a fixed priority list (`Revenues`,
    `RevenueFromContractWithCustomerExcludingAssessedTax`, `SalesRevenueNet`, ...) is used; zero or negative
    revenue facts are skipped (holding-company shells file them before a merger closes: Walgreens Boots
    Alliance, Qorvo, ARRIS);
  - quarters are 80-100 day periods; a fourth quarter that is never reported on its own is derived as fiscal
    year minus nine months from the 10-K, at the 10-K's acceptance time (flagged in `vintage`, 775 of 6,421);
  - year-on-year growth is like for like: the filing's own year-ago comparative, not the year-ago first print;
  - before a company's first XBRL filing (2009-2011 phase-in) a quarter's earliest XBRL value is the year-ago
    comparative in a later filing, so it becomes available only then (no look-ahead, but it may be recast).
    7.6% of matched quarters arrive this late. E7's anchors therefore start around 2012 in the 2008-2015
    training window, and E8's calibration sample on SEC data starts around 2010.
- **SEC vs Compustat revenue** (`results/data_quality/sec_vs_compustat_{summary,by_year,by_company}.csv`, rebuilt
  by `fetch sec` or `fetch sec_quality`; the row-level comparison stays in `data/derived/` because together with
  the open SEC values it would reproduce Compustat's licensed values):
  of 5,876 matched non-financial company-quarters, 89.4% agree within 0.5%, 91.2% within 2% and 7.0% differ
  by more than 5%. The large gaps are definitions (Altria and Philip Morris report revenue including excise
  taxes, Chevron revenues including other income, Berkshire a different total; together about 45% of them) and
  later recasts for divested businesses, which line up with the divestitures (HPE 2016-17, Motorola Solutions
  2009-14, Wolfspeed 2015-23, Walgreens 2019-20, CommScope 2023-26, GE throughout): exactly the hindsight first
  prints remove. Banks and insurers define revenue differently in the two sources (45.5% agree
  within 0.5%); a consistent definition cancels in E7's anchors, which are relative to the company's own history.
- **Prices are checked against the market.** `fetch price_check` compares the panel's median daily return with
  the S&P 500 (FRED download): over 2,507 days (December 2016 to November 2026) the correlation is 0.957 and the
  largest gap is 1.9 percentage points (3 April 2025, the tariff sell-off, when the hardware-heavy panel fell
  further than the index); no day passes the 3-point flag. Only this summary is published
  (`results/data_quality/prices_vs_sp500_summary.csv`); index values are S&P's and stay local.
- **Every stored close is checked against independent records** (`python scripts/check_prices_wrds.py`, WRDS;
  summary in `results/data_quality/compustat_vs_crsp_taq.csv`, run 2026-12-08). Each Compustat issue is matched to
  its CRSP issue through the CRSP-Compustat link (so share classes match: Alphabet's series is class A) and to its
  TAQ symbol through the TAQ-CRSP daily link.
  - CRSP official closes, 2002-2025: 545,038 company-days, 99.988% equal within 0.1%, 3 differ by more than 1%
    (by 1-2%, two in mid-2003 and MSFT on 2007-08-09, where TAQ sides with Compustat), none by more than 5%.
  - TAQ closing prices, September 2003 to November 2026: 527,579 company-days, 99.88% within 1%. TAQ's price is
    derived from trades and misses closing-auction moves: of the 653 days where it differs from Compustat by more
    than 1% (all before 2019, clustered in 2003-2005 and the 2008-09 crisis), CRSP's official close equals
    Compustat's on 652 and TAQ's on none.
  - 2025-2026, which CRSP does not cover yet: all 38,739 company-days within 1% of TAQ (largest gap 0.54%). This
    includes the sharp moves of 20 and 23 November 2026 (S&P 500 -3.7% and +4.7%; NVDA -14.0% and +31.5%), also
    confirmed by hand against the Nasdaq exchange record for NVDA, AAOI, MU, AMD, WDC and MPWR (30 of 30 closes).
  - 311 company-days (0.06%) have no independent record: Maxim's year on the pink sheets after its 2007 Nasdaq
    delisting (257), when-issued trading before the AbbVie, HPE and Philip Morris International spin-offs (34), and
    20 days around acquisitions, where Compustat repeats the last close for up to four trading days after the deal
    closes (Juniper, EFI, Walgreens, ...). Those repeats add at most one flat week at the end of a company's series;
    no nowcast is made after a company's last report.
- **Filing time is not announcement time.** The median 10-Q/10-K is accepted 5.7 days after the Compustat report
  date (10th percentile 0.4 days before, 90th 29 days after): the earnings press release usually comes first. E8
  therefore makes each nowcast the week before the earlier of the two, so the forecast never contains the
  market's reaction to the announced number, while the filter itself learns revenue only at the filing.
- **I/B/E/S fiscal periods** are calendar-month-rounded; for 52/53-week fiscal years an announcement can precede the
  rounded period end, so the period date is capped at the announcement (no look-ahead either way).
- **This I/B/E/S subscription has no revenue (SAL) estimates**, so the demand model's analyst channel uses
  revisions of the next-quarter EPS consensus instead of revenue consensus.
- **SEC EDGAR requires a declared User-Agent** with a contact. The connector reads it from the environment
  variable `SEC_USER_AGENT` at run time and refuses to run without it; it is never written to the repository,
  the cache or any result file. Requests are throttled below the SEC's 10 per second and cached under
  `data/raw/sec/`.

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
python -m marketpf fetch sec                      # open data; needs SEC_USER_AGENT="Your Name you@example.com"
python -m marketpf fetch price_check              # stored prices vs the S&P 500 (FRED); summary only
python scripts/check_prices_wrds.py               # every stored close vs CRSP and TAQ (WRDS); summary only
python -m marketpf experiment all                 # E1..E9 (full: about 2-3 hours on a laptop)
python -m marketpf export                         # web bundle, indexes, metadata
```

The WRDS connector reads only the username from the standard PostgreSQL password file
(`%APPDATA%\postgresql\pgpass.conf` or `~/.pgpass`, written by your own WRDS login) or `WRDS_USERNAME`; libpq reads
the password itself and the code never handles it. Without WRDS access the synthetic and open-data experiments
(E1-E6) still run and the real-data tests are skipped.
