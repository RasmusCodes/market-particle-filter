"""SEC first-reported fundamentals: the rules of data/sec.py on a small synthetic filing history (no network)."""
import math

import numpy as np
import pandas as pd
import pytest

from marketpf.data import sec


def _fact(start, end, val, accn, form, filed):
    return {"start": start, "end": end, "val": val, "accn": accn, "form": form, "filed": filed}


COMPANYFACTS = {"facts": {"us-gaap": {
    "Revenues": {"units": {"USD": [
        _fact("2020-01-01", "2020-03-31", 100e6, "A1", "10-Q", "2020-05-01"),     # first print of Q1 2020
        _fact("2019-01-01", "2019-03-31", 90e6, "A1", "10-Q", "2020-05-01"),      # year-ago comparative in A1
        _fact("2020-07-01", "2020-09-30", 120e6, "A3", "10-Q", "2020-11-01"),
        _fact("2020-01-01", "2020-09-30", 330e6, "A3", "10-Q", "2020-11-01"),     # nine months year to date
        _fact("2020-01-01", "2020-12-31", 460e6, "A4", "10-K", "2021-02-20"),     # fiscal year -> Q4 = 130
        _fact("2021-01-01", "2021-03-31", 120e6, "A5", "10-Q", "2021-05-01"),
        _fact("2020-01-01", "2020-03-31", 95e6, "A5", "10-Q", "2021-05-01"),      # Q1 2020 restated a year later
        _fact("2020-04-01", "2020-06-30", 1e6, "X9", "8-K", "2020-07-20"),        # not a 10-Q/10-K: ignored
        _fact("2020-04-01", "2020-06-30", 0.0, "A2", "10-Q", "2020-08-01"),       # zero revenue (shell): ignored
    ]}},
    "RevenueFromContractWithCustomerExcludingAssessedTax": {"units": {"USD": [
        _fact("2020-01-01", "2020-03-31", 99e6, "A1", "10-Q", "2020-05-01"),      # lower priority than Revenues
        _fact("2020-04-01", "2020-06-30", 110e6, "A2", "10-Q", "2020-08-01"),     # the only tag for Q2 2020
    ]}},
    "NetIncomeLoss": {"units": {"USD": [
        _fact("2020-01-01", "2020-03-31", -5e6, "A1", "10-Q", "2020-05-01"),
        _fact("2020-04-01", "2020-06-30", 7e6, "A2", "10-Q", "2020-08-01"),
    ]}},
}}}
ACCN = ["A1", "A2", "A3", "A4", "A5"]
SUBMISSIONS = {"filings": {"recent": {
    "accessionNumber": ACCN, "form": ["10-Q", "10-Q", "10-Q", "10-K", "10-Q"],
    "filingDate": ["2020-05-01", "2020-08-01", "2020-11-01", "2021-02-20", "2021-05-01"],
    "acceptanceDateTime": ["2020-05-01T20:05:12.000Z", "2020-08-01T20:10:00.000Z", "2020-11-01T21:00:00.000Z",
                           "2021-02-20T11:30:00.000Z", "2021-05-01T20:00:00.000Z"]}, "files": []}}


@pytest.fixture
def fake_sec(monkeypatch):
    def fake(url, name, refresh=False, min_interval=0.0):
        return COMPANYFACTS if name.startswith("companyfacts_") else SUBMISSIONS if name.startswith("submissions_") else {}
    monkeypatch.setattr(sec, "sec_json", fake)
    sec._facts.cache_clear()
    yield
    sec._facts.cache_clear()


def test_first_print_wins_and_priority_within_filing(fake_sec):
    q = sec.quarterly_series(1234, sec.REVENUE_TAGS, positive=True).set_index("end")
    assert q.loc[pd.Timestamp("2020-03-31"), "val"] == 100e6          # not the 95 restated in A5, not the 99 tag
    assert q.loc[pd.Timestamp("2020-03-31"), "accn"] == "A1"
    assert q.loc[pd.Timestamp("2020-06-30"), "val"] == 110e6          # lower-priority tag when it is the only one
    assert q.loc[pd.Timestamp("2019-03-31"), "accn"] == "A1"          # a comparative is a first print too (late)
    assert 1e6 not in set(q["val"])                                  # 8-K facts are ignored


def test_derived_fourth_quarter(fake_sec):
    q = sec.quarterly_series(1234, sec.REVENUE_TAGS, positive=True).set_index("end")
    q4 = q.loc[pd.Timestamp("2020-12-31")]
    assert bool(q4["derived"]) and q4["val"] == pytest.approx(130e6) and q4["accn"] == "A4"
    assert not q.drop(pd.Timestamp("2020-12-31"))["derived"].any()


def test_like_for_like_growth_uses_the_same_filing(fake_sec):
    q = sec.quarterly_series(1234, sec.REVENUE_TAGS, positive=True)
    yoy = pd.Series(sec.like_for_like_yoy(1234, q).values, index=q["end"])
    assert yoy[pd.Timestamp("2020-03-31")] == pytest.approx(math.log(100 / 90))
    assert yoy[pd.Timestamp("2021-03-31")] == pytest.approx(math.log(120 / 95))   # restated base, same basis
    assert np.isnan(yoy[pd.Timestamp("2020-12-31")])                              # derived Q4: no comparative


def test_observations_carry_acceptance_times(fake_sec):
    firms = pd.DataFrame([{"gvkey": "999999", "ticker": "TEST", "cik": 1234}])
    obs, log = sec.build_observations(firms)
    rev = obs[obs["series"] == "revenue"].sort_values("source_time").reset_index(drop=True)
    assert len(rev) == 6                                   # Q1 2019 (comparative) .. Q1 2021, Q4 2020 derived
    q1 = rev.iloc[1]                                       # Q1 2020
    assert q1["value"] == pytest.approx(100.0)             # USD millions, first print
    assert q1["source_ref"] == "A1:Revenues"
    assert q1["available_time"] == pd.Timestamp("2020-05-01T20:05:12Z")
    assert rev.iloc[0]["available_time"] == q1["available_time"]   # the comparative is known only from A1
    assert (obs["timestamp_basis"] == "sec_acceptance").all() and (obs["license"] == "open").all()
    assert (rev["vintage"] == "derived Q4 = FY - 9M").sum() == 1
    assert (obs["available_time"] >= obs["source_time"]).all()                    # nothing known before period end
    ni = obs[obs["series"] == "net_income"]
    assert sorted(ni["value"].round(6)) == [-5.0, 7.0]
    assert set(log["series"]) == {"revenue", "net_income"}


def test_user_agent_is_required(monkeypatch):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    with pytest.raises(RuntimeError):
        sec.user_agent()


def test_panel_store_rejects_unknown_source():
    from marketpf.apps.panel import PanelStore
    with pytest.raises(ValueError):
        PanelStore("bloomberg")
