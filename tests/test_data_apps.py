"""Observation schema (no look-ahead), weekly panels, ALFRED parsing, fair-value and demand applications,
exports and the optional API.  Tests marked `data` need the locally built real data and are skipped otherwise."""
import json
import math

import numpy as np
import pandas as pd
import pytest

from marketpf.apps import demand as dm
from marketpf.apps import fair_value as fv
from marketpf.apps.panel import anchor_series, step_of, weekly_grid
from marketpf.core.kalman import kalman_filter
from marketpf.data.schema import OBS_COLUMNS, as_of, latest_known, make_obs, ny_to_utc
from marketpf.export import mathdoc


def _obs(src, avail, value=1.0):
    return pd.DataFrame({"entity": "X", "series": "s", "channel": "c", "source_time": [src], "available_time": [avail],
                         "value": [value], "source": "synthetic", "timestamp_basis": "synthetic", "license": "open"})


def test_make_obs_rejects_values_published_before_their_period():
    ok = make_obs(_obs("2020-03-31", "2020-04-20"))
    assert list(ok.columns) == OBS_COLUMNS and str(ok["available_time"].dt.tz) == "UTC"
    with pytest.raises(ValueError, match="before the period"):
        make_obs(_obs("2020-03-31", "2020-02-01"))
    with pytest.raises(ValueError, match="timestamp_basis"):
        make_obs(_obs("2020-03-31", "2020-04-20").assign(timestamp_basis="guess"))


def test_as_of_and_vintages():
    rows = pd.concat([_obs("2020-01-31", "2020-02-15", 1.0), _obs("2020-01-31", "2020-03-15", 1.5),
                      _obs("2020-02-29", "2020-03-15", 2.0)])
    o = make_obs(rows)
    assert len(as_of(o, "2020-02-20")) == 1
    lk = latest_known(o, "2020-03-20")
    assert sorted(lk["value"]) == [1.5, 2.0]          # the revised January value replaces the first release


def test_ny_to_utc_handles_daylight_saving():
    t = ny_to_utc(pd.Series(["2024-01-15", "2024-07-15"]), 16, 0)
    assert list(t.dt.hour) == [21, 20]


def test_weekly_grid_steps_never_use_future_data():
    g = weekly_grid("2024-01-01", "2024-03-01")
    k = step_of(pd.Series(pd.to_datetime(["2024-01-05 20:00", "2024-01-05 22:00"], utc=True)), g)
    # 16:00 New York = 21:00 UTC on 5 Jan 2024: before the close -> that week; after -> next week
    assert k[0] == 0 and k[1] == 1


def test_anchor_uses_only_past_multiples():
    g = weekly_grid("2010-01-01", "2016-12-31")
    T = len(g)
    px = pd.DataFrame({"log_price": np.log(np.linspace(10, 30, T)), "mcap": np.linspace(10, 30, T) * 100})
    ev = pd.DataFrame({"available_time": g[::13] + pd.Timedelta(hours=-1), "ttm": np.linspace(50, 150, len(g[::13]))})
    a = anchor_series(px, ev, g, window=104, min_hist=52)
    k = np.flatnonzero(np.isfinite(a))
    assert k.size > 10 and k.min() >= 52
    # changing the future must not change any past anchor
    px2 = px.copy(); px2.loc[300:, "mcap"] *= 5
    b = anchor_series(px2, ev, g, window=104, min_hist=52)
    assert np.allclose(a[:300], b[:300], equal_nan=True)


def test_fair_value_model_recovers_truth_in_simulation():
    from marketpf.experiments.e5_fusion import TRUE, simulate_world
    v, m, lp, tgt, an = simulate_world(TRUE, 300, np.random.default_rng(3))
    model = fv.build_model(TRUE, v0=float(lp[0]), persistent_anchor_error=False)
    kf = kalman_filter(fv.prepare(lp, TRUE, tgt, an), model.linear_gaussian())
    z = (kf.mean[26:, 0] - v[26:]) / kf.sd[26:, 0]
    assert 0.8 < np.mean(np.abs(z) < 1.645) <= 1.0          # calibrated 90% intervals
    res = fv.run_filter(lp, TRUE, tgt, an, N=1500, seed=1, quantiles=fv.SUMMARY_Q, persistent_anchor_error=False)
    s = fv.posterior_summary(res, lp)
    bad = fv.run_filter(lp, TRUE, tgt, an, N=200, seed=1, quantiles=(0.5,), persistent_anchor_error=False)
    with pytest.raises(ValueError, match="quantiles"):
        fv.posterior_summary(bad, lp)
    assert s["ci95"][0] <= s["fair_value_median"] <= s["ci95"][1] and 0 <= s["p_price_below_value"] <= 1
    sc = fv.scenario_probabilities(res, TRUE, lp[-1], n_paths=4000)
    assert all(0 <= v_ <= 1 for k_, v_ in sc.items() if k_.startswith("P("))
    assert sc["P(drop>10% at 13w)"] >= sc["P(drop>20% at 13w)"] >= sc["P(drop>30% at 13w)"]


def test_fair_value_price_channel_transform():
    p = fv.FairValueParams(phi=0.9)
    lp = np.array([1.0, 1.1, 1.05])
    y = fv.prepare(lp, p, channels=("price",))
    assert y[0, 0] == 1.0 and np.isnan(y[1:, 0]).all()
    assert np.allclose(y[1:, 1], lp[1:] - 0.9 * lp[:-1]) and np.isnan(y[:, 2:]).all()


def test_fair_value_mle_runs_on_small_problem():
    from marketpf.experiments.e5_fusion import TRUE, simulate_world
    series = []
    for s in range(2):
        v, m, lp, tgt, an = simulate_world(TRUE, 200, np.random.default_rng(10 + s))
        series.append((lp, tgt, an))
    fitted, info = fv.fit_gaussian_mle(series, fv.FairValueParams(g=0.0), maxiter=60)
    assert np.isfinite(info["loglik"]) and 0 < fitted.phi < 1 and fitted.sigma_v > 0
    assert info["loglik"] == pytest.approx(fv.pooled_loglik(series, fitted), abs=1e-9)
    # a restart from the end point can only improve the likelihood
    again, info2 = fv.fit_gaussian_mle(series, fitted, maxiter=30)
    assert info2["loglik"] >= info["loglik"] - 1e-9


def test_fair_value_mle_parallel_path_is_identical():
    from marketpf.experiments.e5_fusion import TRUE, simulate_world
    series = []
    for s in range(3):
        v, m, lp, tgt, an = simulate_world(TRUE, 150, np.random.default_rng(20 + s))
        series.append((lp, tgt, an))
    a, ia = fv.fit_gaussian_mle(series, fv.FairValueParams(g=0.0), maxiter=25, workers=1)
    b, ib = fv.fit_gaussian_mle(series, fv.FairValueParams(g=0.0), maxiter=25, workers=2)
    assert ia["loglik"] == ib["loglik"] and a.to_dict() == b.to_dict()     # same optimization path, bit for bit


def test_demand_model_layout_and_nowcast_lags():
    p = dm.DemandParams()
    model = dm.build_model(p)
    assert model.max_lag == max(dm.REV_DELAYS) + 12
    cmap = dm.column_map(model)
    T = 80
    events = {"revenue": [(30, 4, 0.1)], "returns": [(10, 0, 0.02)], "industry": [(12, 2, 0.05)]}
    y = dm.assemble(T, events, model)
    assert y[30, cmap["revenue@4"]] == 0.1 and y[10, cmap["returns"]] == 0.02 and y[12, cmap["industry@2"]] == 0.05
    assert np.isfinite(y).sum() == 3
    assert dm.nowcast_lags(4) == list(range(3, 16))
    kf = kalman_filter(y, model.linear_gaussian())
    assert np.isfinite(kf.loglik)


def test_mathdoc_renders_mathml():
    html = mathdoc.render("# T\n\nInline $x_t = \\phi x_{t-1}$ and\n\n$$\\frac{a}{b}$$\n\n- item *one*\n\n| a | b |\n|---|---|\n| 1 | 2 |\n")
    assert "<math" in html and "<li>" in html and "<table" in html and "\x00" not in html


@pytest.mark.data
def test_real_observation_tables_have_no_lookahead():
    from marketpf.data import store
    for name in ["prices", "fundamentals", "fundamentals_sec", "analyst_targets", "analyst_eps", "eps_actuals",
                 "industry", "alt_attention", "market_return"]:
        if not store.available(name):
            continue
        o = store.load_obs(name)
        assert (o["available_time"] >= o["source_time"] - pd.Timedelta(days=1)).all(), name
        assert set(o["license"]) <= {"open", "licensed"}


def test_rts_log_uses_the_terminal_vocabulary():
    """The quant terminal keeps only its own metric names and result kinds and drops entries without a real metric;
    rts.yaml must declare the log as the experiment list (experiments: sdk_only)."""
    import json
    from pathlib import Path
    from marketpf.export.bundle import RTS_METRICS, RTS_RESULT_KINDS
    root = Path(__file__).resolve().parents[1]
    log = json.loads((root / "results" / "rts_experiments.json").read_text(encoding="utf-8"))
    assert len(log) >= 20 and len({e["name"] for e in log}) == len(log)
    for e in log:
        assert set(e["metrics"]) <= RTS_METRICS and set(e["metrics"]) - {"n_obs", "corr", "beta", "volatility"}, e["name"]
        assert e["result_kind"] in RTS_RESULT_KINDS and isinstance(e["oos"], bool) and e["verdict"] and e["hypothesis"]
        assert all(isinstance(v, float) and np.isfinite(v) for v in e["metrics"].values()), e["name"]
    assert 'experiments: "sdk_only"' in (root / "rts.yaml").read_text(encoding="utf-8")


def test_price_check_flags_a_vendor_wide_glitch():
    from marketpf.data.pipeline import panel_vs_index
    rng = np.random.default_rng(5)
    days = pd.bdate_range("2024-01-01", periods=300)
    mkt = rng.normal(0, 0.01, len(days))
    index = pd.Series(100 * np.exp(np.cumsum(mkt)), index=days)
    rets = mkt[:, None] + rng.normal(0, 0.01, (len(days), 30))
    rets[150] -= 0.08                                    # every stock stored 8% too low on one day ...
    rets[151] += 0.08                                    # ... and back the next: a stale or mis-scaled day
    prices = pd.DataFrame(50 * np.exp(np.cumsum(rets, axis=0)), index=days)
    summary, per_day = panel_vs_index(prices, index)
    assert summary["days"] == len(days) - 1 and summary["correlation"] > 0.8
    assert summary["flagged_days"] == 2 and set(per_day.index[per_day["flag"]]) == {days[150], days[151]}
    clean, _ = panel_vs_index(prices.iloc[:140], index)
    assert clean["flagged_days"] == 0


@pytest.mark.data
def test_sec_first_prints_are_unique_per_quarter():
    from marketpf.data import store
    if not store.available("fundamentals_sec"):
        pytest.skip("SEC fundamentals not built")
    o = store.load_obs("fundamentals_sec")
    rev = o[o["series"] == "revenue"]
    assert not rev.duplicated(["entity", "source_time"]).any()       # one first print per company-quarter
    assert (rev["value"] > 0).all() and (rev["timestamp_basis"] == "sec_acceptance").all()
    lag = (rev["available_time"] - rev["source_time"]).dt.days
    assert lag.median() < 60                                        # most 10-Qs within ~40-45 days of quarter end


@pytest.mark.data
def test_universe_is_formed_without_survivorship():
    from marketpf.data.pipeline import load_universe
    u = load_universe()
    assert u["formation_date"] == "2015-12-31" and len(u["fair_value"]) >= 50
    tickers = {r["ticker"] for r in u["demand"]}
    assert {"EMC", "LLTC", "ATML"} <= tickers          # acquired after 2015, kept in the panel


def test_api_endpoints():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from marketpf.api.server import app
    c = TestClient(app)
    assert c.get("/health").json()["status"] == "ok"
    r = c.post("/filter/run", json={"y": [0.0, 0.1, None, 0.3, 0.2], "model": "local_level", "N": 500})
    assert r.status_code == 200
    body = r.json()
    assert len(body["mean"]) == 5 and body["kalman"]["exact"] and abs(body["loglik"] - body["kalman"]["loglik"]) < 1.0
    assert c.post("/filter/run", json={"y": [0.01, -0.02, 0.005], "model": "stochastic_volatility"}).status_code == 200
    assert c.get("/schemas").status_code == 200
