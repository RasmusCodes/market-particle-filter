"""Export: standardized results for other systems and the data bundle the web terminal reads.

    python -m marketpf export

writes
    web/data/manifest.json             project metadata, experiment index, data provenance, schemas, downloads
    web/data/experiments/<ID>.json     one file per experiment (metadata + answer + the series the terminal plots)
    web/data/downloads/<ID>/*.csv      publishable result tables (derived results only for licensed data)
    web/data/math.html                 docs/math/*.md rendered to HTML with MathML (no JavaScript math library)
    web/data/schemas/*.json            JSON Schemas of the exported files
    results/index.json                 machine-readable experiment index (same content as the manifest's list)
    results/rts_experiments.json       experiment index in the quant terminal's SDK format
    project.json, rts.yaml             project metadata for the central Rasmus Quant platform
"""
from __future__ import annotations

import datetime as dt
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import marketpf
from marketpf.data import store
from marketpf.data.schema import TIMESTAMP_BASES
from marketpf.export import mathdoc

REPO = store.REPO
WEB = REPO / "web" / "data"
RESULTS = REPO / "results" / "experiments"
SCHEMAS = REPO / "schemas"

# tables that are row-level licensed data or too large to be useful downloads are never published
NOT_PUBLISHED = {"E7-fairvalue": set(), "E8-demand": set()}
DESCRIPTIONS = {
    "a_summary": "summary by setting", "b_summary": "summary by setting", "c_summary": "summary by setting",
    "summary": "summary by setting", "oos_scores": "out-of-sample scores by model", "forecast_scores": "forecast scores by variant and horizon",
    "scores": "nowcast scores by variant (SEC first-reported revenue)",
    "nowcasts": "every nowcast with its realized value (SEC first-reported revenue)",
    "scores_compustat": "nowcast scores by variant (Compustat stored revenue, comparison)",
    "nowcasts_compustat": "every nowcast with its realized value (Compustat stored revenue, comparison)",
    "calibration_regressions_compustat": "channel calibration regressions (Compustat stored revenue, comparison)",
    "fundamentals_source_comparison": "first-reported SEC values vs Compustat stored values: the same scores side by side",
    "parameter_sensitivity": "each variant vs price only for both fundamentals sources and three parameter fits "
                             "(Holm-adjusted within each combination)",
    "value_gap_ic": "rank information coefficients", "value_gap_spread": "quintile spread returns",
    "parameters": "estimated parameters", "calibration_regressions": "channel calibration regressions",
}

DATASETS = [
    ("prices", "Compustat daily security file (comp.secd) via WRDS", "licensed", "exchange_close"),
    ("fundamentals", "Compustat quarterly fundamentals (comp.fundq) via WRDS", "licensed", "compustat_rdq"),
    ("fundamentals_sec", "SEC EDGAR XBRL company facts: first-reported quarterly revenue and net income", "open", "sec_acceptance"),
    ("analyst_targets", "I/B/E/S price-target summary (ibes.ptgsumu) via WRDS", "licensed", "ibes_statpers"),
    ("analyst_eps", "I/B/E/S EPS consensus summary (ibes.statsumu_epsus) via WRDS", "licensed", "ibes_statpers"),
    ("eps_actuals", "I/B/E/S EPS actuals (ibes.actu_epsus) via WRDS", "licensed", "ibes_announcement"),
    ("industry", "ALFRED first-release industrial production by NAICS (Federal Reserve G.17)", "open", "alfred_vintage"),
    ("alt_attention", "Wikimedia monthly page views (English Wikipedia, agent=user)", "open", "wikimedia_monthly"),
    ("market_return", "Ken French data library, daily Mkt-RF + RF", "open", "french_library"),
]


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def dataset_rows() -> list[dict]:
    rows = []
    for name, src, lic, basis in DATASETS:
        entry = {"name": name, "source": src, "license": lic, "timestamp_basis": basis, "rows": None, "coverage": "not built"}
        if store.available(name):
            df = store.load_obs(name)
            entry["rows"] = int(len(df))
            entry["entities"] = int(df["entity"].nunique())
            entry["coverage"] = f"{df['source_time'].min():%Y-%m-%d} to {df['source_time'].max():%Y-%m-%d}"
        rows.append(entry)
    return rows


def export_experiments() -> tuple[list[dict], list[dict]]:
    (WEB / "experiments").mkdir(parents=True, exist_ok=True)
    index, downloads = [], []
    for d in sorted(RESULTS.glob("*/result.json")):
        res = json.loads(d.read_text(encoding="utf-8"))
        web = json.loads((d.parent / "web.json").read_text(encoding="utf-8"))
        eid = res["experiment_id"]
        pub = []
        dl_dir = WEB / "downloads" / eid
        dl_dir.mkdir(parents=True, exist_ok=True)
        for t in sorted((d.parent / "tables").glob("*.csv")):
            if t.stem in NOT_PUBLISHED.get(eid, set()):
                continue
            shutil.copy2(t, dl_dir / t.name)
            rel = f"downloads/{eid}/{t.name}"
            pub.append(rel)
            downloads.append({"path": rel, "experiment": eid, "bytes": (dl_dir / t.name).stat().st_size,
                              "description": DESCRIPTIONS.get(t.stem, t.stem.replace("_", " "))})
        meta = {k: res.get(k) for k in ("experiment_id", "run_id", "title", "question", "method", "expectation",
                                        "data_class", "model_version", "package_version", "config_hash", "started_at",
                                        "finished_at", "runtime_seconds", "notes", "failed_or_negative", "data_provenance")}
        meta["code_commit"] = res.get("code", {}).get("commit")
        shutil.copy2(d, dl_dir / "result.json")
        downloads.append({"path": f"downloads/{eid}/result.json", "experiment": eid,
                          "bytes": (dl_dir / "result.json").stat().st_size, "description": "full result record (metadata, answer, provenance)"})
        out = {"id": eid, **meta, "answer": res["answer"], "summary": web.get("summary", {}),
               "web": {k: v for k, v in web.items() if k not in ("id", "title", "data_class", "answer", "summary")},
               "downloads": pub}
        (WEB / "experiments" / f"{eid}.json").write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
        index.append({"id": eid, "title": res["title"], "data_class": res["data_class"], "question": res["question"],
                      "answer": res["answer"]["text"], "metrics": res["answer"].get("metrics", {}),
                      "run_id": res["run_id"], "model_version": res["model_version"], "config_hash": res["config_hash"],
                      "started_at": res["started_at"], "finished_at": res["finished_at"],
                      "runtime_seconds": res["runtime_seconds"], "quick": bool(res["config"].get("quick")),
                      "result": f"results/experiments/{eid}/result.json"})
    return index, downloads


def project_metadata(index: list[dict]) -> dict:
    return {
        "schema": "rasmusquant.project/1",
        "name": "Market Particle Filter", "slug": "market-particle-filter", "package": "marketpf",
        "version": marketpf.__version__, "model_version": marketpf.MODEL_VERSION,
        "category": "research_tools",
        "summary": "Nonlinear Bayesian state-estimation laboratory for financial markets: sequential Monte Carlo from "
                   "scratch, Kalman-family comparisons, timestamped multi-channel data, probabilistic fair value and "
                   "demand nowcasting, nine research experiments.",
        "repository": "https://github.com/RasmusCodes/market-particle-filter",
        "homepage": "https://rasmuscodes.github.io/projects/market-particle-filter/",
        "license": "MIT", "languages": ["Python", "JavaScript"],
        "entry_points": {"cli": "python -m marketpf", "api": "python -m marketpf serve", "terminal": "web/index.html"},
        "outputs": {"experiment_results": "results/experiments/<ID>/result.json",
                    "experiment_index": "results/index.json", "quant_terminal_index": "results/rts_experiments.json",
                    "qros_manifests": "results/experiments/<ID>/qros-run.json", "web_bundle": "web/data/manifest.json"},
        "schemas": sorted(f"schemas/{p.name}" for p in SCHEMAS.glob("*.json")),
        "data_classes": ["synthetic", "historical", "backtest", "live"],
        "experiments": [{"id": x["id"], "title": x["title"], "data_class": x["data_class"], "run_id": x["run_id"]} for x in index],
        "companies": ["NVDA", "NFLX", "AAOI", "MSFT"],
        "generated_at": _now(),
    }


# The RTS quant terminal reads results/rts_experiments.json in its own vocabulary (quant-terminal
# rtshf/extract/common.py METRIC_KEYS and the experiments.result_kind column): other metric names are ignored, and an
# entry with no metric besides n_obs / corr / beta / volatility is dropped.  So: one entry per tested claim, with the
# claim's own test statistic, and rts.yaml says that this log is the project's experiment list (experiments: sdk_only).
RTS_METRICS = {"sharpe", "sortino", "calmar", "alpha", "t_stat", "p_value", "ic", "ir", "hit_rate", "cagr", "ann_return",
               "total_return", "max_drawdown", "volatility", "turnover", "beta", "r2", "mae", "rmse", "mape", "brier",
               "log_loss", "auc", "accuracy", "pnl", "corr", "n_obs"}
RTS_RESULT_KINDS = {"historical_backtest", "simulation", "statistical_study", "forecast_evaluation", "live", "paper",
                    "synthetic_demo"}


def _rts_entry(res: dict, name: str, kind: str, metrics: dict, *, oos: bool, verdict: str, hypothesis: str, period: str,
               dataset: str, costs: str | None = None, note: str = "") -> dict:
    bad = set(metrics) - RTS_METRICS
    if bad:
        raise ValueError(f"{name}: metrics outside the RTS vocabulary: {sorted(bad)}")
    if kind not in RTS_RESULT_KINDS:
        raise ValueError(f"{name}: result_kind {kind!r} is not one of the RTS kinds")
    if not set(metrics) - {"n_obs", "corr", "beta", "volatility"}:
        raise ValueError(f"{name}: the terminal drops an entry without a metric besides n_obs/corr/beta/volatility")
    return {"name": name, "metrics": {k: float(v) for k, v in metrics.items()}, "logged": res["finished_at"], "oos": oos,
            "costs": costs, "result_kind": kind, "period": period, "hypothesis": hypothesis, "verdict": verdict,
            "dataset": dataset, "experiment_id": res["experiment_id"], "run_id": res["run_id"],
            "data_class": res["data_class"], "model_version": res["model_version"], "note": note}


def rts_experiments() -> list[dict]:
    """The experiment log for the RTS terminal, every value read from results/experiments/<ID>/ (result.json, tables).
    E9 is a single-firm case study without a test statistic and is described in docs/RESULTS.md only."""
    def res(eid):
        return json.loads((RESULTS / eid / "result.json").read_text(encoding="utf-8"))

    def tab(eid, name):
        return pd.read_csv(RESULTS / eid / "tables" / f"{name}.csv")

    def fmt_p(p):
        return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
    out = []
    sim = "simulation"
    # E1-E5: Monte Carlo studies with a known truth
    r = res("E1-particles")
    if r:
        m = r["answer"]["metrics"]
        a = tab("E1-particles", "a_summary")
        out.append(_rts_entry(r, "MPF-E1: the particle filter's error falls like N^-1/2", sim,
                              {"rmse": m["rel_rmse_T200_N1000"], "n_obs": len(a)}, oos=False,
                              verdict=f"yes: slope {m['slope']:.2f} (theory -0.50); at T = 200 and N = 1,000 the error is "
                                      f"{m['rel_rmse_T200_N1000']:.1%} of the posterior sd",
                              hypothesis="error of the filtered mean against the exact Kalman posterior, across N and T",
                              period="synthetic", dataset="simulated local-level model (exact answer known)",
                              note="rmse = error of the filtered mean in posterior sds at T = 200, N = 1,000; n_obs = (T, N) settings"))
    r = res("E2-resampling")
    m = r["answer"]["metrics"]
    c = tab("E2-resampling", "c_summary")
    no_delay = float(c[(c["delay"] == 0) & (c["tau"] == 0.5)]["rel_rmse"].iloc[0])
    out.append(_rts_entry(r, "MPF-E2a: resampling only when the effective sample size drops loses nothing", sim,
                          {"rmse": m["lowinfo_adaptive"]}, oos=False,
                          verdict=f"yes: error {m['lowinfo_adaptive']:.3f} posterior sds adaptive against {m['lowinfo_always']:.3f} "
                                  f"resampling every step; never resampling collapses ({m['highinfo_never']:.1f})",
                          hypothesis="filter error with noisy observations: resample every step vs when ESS < N/2",
                          period="synthetic", dataset="simulated local-level models", note="rmse in posterior sds"))
    out.append(_rts_entry(r, "MPF-E2b: a delayed channel costs path diversity that adaptive schedules cannot avoid", sim,
                          {"rmse": m["delay40_rel_rmse"]}, oos=False,
                          verdict=f"yes: a precise channel delayed 40 steps is filtered with error {m['delay40_rel_rmse']:.3f} "
                                  f"posterior sds against {no_delay:.3f} without delay",
                          hypothesis="filter error of a precise channel as its publication delay grows",
                          period="synthetic", dataset="simulated local-level model with a delayed channel", note="rmse in posterior sds"))
    r = res("E3-outliers")
    m = r["answer"]["metrics"]
    out.append(_rts_entry(r, "MPF-E3: a heavy-tailed likelihood makes the filter robust to outliers", sim,
                          {"rmse": m["rmse_k50_t"]}, oos=False,
                          verdict=f"yes: with 2% outliers of 50 noise sds the Student-t filter's error is {m['rmse_k50_t']:.4f} "
                                  f"against {m['rmse_k50_kf']:.4f} for the Kalman filter; it costs {m['clean_cost_t']:+.1%} "
                                  "without outliers",
                          hypothesis="filter error under contaminated observations: Gaussian vs Student-t vs mixture likelihood",
                          period="synthetic", dataset="simulated local level with injected outliers"))
    r = res("E4-nonlinear")
    t4 = tab("E4-nonlinear", "rmse_ratios")
    cases = [("bimodality (UNGM)", 1, "EKF", "bimodal benchmark (UNGM): extended Kalman filter"),
             ("bimodality (UNGM)", 1, "UKF", "bimodal benchmark (UNGM): unscented Kalman filter"),
             ("tails", 2.5, "KF (moment-matched)", "Student-t noise with 2.5 degrees of freedom: Kalman filter"),
             ("jumps", 0.1, "KF (moment-matched)", "jumps in 10% of steps: Kalman filter"),
             ("vol of vol", 0.3, "QML Kalman (log r^2)", "stochastic volatility (vol of vol 0.3): log-r^2 Kalman filter"),
             ("nonlinearity", 2, "UKF", "strong smooth nonlinearity (kappa = 2): unscented Kalman filter")]
    for i, (dial, level, kt, label) in enumerate(cases):
        row = t4[(t4["dial"] == dial) & (np.isclose(t4["level"], level)) & (t4["kalman_type"] == kt)].iloc[0]
        better = row["mse_diff_t"] > 2
        out.append(_rts_entry(r, f"MPF-E4{'abcdef'[i]}: particle filter vs {label}", sim,
                              {"t_stat": row["mse_diff_t"], "n_obs": row["datasets"]}, oos=False,
                              verdict=(f"particle filter more accurate: RMSE ratio {row['rmse_ratio']:.2f}, better in "
                                       f"{int(row['datasets_pf_better'])} of {int(row['datasets'])} datasets" if better else
                                       f"not significantly different: RMSE ratio {row['rmse_ratio']:.2f}, particle filter better in "
                                       f"{int(row['datasets_pf_better'])} of {int(row['datasets'])} datasets"),
                              hypothesis="pooled RMSE of the Kalman-type filter vs the particle filter; paired t over datasets",
                              period="synthetic", dataset="20 simulated datasets per setting",
                              note="t_stat = paired t of the squared-error difference (Kalman-type minus particle filter)"))
    r = res("E5-fusion")
    m = r["answer"]["metrics"]
    out.append(_rts_entry(r, "MPF-E5a: targets and fundamental anchors improve the fair-value estimate (assumptions hold)", sim,
                          {"rmse": m["rmse_all"]}, oos=False,
                          verdict=f"yes: RMSE {m['rmse_all']:.3f} with all channels against {m['rmse_price_only']:.3f} with price "
                                  f"only; 90% intervals cover {m['coverage_all']:.0%}",
                          hypothesis="fair-value error with price only vs price, analyst targets and anchors",
                          period="synthetic", dataset="simulated fair-value world (known truth)", note="rmse in log points"))
    out.append(_rts_entry(r, "MPF-E5b: treating persistent analyst errors as white noise makes the filter overconfident", sim,
                          {"rmse": tab("E5-fusion", "a_summary").set_index("variant").loc["all, target error assumed white", "rmse"]},
                          oos=False, verdict=f"yes: 90% intervals cover {m['coverage_naive_target']:.0%}",
                          hypothesis="coverage of 90% intervals when a persistent target error is modelled as white noise",
                          period="synthetic", dataset="simulated fair-value world (known truth)", note="rmse in log points"))
    # E6: daily density forecasts of the US market, out of sample
    r = res("E6-volatility")
    s6 = tab("E6-volatility", "oos_scores").set_index("model")
    per6, ds6 = "parameters 1963-2004; test 2005-2026", "Ken French daily US market return (open data)"
    for code, model, what in [("a", "SV-Gaussian PF", "log score"), ("b", "SV-t PF", "log score"),
                              ("c", "QML Kalman", "log score"), ("d", "SV-Gaussian PF", "QLIKE")]:
        x = s6.loc[model]
        loss = "logscore" if what == "log score" else "qlike"
        t, p = x[f"dm_{loss}_vs_garch_t"], x[f"dm_{loss}_vs_garch_p_holm"]
        better = t < 0 and p < 0.05
        worse = t > 0 and p < 0.05
        out.append(_rts_entry(r, f"MPF-E6{code}: {model} vs GARCH(1,1), one-day {what}", "forecast_evaluation",
                              {"t_stat": t, "p_value": p, "n_obs": x["n_test_days"]}, oos=True,
                              verdict=("better than GARCH" if better else "worse than GARCH" if worse else "no difference")
                                      + f" (Holm-adjusted {fmt_p(p)})",
                              hypothesis=f"Diebold-Mariano test of the daily {what} against GARCH(1,1) (negative t = better)",
                              period=per6, dataset=ds6,
                              note="p_value is Holm-adjusted over the 8 comparisons with GARCH (4 models x 2 losses)"))
    # E7: fair value of 53 large caps, out of sample
    r = res("E7-fairvalue")
    fs = tab("E7-fairvalue", "forecast_scores").set_index(["variant", "h"])
    vs = tab("E7-fairvalue", "variants_vs_price_only").set_index(["variant", "h"])
    ic = tab("E7-fairvalue", "value_gap_ic").set_index(["signal", "h"])
    sp = tab("E7-fairvalue", "value_gap_spread").set_index("signal")
    ps = tab("E7-fairvalue", "parameter_sensitivity").set_index(["fundamentals", "parameters", "variant", "h"])
    per7 = "parameters 2008-2015; test 2019-2026"
    ds7 = "53 US large caps: Compustat prices, I/B/E/S targets, first-reported SEC fundamentals"
    a = fs.loc[("all channels", 13)]
    out.append(_rts_entry(r, "MPF-E7a: fair-value posterior vs random walk, 13-week price forecasts", "forecast_evaluation",
                          {"t_stat": a["dm_t"], "p_value": a["p_value_holm"], "n_obs": a["n_dates"]}, oos=True,
                          verdict=("worse than a random walk" if a["crps_diff_vs_rw"] > 0 else "better than a random walk")
                                  + f" (CRPS {a['crps']:.4f} vs {fs.loc[('random walk', 13), 'crps']:.4f}, "
                                    f"Holm-adjusted {fmt_p(a['p_value_holm'])})",
                          hypothesis="Diebold-Mariano test of 13-week CRPS against a random walk with trailing volatility "
                                     "(date-averaged, Newey-West)", period=per7, dataset=ds7,
                          note="n_obs = forecast dates; p_value Holm-adjusted over every variant and horizon"))
    v = vs.loc[("all channels", 13)]
    cf = ps.loc[("SEC first reported", "fit on Compustat data", "all channels", 13)]
    word = lambda d, p: ("worse" if d > 0 else "better") if p < 0.05 else "not significantly different"
    sec_word = word(v["crps_diff_vs_price_only"], v["p_value_holm"])
    cf_word = word(cf["crps_diff_vs_price_only"], cf["p_value_holm"])
    out.append(_rts_entry(r, "MPF-E7b: analyst targets and anchors improve the model's own 13-week forecasts", "forecast_evaluation",
                          {"t_stat": v["dm_t"], "p_value": v["p_value_holm"]}, oos=True,
                          verdict=("depends on the fitted persistence: " if sec_word != cf_word else "")
                                  + (f"{sec_word} under the fit on first prints (t {v['dm_t']:+.1f}, Holm-adjusted "
                                     f"{fmt_p(v['p_value_holm'])}), {cf_word} under the fit on Compustat's history (t "
                                     f"{cf['dm_t']:+.1f}, Holm-adjusted {fmt_p(cf['p_value_holm'])})"),
                          hypothesis="CRPS of all channels vs price only, same model and parameters (DM test)",
                          period=per7, dataset=ds7,
                          note="p_value Holm-adjusted over every variant and horizon; table parameter_sensitivity: data "
                               "source x parameter fit, Holm-adjusted within each combination"))
    g = ic.loc[("gap (Kalman, all channels)", 13)]
    out.append(_rts_entry(r, "MPF-E7c: the value gap ranks 13-week returns", "forecast_evaluation",
                          {"ic": g["mean_ic"], "t_stat": g["nw_t"], "n_obs": g["n_weeks"]}, oos=True,
                          verdict=("not supported" if abs(g["nw_t"]) < 2 else "supported") +
                                  f" (rank IC {g['mean_ic']:+.3f}, Newey-West t {g['nw_t']:.2f})",
                          hypothesis="weekly cross-sectional Spearman IC of E[v] - p with 13-week total returns",
                          period=per7, dataset=ds7))
    q = sp.loc["gap (Kalman, all channels)"]
    out.append(_rts_entry(r, "MPF-E7d: value-gap quintile spread after costs", "historical_backtest",
                          {"ann_return": q["annualized_net"], "t_stat": q["t_gross"], "n_obs": q["rebalances"]}, oos=True,
                          costs="stated", verdict=f"{q['annualized_net']:+.1%} a year after 40 bp per rebalance",
                          hypothesis="most minus least undervalued quintile, 4-week holding",
                          period=per7, dataset=ds7,
                          note="ann_return is a fraction (net of costs); t_stat is for the gross spread"))
    # E8: revenue nowcasts of 56 hardware and semiconductor makers, out of sample
    r = res("E8-demand")
    s8 = tab("E8-demand", "scores").set_index(["variant", "filter"])
    per8 = "calibration 2005-2016; releases 2019-2026"
    ds8 = "56 hardware and semiconductor makers: first-reported SEC revenue, ALFRED, I/B/E/S, Wikimedia, prices"
    k = s8.loc[("all channels", "Kalman")]
    out.append(_rts_entry(r, "MPF-E8a: six-channel Kalman nowcast vs history-only AR(1)", "forecast_evaluation",
                          {"rmse": k["rmse_pp"], "t_stat": k["dm_t_vs_ar1"], "p_value": k["p_vs_ar1"], "n_obs": k["n"]}, oos=True,
                          verdict=("better than the AR(1)" if (k["p_vs_ar1"] < 0.05 and k["dm_t_vs_ar1"] < 0) else
                                   "not better than the AR(1)") + f" ({k['rmse_pp']:.1f} vs "
                                  f"{s8.loc[('AR(1), history only', 'baseline'), 'rmse_pp']:.1f} pp, {fmt_p(k['p_vs_ar1'])})",
                          hypothesis="squared nowcast error vs a history-only AR(1), week before each first public disclosure "
                                     "(DM on quarter averages)", period=per8, dataset=ds8, note="rmse in percentage points of YoY growth"))
    out.append(_rts_entry(r, "MPF-E8b: fusing five more channels improves on revenue alone", "forecast_evaluation",
                          {"rmse": k["rmse_pp"], "t_stat": k["dm_t_vs_revenue_only"], "p_value": k["p_vs_revenue_only"],
                           "n_obs": k["n"]}, oos=True,
                          verdict=f"yes ({k['rmse_pp']:.1f} vs {s8.loc[('revenue only', 'Kalman'), 'rmse_pp']:.1f} pp, "
                                  f"{fmt_p(k['p_vs_revenue_only'])}), but only level with the AR(1)",
                          hypothesis="squared nowcast error, all channels vs the revenue-only state-space model (DM)",
                          period=per8, dataset=ds8, note="rmse in percentage points of YoY growth"))
    pf = s8.loc[("all channels", "particle (Student-t channels)")]
    out.append(_rts_entry(r, "MPF-E8c: heavy-tailed particle filter nowcast vs history-only AR(1)", "forecast_evaluation",
                          {"rmse": pf["rmse_pp"], "t_stat": pf["dm_t_vs_ar1"], "p_value": pf["p_vs_ar1_holm"], "n_obs": pf["n"]},
                          oos=True, verdict=f"not better after a Holm correction for 10 comparisons (p = {pf['p_vs_ar1']:.3f}, "
                                            f"adjusted {pf['p_vs_ar1_holm']:.2f})",
                          hypothesis="squared nowcast error vs a history-only AR(1) (DM), Holm-adjusted",
                          period=per8, dataset=ds8, note="p_value is Holm-adjusted; rmse in percentage points"))
    return out


def write_rts(index: list[dict]) -> None:
    """RTS quant-terminal files: rts.yaml (manifest) and results/rts_experiments.json (experiment log)."""
    lines = ["# RTS quant terminal manifest. See quant-terminal/sdk/rts_sdk.py.",
             'name: "Market Particle Filter"', 'category: "research_tools"',
             'summary: "Particle filters from scratch vs Kalman filters; latent volatility, fair value and demand from '
             'timestamped multi-channel data; nine experiments with stated out-of-sample results."',
             'companies: ["NVDA", "NFLX", "AAOI", "MSFT"]',
             'data_sources: ["SEC EDGAR XBRL", "WRDS Compustat", "WRDS I/B/E/S", "ALFRED", "Ken French data library", "Wikimedia pageviews"]',
             'outputs: ["results/index.json", "results/rts_experiments.json", "web/data/manifest.json"]',
             "# The experiment list is results/rts_experiments.json (one entry per tested claim); results the terminal",
             "# would infer from prose or tables are not used.",
             'experiments: "sdk_only"']
    (REPO / "rts.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log = rts_experiments()
    (REPO / "results" / "rts_experiments.json").write_text(json.dumps(log, indent=1) + "\n", encoding="utf-8")


def export_all() -> None:
    WEB.mkdir(parents=True, exist_ok=True)
    index, downloads = export_experiments()
    sch_dir = WEB / "schemas"
    sch_dir.mkdir(exist_ok=True)
    schemas = []
    for p in sorted(SCHEMAS.glob("*.json")):
        shutil.copy2(p, sch_dir / p.name)
        schemas.append(f"schemas/{p.name}")
    meta = project_metadata(index)
    (REPO / "project.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    (REPO / "results" / "index.json").write_text(json.dumps({"schema": "marketpf.index/1", "generated_at": meta["generated_at"],
                                                            "model_version": meta["model_version"], "experiments": index}, indent=1), encoding="utf-8")
    write_rts(index)
    html = mathdoc.render_dir(REPO / "docs" / "math")
    (WEB / "math.html").write_text(html, encoding="utf-8")
    manifest = {"schema": "marketpf.web-manifest/1", **{k: meta[k] for k in ("name", "version", "model_version", "repository", "generated_at")},
                "experiments": index, "datasets": dataset_rows(), "timestamp_bases": TIMESTAMP_BASES, "schemas": schemas,
                "downloads": downloads}
    (WEB / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"exported {len(index)} experiments, {len(downloads)} downloads, math.html {len(html) / 1024:.0f} kB -> {WEB}")
