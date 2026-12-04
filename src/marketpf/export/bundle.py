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
    "parameter_sensitivity": "each variant vs price only for both fundamentals sources and both parameter fits",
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


def write_rts(index: list[dict]) -> None:
    """Quant-terminal SDK files (format of quant-terminal/sdk/rts_sdk.py), written without importing it."""
    lines = ["# RTS quant terminal manifest (optional). See quant-terminal/sdk/rts_sdk.py.",
             'name: "Market Particle Filter"', 'category: "research_tools"',
             'summary: "Particle filters from scratch vs Kalman filters; latent volatility, fair value and demand from '
             'timestamped multi-channel data; nine experiments with stated out-of-sample results."',
             'companies: ["NVDA", "NFLX", "AAOI", "MSFT"]',
             'data_sources: ["SEC EDGAR XBRL", "WRDS Compustat", "WRDS I/B/E/S", "ALFRED", "Ken French data library", "Wikimedia pageviews"]',
             'outputs: ["results/index.json", "results/rts_experiments.json", "web/data/manifest.json"]']
    (REPO / "rts.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    items = []
    for x in index:
        kind = {"synthetic": "simulation", "historical": "historical_oos", "backtest": "historical_backtest"}.get(x["data_class"], x["data_class"])
        items.append({"name": f"{x['id']} {x['title']}", "metrics": {k: v for k, v in (x["metrics"] or {}).items() if isinstance(v, (int, float))},
                      "oos": x["data_class"] == "historical", "costs": "stated" if x["id"] == "E7-fairvalue" else "n/a",
                      "result_kind": kind, "period": None, "hypothesis": x["question"], "verdict": x["answer"][:400],
                      "dataset": x["data_class"], "logged": x["finished_at"]})
    (REPO / "results" / "rts_experiments.json").write_text(json.dumps(items, indent=1), encoding="utf-8")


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
