"""Experiment bookkeeping: identifiers, provenance, timestamps and standardized result files.

Every experiment writes results/experiments/<ID>/ with

    result.json     metadata + summary + answer (schema: schemas/experiment-result.schema.json)
    tables/*.csv    every table the summary is computed from (tidy, one row per configuration and metric)
    web.json        the subset the terminal plots (kept small)
    qros-run.json   a quant-research-os run manifest (metrics only), so the central registry can ingest the run

and appends one line per run to results/runs.jsonl (an append-only log: experiment id, run id, config hash,
code version, timestamps).  ``data_class`` is always one of synthetic | historical | backtest | live, and is shown
next to every number in the terminal.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import platform
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

import marketpf
from marketpf.data.store import REPO

RESULTS = REPO / "results"
DATA_CLASSES = ("synthetic", "historical", "backtest", "live")


def utcnow() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def git_commit() -> dict:
    try:
        c = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, timeout=10)
        if c.returncode != 0:
            return {}
        # "dirty" = the code or configuration differs from the commit; results/ and web/data/ are outputs, which
        # earlier experiments of the same run rewrite, so they do not count
        s = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", "src", "config", "scripts",
                            "pyproject.toml", "requirements.txt"], cwd=REPO, capture_output=True, text=True, timeout=10)
        return {"commit": c.stdout.strip(), "dirty": bool(s.stdout.strip())}
    except (OSError, subprocess.SubprocessError):
        return {}


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]


def jsonable(x: Any):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return None if not np.isfinite(v) else round(v, 10)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (pd.Timestamp, dt.date, dt.datetime)):
        return str(x)
    return x


@dataclass
class Experiment:
    """One research experiment.  ``run(ctx)`` fills ctx.tables / ctx.summary / ctx.web and returns the answer."""
    id: str
    title: str
    question: str
    data_class: str
    method: str
    run: Callable
    expectation: str = ""
    tags: tuple = ()

    def __post_init__(self):
        if self.data_class not in DATA_CLASSES:
            raise ValueError(f"data_class must be one of {DATA_CLASSES}")


@dataclass
class Context:
    quick: bool
    seed: int
    tables: dict = field(default_factory=dict)
    summary: dict = field(default_factory=dict)
    web: dict = field(default_factory=dict)
    data: list = field(default_factory=list)
    config: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    failed: list = field(default_factory=list)

    def table(self, name: str, df: pd.DataFrame) -> pd.DataFrame:
        self.tables[name] = df
        return df

    def use_data(self, name: str, path: Path | None, source: str, license: str, timestamp_basis: str = "",
                 sha256: str | None = None):
        from marketpf.data.store import sha256_file
        entry = {"dataset": name, "source": source, "license": license, "timestamp_basis": timestamp_basis}
        if path is not None and Path(path).exists():
            entry["path"] = str(Path(path).resolve().relative_to(REPO)).replace("\\", "/") if str(path).startswith(str(REPO)) else Path(path).name
            entry["sha256"] = sha256_file(Path(path))
        elif sha256:
            entry["sha256"] = sha256
        self.data.append(entry)


def write_result(exp: Experiment, ctx: Context, answer: dict, started: str, seconds: float) -> Path:
    out = RESULTS / "experiments" / exp.id
    (out / "tables").mkdir(parents=True, exist_ok=True)
    cfg = {"quick": ctx.quick, "seed": ctx.seed, **ctx.config}
    run_id = f"{exp.id}-{started.replace(':', '').replace('-', '')[:15]}-{uuid.uuid4().hex[:6]}"
    meta = {
        "schema": "marketpf.experiment-result/1",
        "experiment_id": exp.id, "run_id": run_id, "title": exp.title, "question": exp.question,
        "method": exp.method, "expectation": exp.expectation, "data_class": exp.data_class, "tags": list(exp.tags),
        "model_version": marketpf.MODEL_VERSION, "package_version": marketpf.__version__,
        "code": {"language": "python", "python": platform.python_version(), "numpy": np.__version__,
                 "pandas": pd.__version__, **git_commit()},
        "config": cfg, "config_hash": config_hash(cfg), "started_at": started, "finished_at": utcnow(),
        "runtime_seconds": round(seconds, 2), "data_provenance": ctx.data,
        "answer": answer, "summary": ctx.summary, "notes": ctx.notes, "failed_or_negative": ctx.failed,
        "tables": sorted(f"tables/{k}.csv" for k in ctx.tables),
    }
    for name, df in ctx.tables.items():
        df.to_csv(out / "tables" / f"{name}.csv", index=False, float_format="%.8g", lineterminator="\n")
    (out / "result.json").write_text(json.dumps(jsonable(meta), indent=1), encoding="utf-8")
    (out / "web.json").write_text(json.dumps(jsonable({"id": exp.id, "title": exp.title, "data_class": exp.data_class,
                                                        "answer": answer, "summary": ctx.summary, **ctx.web}),
                                             separators=(",", ":")), encoding="utf-8")
    _write_qros(exp, meta, out)
    with open(RESULTS / "runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"experiment_id": exp.id, "run_id": run_id, "config_hash": meta["config_hash"],
                            "model_version": meta["model_version"], "started_at": started,
                            "finished_at": meta["finished_at"], "quick": ctx.quick, **git_commit()}) + "\n")
    return out


def _write_qros(exp: Experiment, meta: dict, out: Path) -> None:
    metrics = {}
    for k, v in (meta.get("answer", {}).get("metrics") or {}).items():
        if isinstance(v, (int, float)) and v is not None and np.isfinite(v):
            metrics[k] = float(v)
    if not metrics:
        return
    doc = {"schema": "qros.run-manifest/1", "project": "market-particle-filter",
           "experiment": {"name": f"{exp.id} {exp.title}", "family": exp.id.split("-")[0], "tags": list(exp.tags),
                          "notes": exp.question},
           "code": {"language": "python", **meta["code"]}, "params": meta["config"],
           "data": [d for d in meta["data_provenance"] if "sha256" in d] or [], "results": {"metrics": metrics},
           "seed": meta["config"].get("seed"), "started_at": meta["started_at"], "finished_at": meta["finished_at"]}
    (out / "qros-run.json").write_text(json.dumps(jsonable(doc), indent=1), encoding="utf-8")


def execute(exp: Experiment, quick: bool = False, seed: int = 20261127) -> dict:
    ctx = Context(quick=quick, seed=seed)
    started = utcnow()
    t0 = time.perf_counter()
    print(f"[{exp.id}] {exp.title} ({'quick' if quick else 'full'})", flush=True)
    answer = exp.run(ctx)
    secs = time.perf_counter() - t0
    path = write_result(exp, ctx, answer, started, secs)
    print(f"[{exp.id}] done in {secs:.1f}s -> {path.relative_to(REPO)}", flush=True)
    return answer
