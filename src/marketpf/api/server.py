"""Optional REST API over the stored results and the filtering engine (FastAPI).

    python -m marketpf serve --port 8861        then open http://127.0.0.1:8861/docs

Endpoints
    GET  /health                         status and versions
    GET  /project                        project.json (platform metadata)
    GET  /experiments                    results/index.json (every experiment: id, data class, answer, run id, timestamps)
    GET  /experiments/{id}               the full result record (schema marketpf.experiment-result/1)
    GET  /experiments/{id}/tables/{name} one result table as CSV
    GET  /schemas  /schemas/{name}       JSON Schemas of the exported files
    POST /filter/run                     run a bootstrap particle filter (and the Kalman filter where it applies) on a
                                         posted series; returns log-likelihood, ESS, resampling events and posterior bands
The central platform never needs this service: every output also exists as a file.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

import marketpf
from marketpf.core.bootstrap import BootstrapFilter
from marketpf.core.kalman import kalman_filter
from marketpf.data.store import REPO
from marketpf.models.heavy_tailed import HeavyTailedLevel
from marketpf.models.jump_diffusion import JumpDiffusionLevel
from marketpf.models.linear_gaussian import LocalLevelModel
from marketpf.models.stochastic_vol import StochasticVolatility

app = FastAPI(title="Market Particle Filter API", version=marketpf.__version__,
              description="Results, schemas and an on-demand particle filter. Synthetic, historical and backtest results "
                          "are labelled by data class; nothing here is investment advice.")
RES = REPO / "results"


def _json(p: Path):
    if not p.exists():
        raise HTTPException(404, f"{p.relative_to(REPO)} not found (run the experiments and `python -m marketpf export`)")
    return json.loads(p.read_text(encoding="utf-8"))


@app.get("/health")
def health():
    return {"status": "ok", "version": marketpf.__version__, "model_version": marketpf.MODEL_VERSION}


@app.get("/project")
def project():
    return _json(REPO / "project.json")


@app.get("/experiments")
def experiments():
    return _json(RES / "index.json")


@app.get("/experiments/{eid}")
def experiment(eid: str):
    hits = [p for p in (RES / "experiments").glob("*") if p.name == eid or p.name.split("-")[0] == eid.upper()]
    if not hits:
        raise HTTPException(404, f"unknown experiment {eid}")
    return _json(hits[0] / "result.json")


@app.get("/experiments/{eid}/tables/{name}", response_class=PlainTextResponse)
def experiment_table(eid: str, name: str):
    p = RES / "experiments" / eid / "tables" / (name if name.endswith(".csv") else f"{name}.csv")
    if not p.exists() or ".." in name:
        raise HTTPException(404, "table not found")
    return p.read_text(encoding="utf-8")


@app.get("/schemas")
def schemas():
    return sorted(p.name for p in (REPO / "schemas").glob("*.json"))


@app.get("/schemas/{name}")
def schema(name: str):
    return _json(REPO / "schemas" / name)


class FilterRequest(BaseModel):
    y: list[Optional[float]] = Field(..., description="observations; null = missing", min_length=2, max_length=20000)
    model: Literal["local_level", "student_t_level", "stochastic_volatility", "jump_diffusion"] = "local_level"
    sigma_x: float = Field(0.1, gt=0)
    sigma_y: float = Field(0.1, gt=0)
    nu: float = Field(4.0, gt=2)
    jump_prob: float = Field(0.02, ge=0, le=1)
    jump_sd: float = Field(0.1, gt=0)
    sv_mu: float = -9.0
    sv_phi: float = Field(0.97, gt=-1, lt=1)
    N: int = Field(2000, ge=10, le=100000)
    resampling: Literal["systematic", "stratified", "multinomial", "residual"] = "systematic"
    ess_threshold: float = Field(0.5, ge=0, le=1)
    seed: int = 0


@app.post("/filter/run")
def filter_run(req: FilterRequest):
    y = np.array([np.nan if v is None else v for v in req.y], dtype=float)
    first = float(y[np.isfinite(y)][0]) if np.isfinite(y).any() else 0.0
    if req.model == "local_level":
        m = LocalLevelModel(req.sigma_x, req.sigma_y, m0=first, s0=1.0)
    elif req.model == "student_t_level":
        m = HeavyTailedLevel(req.sigma_x, req.sigma_y, "student_t", nu=req.nu, m0=first, s0=1.0)
    elif req.model == "jump_diffusion":
        m = JumpDiffusionLevel(sigma=req.sigma_x, jump_prob=req.jump_prob, jump_sd=req.jump_sd, obs_scale=req.sigma_y,
                               m0=first, s0=1.0)
    else:
        m = StochasticVolatility(req.sv_mu, req.sv_phi, req.sigma_x)
    res = BootstrapFilter(m, req.N, resampling=req.resampling, ess_threshold=req.ess_threshold, seed=req.seed,
                          quantiles=(0.05, 0.5, 0.95)).run(y)
    out = {"model": req.model, "N": req.N, "loglik": res.loglik, "resampling_events": int(res.resampled.sum()),
           "ess": res.ess.round(3).tolist(), "mean": res.mean[:, 0].round(6).tolist(),
           "q05": res.quantiles[0.05][:, 0].round(6).tolist(), "q95": res.quantiles[0.95][:, 0].round(6).tolist(),
           "seconds": round(res.meta["seconds"], 4), "data_class": "user-supplied"}
    spec = m.linear_gaussian() if hasattr(m, "linear_gaussian") else None
    if spec is not None:
        k = kalman_filter(y, spec)
        out["kalman"] = {"loglik": k.loglik, "mean": k.mean[:, 0].round(6).tolist(),
                         "exact": req.model == "local_level"}
    return out
