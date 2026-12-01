# Interfaces: Python, command line, REST API and exported files

## Python

```python
import numpy as np
from marketpf import BootstrapFilter, kalman_filter, CounterRNG
from marketpf.models.stochastic_vol import StochasticVolatility

model = StochasticVolatility(mu=-9.0, phi=0.97, sigma=0.2)
x, y = model.simulate(500, np.random.default_rng(0))          # known truth
res = BootstrapFilter(model, N=5000, resampling="systematic", ess_threshold=0.5, seed=1,
                      track_genealogy=True, compute_pit=True).run(y)
res.loglik, res.ess, res.resampled, res.mean, res.quantiles[0.05], res.to_frame()
```

Models (`marketpf.models`): `LocalLevelModel`, `AR1PlusNoise`, `LinearGaussianModel`, `UNGM`, `NonlinearityFamily`,
`HeavyTailedLevel`, `StochasticVolatility`, `JumpDiffusionLevel`, `MertonCreditModel`, `MultiChannelModel` (with
`LatentProcess`, `Channel`, `Column`). Any object with `sample_initial`, `sample_transition` and `log_likelihood`
works with the filter. Kalman family: `kalman_filter`, `rts_smoother`, `extended_kalman_filter`,
`unscented_kalman_filter` (`marketpf.core.kalman`). Applications: `marketpf.apps.fair_value`, `marketpf.apps.demand`.

## Command line

```
python -m marketpf selftest                 # 10-second engine check against exact answers
python -m marketpf fetch <stage>...         # universe wrds alfred wiki french build | all
python -m marketpf experiment E1 ... [--quick]   # or 'all'
python -m marketpf export                   # web bundle + indexes + project metadata
python -m marketpf serve [--port 8861]      # REST API (needs fastapi, uvicorn)
```

## REST API (optional)

| method | path | returns |
|---|---|---|
| GET | `/health` | status, package and model version |
| GET | `/project` | `project.json` |
| GET | `/experiments` | `results/index.json` |
| GET | `/experiments/{id}` | full result record (`E7` or `E7-fairvalue`) |
| GET | `/experiments/{id}/tables/{name}` | one table as CSV |
| GET | `/schemas`, `/schemas/{name}` | JSON Schemas |
| POST | `/filter/run` | bootstrap particle filter (+ Kalman where it applies) on a posted series |

`POST /filter/run` body: `{"y": [..., null, ...], "model": "local_level" | "student_t_level" |
"stochastic_volatility" | "jump_diffusion", "N": 2000, "resampling": "systematic", "ess_threshold": 0.5,
"sigma_x": 0.1, "sigma_y": 0.1, ...}`. Interactive documentation at `/docs` once the server runs.

## Exported files (for the central platform; no service needed)

| file | schema | content |
|---|---|---|
| `project.json` | `schemas/project.schema.json` (`rasmusquant.project/1`) | name, category, versions, entry points, outputs, experiments |
| `rts.yaml` | quant-terminal SDK manifest | name, category, summary, companies, data sources, outputs |
| `results/index.json` | `marketpf.index/1` | every experiment: id, data class, answer, metrics, run id, config hash, timestamps |
| `results/experiments/<ID>/result.json` | `schemas/experiment-result.schema.json` | full record incl. data provenance (dataset, source, licence, timestamp basis, sha256) |
| `results/experiments/<ID>/tables/*.csv` | tidy CSV | the tables each answer is computed from |
| `results/experiments/<ID>/qros-run.json` | `qros.run-manifest/1` | quant-research-os run manifest (metrics) |
| `results/rts_experiments.json` | quant-terminal SDK | experiments with explicit out-of-sample flag and result kind |
| `results/runs.jsonl` | one JSON object per line | append-only run log (experiment id, run id, config hash, model version, commit) |
| `web/data/manifest.json` | `marketpf.web-manifest/1` | what the terminal reads: experiment index, datasets, schemas, downloads |

Every record carries `data_class` (`synthetic`, `historical`, `backtest` or `live`), `model_version`
(`mpf-1.0.0`), the run identifier and UTC timestamps.
