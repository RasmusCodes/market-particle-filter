"""Research experiments.  Each module defines EXPERIMENT (an ``Experiment``); ids are stable and cited everywhere.

    E1-particles     How many particles are necessary?                               synthetic
    E2-resampling    When does resampling cause information loss?                    synthetic
    E3-outliers      How robust is the filter to outliers?                           synthetic
    E4-nonlinear     When do nonlinear models outperform Kalman filters?             synthetic
    E5-fusion        Can multiple noisy observations improve fair value? (known truth) synthetic
    E6-volatility    Latent volatility of the US market: SV particle filter vs Kalman/GARCH/EWMA   historical
    E7-fairvalue     Fair value on 53 stocks: calibration, channel value, out-of-sample tests       historical
    E8-demand        Demand strength of 56 hardware/semiconductor makers: revenue nowcasts         historical
    E9-credit        Latent credit risk of Wolfspeed before its 2025 Chapter 11 (case study)       historical
"""
from __future__ import annotations

import importlib

MODULES = {
    "E1": "e1_particles", "E2": "e2_resampling", "E3": "e3_outliers", "E4": "e4_nonlinear", "E5": "e5_fusion",
    "E6": "e6_volatility", "E7": "e7_fair_value", "E8": "e8_demand", "E9": "e9_credit",
}


def get(eid: str):
    key = eid.split("-")[0].upper()
    if key not in MODULES:
        raise KeyError(f"unknown experiment {eid!r}; choose from {list(MODULES)}")
    return importlib.import_module(f"marketpf.experiments.{MODULES[key]}").EXPERIMENT


def run_experiments(ids, quick: bool = False) -> int:
    from marketpf.experiments.common import execute
    ids = list(MODULES) if ids == ["all"] else ids
    for eid in ids:
        exp = get(eid)
        execute(exp, quick=quick)
    return 0
