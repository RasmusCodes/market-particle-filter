"""Demand strength: a latent weekly demand-growth state observed through six noisy, delayed, mixed-frequency channels.

State (weekly):  d_t = mu + rho (d_{t-1} - mu) + sigma eps_t          year-on-year log growth of underlying demand

Channels (each a linear functional of the state path, with its own delay and noise; docs/math/08):

    revenue        company's quarterly YoY revenue growth = average of d over the 13 weeks of the fiscal quarter,
                   first-reported in the 10-Q/10-K and available at its acceptance time (SEC; Compustat RDQ in the
                   comparison run): a *delayed, temporally aggregated* observation
    industry       first-release industrial production YoY of the company's NAICS industry (ALFRED) = a + b x
                   average of d over the month, published ~2-3 weeks after the month
    peers          median YoY revenue growth of same-industry companies reporting that week = a + b x average of d
                   over their quarter
    analyst        revision of the next-quarter EPS consensus scaled by price = b (d_t - d_{t-4})  (news)
    alt            YoY growth of monthly Wikipedia page views = a + b x average of d over the month
    returns        weekly excess stock return = b (d_t - d_{t-1})  (news about demand moves the price)

A delayed observation with delay L weeks is put in the column for delay L (one column per possible delay), so the
same channel can arrive with different lags.  Monthly channels' noise is inflated by sqrt(3): their errors overlap
(12-month windows) and three monthly readings should not count as three independent looks at one quarter.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from marketpf.models.multichannel import Channel, Column, LatentProcess, MultiChannelModel

REV_DELAYS = list(range(1, 17))
PEER_DELAYS = list(range(1, 17))
IND_DELAYS = list(range(0, 9))
ALT_DELAYS = list(range(0, 3))
QUARTER_TAPS = tuple((l, 1.0 / 13.0) for l in range(13))
MONTH_TAPS = tuple((l, 0.25) for l in range(4))
CHANNELS = ("revenue", "industry", "peers", "analyst", "alt", "returns")


@dataclass
class DemandParams:
    mu: float = 0.05
    rho_w: float = 0.98
    sigma_w: float = 0.03
    rev_scale: float = 0.01
    ind_a: float = 0.0
    ind_b: float = 0.5
    ind_scale: float = 0.1
    peer_a: float = 0.0
    peer_b: float = 0.5
    peer_scale: float = 0.1
    alt_a: float = 0.0
    alt_b: float = 0.2
    alt_scale: float = 0.3
    an_b: float = 0.01
    an_scale: float = 0.01
    ret_b: float = 0.5
    ret_scale: float = 0.05
    family: str = "gaussian"        # noise family of every channel except revenue
    nu: float = 4.0

    def to_dict(self):
        return asdict(self)


def build_model(p: DemandParams) -> MultiChannelModel:
    var0 = p.sigma_w ** 2 / max(1e-9, 1 - p.rho_w ** 2)
    proc = LatentProcess(F=[[p.rho_w]], d=[p.mu * (1 - p.rho_w)], Q=[[p.sigma_w ** 2]], m0=[p.mu], P0=[[var0]],
                         state_names=("demand_growth",))
    f, nu = p.family, p.nu
    chans = [
        Channel("revenue", [1.0], 0.0, "gaussian", p.rev_scale, taps=QUARTER_TAPS, kind="financial results"),
        Channel("industry", [p.ind_b], p.ind_a, f, p.ind_scale, nu, taps=MONTH_TAPS, kind="industry shipments"),
        Channel("peers", [p.peer_b], p.peer_a, f, p.peer_scale, nu, taps=QUARTER_TAPS, kind="competitor performance"),
        Channel("analyst", [p.an_b], 0.0, f, p.an_scale, nu, taps=((0, 1.0), (4, -1.0)), kind="analyst estimates"),
        Channel("alt", [p.alt_b], p.alt_a, f, p.alt_scale, nu, taps=MONTH_TAPS, kind="alternative data"),
        Channel("returns", [p.ret_b], 0.0, f, p.ret_scale, nu, taps=((0, 1.0), (1, -1.0)), kind="stock price"),
    ]
    cols = ([Column(0, d, f"revenue@{d}") for d in REV_DELAYS] + [Column(1, d, f"industry@{d}") for d in IND_DELAYS]
            + [Column(2, d, f"peers@{d}") for d in PEER_DELAYS] + [Column(3, 0, "analyst")]
            + [Column(4, d, f"alt@{d}") for d in ALT_DELAYS] + [Column(5, 0, "returns")])
    return MultiChannelModel(proc, chans, cols)


def column_map(model: MultiChannelModel) -> dict:
    return {c.label: j for j, c in enumerate(model.columns)}


def assemble(T: int, events: dict, model: MultiChannelModel, channels=CHANNELS) -> np.ndarray:
    """events: {'revenue': [(k_avail, delay, value)], ..., 'analyst': [(k, 0, v)], 'returns': [(k, 0, v)]}."""
    cmap = column_map(model)
    y = np.full((T, len(model.columns)), np.nan)
    for ch in channels:
        for k, delay, v in events.get(ch, []):
            lab = ch if ch in ("analyst", "returns") else f"{ch}@{delay}"
            j = cmap.get(lab)
            if j is not None and 0 <= k < T and np.isfinite(v):
                y[k, j] = v
    return y


def nowcast_lags(delay_at_release: int) -> list[int]:
    """At the step before the release, the quarter's 13 weeks sit at lags delay-1 .. delay+11."""
    return [delay_at_release - 1 + l for l in range(13)]
