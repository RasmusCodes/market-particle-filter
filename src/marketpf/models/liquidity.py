"""Market liquidity as a latent factor seen through several imperfect measures.

    lambda_t = mu + phi (lambda_{t-1} - mu) + sigma eps_t          log-illiquidity (higher = less liquid)
    log spread_t   = a_s + b_s lambda_t + e_s       (quoted or high-low spread estimate)
    log Amihud_t   = a_a + b_a lambda_t + e_a       (|return| / dollar volume)
    log turnover_t = a_v - b_v lambda_t + e_v       (volume / shares outstanding; falls when liquidity dries up)

Each measure is noisy in its own way (single days with tiny volume make Amihud explode; spreads are missing on
some days), so the errors are Student-t and any channel may be missing.  It is a direct instance of the
multi-channel model (docs/math/08); ``liquidity_model`` only fixes the layout.  No real-data experiment uses it
yet; tests/test_models.py checks it recovers a known simulated path.
"""
from __future__ import annotations

import math

from marketpf.models.multichannel import Channel, Column, LatentProcess, MultiChannelModel


def liquidity_model(mu: float = 0.0, phi: float = 0.95, sigma: float = 0.15, loadings=(1.0, 1.2, 0.8),
                    intercepts=(0.0, 0.0, 0.0), scales=(0.3, 0.5, 0.4), nu: float = 4.0,
                    family: str = "student_t") -> MultiChannelModel:
    sd0 = sigma / math.sqrt(1 - phi * phi)
    proc = LatentProcess(F=[[phi]], d=[mu * (1 - phi)], Q=[[sigma ** 2]], m0=[mu], P0=[[sd0 ** 2]],
                         state_names=("log_illiquidity",))
    (bs, ba, bv), (a_s, a_a, a_v), (ss, sa, sv) = loadings, intercepts, scales
    chans = [Channel("log spread", [bs], a_s, family, ss, nu, kind="liquidity"),
             Channel("log Amihud illiquidity", [ba], a_a, family, sa, nu, kind="liquidity"),
             Channel("log turnover", [-bv], a_v, family, sv, nu, kind="liquidity")]
    return MultiChannelModel(proc, chans, [Column(0, 0), Column(1, 0), Column(2, 0)])
