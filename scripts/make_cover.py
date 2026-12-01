"""Cover image for the project page: the particle cloud of the bimodal UNGM benchmark against the truth and the EKF.

    python scripts/make_cover.py  -> site/cover.png (1600 x 900)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from marketpf.core.bootstrap import BootstrapFilter
from marketpf.core.kalman import extended_kalman_filter
from marketpf.models.nonlinear import UNGM

OUT = Path(__file__).resolve().parents[1] / "site" / "cover.png"


def main():
    m = UNGM()
    x, y = m.simulate(60, np.random.default_rng(4))
    res = BootstrapFilter(m, 3000, seed=2, quantiles=(0.05, 0.95), snapshot_steps="all").run(y)
    ekf = extended_kalman_filter(y, m.nonlinear_gaussian())
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.parse_math": False})
    fig, ax = plt.subplots(figsize=(16, 9), dpi=100)
    fig.patch.set_facecolor("#fbfaf6"); ax.set_facecolor("#fbfaf6")
    rng = np.random.default_rng(0)
    for t, s in res.snapshots.items():
        idx = rng.choice(len(s["W"]), size=400, p=s["W"])          # draw from the weighted cloud for display
        ax.scatter(np.full(400, t) + rng.normal(0, 0.1, 400), s["x"][idx, 0], s=9, color="#6250d6", alpha=0.13, lw=0)
    ts = np.arange(len(y))
    ax.plot(ts, x[:, 0], color="#1a1a18", lw=2.2, ls="--", label="hidden state (truth)")
    ax.plot(ts, ekf.mean[:, 0], color="#eb6834", lw=2.0, label="extended Kalman filter")
    ax.plot(ts, res.mean[:, 0], color="#2a78d6", lw=2.4, label="particle filter mean")
    ax.set_xlim(-0.5, len(y) - 0.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color("#d3cec1"); ax.spines["bottom"].set_color("#d3cec1")
    ax.tick_params(colors="#6b6963", labelsize=15)
    ax.set_xlabel("time step", color="#6b6963", fontsize=16)
    ax.legend(loc="upper left", fontsize=17, frameon=False, labelcolor="#1a1a18")
    ax.set_title("Particles keep both modes of a bimodal posterior; a Kalman-type filter follows one", loc="left",
                 fontsize=22, color="#1a1a18", pad=16)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, facecolor=fig.get_facecolor())
    print("wrote", OUT)


if __name__ == "__main__":
    main()
