"""Diagnostics for particle systems: path degeneracy, likelihood-estimator variability, calibration and scoring.

Path degeneracy.  Resampling duplicates some particles and kills others, so tracing today's particles back in time
they coalesce: a few steps back they descend from a handful of ancestors, far enough back from one.  The *filter*
is unaffected (it only needs today's cloud), but anything that uses the past of the paths (smoothing, delayed
observations, lagged channels) is estimated from very few distinct values.  ``ancestry`` reconstructs the
lineages from the recorded ancestor indices, ``unique_ancestors`` counts the distinct ancestors at every lag.

Calibration.  If the model is right, the probability integral transform u_t = F(y_t | y_{0:t-1}) of each observation
under the filter's one-step predictive distribution is iid U(0, 1) (Dawid 1984; Diebold, Gunther & Tay 1998).
A U-shaped PIT histogram means the predictive is too narrow (overconfident), a hump means too wide.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy import stats


# ------------------------------------------------------------------------------------------------ genealogy
def ancestry(genealogy: np.ndarray, t_end: Optional[int] = None) -> np.ndarray:
    """anc[s, i] = index (in the particle array of step s) of the ancestor of final particle i, s = 0..t_end."""
    G = np.asarray(genealogy)
    t_end = G.shape[0] - 1 if t_end is None else t_end
    N = G.shape[1]
    anc = np.empty((t_end + 1, N), dtype=np.int64)
    cur = np.arange(N)
    anc[t_end] = cur
    for s in range(t_end, 0, -1):
        cur = G[s][cur]
        anc[s - 1] = cur
    return anc


def unique_ancestors(genealogy: np.ndarray, t_end: Optional[int] = None) -> np.ndarray:
    """Number of distinct ancestors at each earlier step of the particles alive at t_end."""
    anc = ancestry(genealogy, t_end)
    return np.array([np.unique(row).size for row in anc])


def coalescence_lag(genealogy: np.ndarray, t_end: Optional[int] = None) -> Optional[int]:
    """Steps back from t_end to the most recent common ancestor of all particles (None if not yet coalesced)."""
    u = unique_ancestors(genealogy, t_end)
    ones = np.flatnonzero(u == 1)
    if ones.size == 0:
        return None
    return int(len(u) - 1 - ones.max())


def genealogy_smoother(snapshots: dict, genealogy: np.ndarray, final_weights: np.ndarray) -> np.ndarray:
    """Smoothed means E[x_s | y_{0:T-1}] from the surviving paths (needs snapshot_steps='all').

    This is the naive 'trajectory' smoother: unbiased in the limit, but its variance explodes for s far from T
    because the paths have coalesced (see ``unique_ancestors``)."""
    T = genealogy.shape[0]
    anc = ancestry(genealogy)
    out = np.zeros((T, snapshots[0]["x"].shape[1]))
    for s in range(T):
        out[s] = final_weights @ snapshots[s]["x"][anc[s]]
    return out


# ------------------------------------------------------------------------------------------------ likelihood
def loglik_replicates(make_filter, y, n_rep: int, seed0: int = 0) -> np.ndarray:
    """Run ``make_filter(seed)`` n_rep times on the same data; returns the log-likelihood estimates."""
    return np.array([make_filter(seed0 + r).run(y).loglik for r in range(n_rep)])


def loglik_summary(ll: np.ndarray, exact: Optional[float] = None) -> dict:
    """Mean, sd and (if the exact value is known) the bias of log-likelihood estimates, plus the relative bias of
    the *likelihood* itself, E[p^]/p - 1, which should be ~0 (unbiasedness) up to Monte Carlo error."""
    ll = np.asarray(ll, dtype=float)
    out = {"n": int(ll.size), "mean": float(ll.mean()), "sd": float(ll.std(ddof=1)) if ll.size > 1 else 0.0}
    if exact is not None:
        out["bias_log"] = out["mean"] - exact
        m = ll.max()
        out["likelihood_ratio_mean"] = float(np.exp(m - exact) * np.mean(np.exp(ll - m)))
        out["predicted_bias_log"] = -0.5 * out["sd"] ** 2
    return out


# ------------------------------------------------------------------------------------------------ calibration
def pit_test(pit: np.ndarray, bins: int = 10) -> dict:
    """Histogram and Kolmogorov-Smirnov test of PIT values against U(0, 1)."""
    u = np.asarray(pit, dtype=float)
    u = u[np.isfinite(u)]
    if u.size < 5:
        return {"n": int(u.size)}
    counts, _ = np.histogram(u, bins=bins, range=(0, 1))
    ks = stats.kstest(u, "uniform")
    chi2 = stats.chisquare(counts)
    return {"n": int(u.size), "counts": counts.tolist(), "ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue),
            "chi2_p": float(chi2.pvalue), "tail_freq_5pct": float(np.mean((u < 0.025) | (u > 0.975)))}


def coverage(truth: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    truth, lower, upper = map(lambda a: np.asarray(a, float), (truth, lower, upper))
    ok = np.isfinite(truth) & np.isfinite(lower) & np.isfinite(upper)
    return float(np.mean((truth[ok] >= lower[ok]) & (truth[ok] <= upper[ok])))


def crps_weighted(x: np.ndarray, w: np.ndarray, y: float) -> float:
    """Continuous ranked probability score of a weighted sample, CRPS = E|X - y| - E|X - X'| / 2 (lower is better).

    E|X - X'| for a weighted sample is computed in O(N log N) from the sorted sample:
    sum_{i<j} w_i w_j (x_j - x_i) = sum_j w_j x_j (2 C_{j-1} + w_j - 1) ... written below with cumulative sums."""
    order = np.argsort(x)
    xs, ws = np.asarray(x, float)[order], np.asarray(w, float)[order]
    ws = ws / ws.sum()
    e1 = float(ws @ np.abs(xs - y))
    cw = np.cumsum(ws)
    cwx = np.cumsum(ws * xs)
    # E|X-X'| = 2 * sum_j w_j (x_j * C_{j-1} - S_{j-1}),  C, S = cumulative weight and weighted sum before j
    c_prev = cw - ws
    s_prev = cwx - ws * xs
    e2 = 2.0 * float(np.sum(ws * (xs * c_prev - s_prev)))
    return e1 - 0.5 * e2


def crps_gaussian(mu, sd, y) -> np.ndarray:
    """Closed-form CRPS of N(mu, sd^2) at y (Gneiting & Raftery 2007)."""
    mu, sd, y = map(lambda a: np.asarray(a, float), (mu, sd, y))
    z = (y - mu) / sd
    return sd * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / math.sqrt(math.pi))


def rmse(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.sqrt(np.mean((a[ok] - b[ok]) ** 2)))


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, h: int = 1) -> dict:
    """DM test of equal predictive accuracy on loss differentials d = a - b (Newey-West variance, h-1 lags)."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    d = d[np.isfinite(d)]
    n = d.size
    if n < 8:
        return {"n": int(n)}
    dm = d.mean()
    gam0 = np.mean((d - dm) ** 2)
    lrv = gam0
    for k in range(1, max(1, h)):
        gk = np.mean((d[k:] - dm) * (d[:-k] - dm))
        lrv += 2 * (1 - k / h) * gk
    stat = dm / math.sqrt(lrv / n) if lrv > 0 else float("nan")
    p = 2 * (1 - stats.t.cdf(abs(stat), df=n - 1))
    return {"n": int(n), "mean_diff": float(dm), "dm_stat": float(stat), "p_value": float(p)}


def holm_adjust(p) -> np.ndarray:
    """Holm step-down adjusted p-values (family-wise error rate) for m tests; NaN entries are ignored.

    Sort the m p-values ascending, multiply the k-th smallest by (m - k + 1), enforce monotonicity, cap at 1.
    Rejecting every adjusted p below alpha controls the probability of any false rejection at alpha."""
    p = np.asarray(p, float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return out
    pv = p[ok]
    order = np.argsort(pv, kind="stable")
    adj = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * pv[order]))
    res = np.empty(m)
    res[order] = adj
    out[ok] = res
    return out
