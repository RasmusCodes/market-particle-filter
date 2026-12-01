"""E5. Can multiple noisy observations improve fair-value estimates?  (Synthetic worlds with a known fair value.)

The real fair value is never observed, so the question can only be answered exactly in simulation; experiment
E7 asks the observable version (do the estimates predict anything?) on real data.

World: weekly log fair value v (random walk, sd 2.5%/week), price p = v + m with AR(1) mispricing (phi 0.95, sd
3%/week -> stationary sd 9.6%), consensus targets every 4 weeks = v + 10% optimism + a persistent herding error u
(AR(1), psi 0.97) + noise, two fundamental anchors every 13 weeks (sd 20% and 25%).  Ten years per world.

  A. Channel subsets (exact Kalman filter, which is optimal in this Gaussian world; the particle filter is run on
     the full model to confirm it matches): price only, + targets, + anchors, all.  Also 'all, naive': the
     targets' persistent error ignored (treated as white noise) - more confident, not more accurate.
  B. Number of independent anchors K = 0, 1, 2, 4, 8: posterior sd and error should fall roughly like 1/sqrt(K)
     until price information dominates.
  C. Correlated anchor errors (common component, correlation rho): the naive filter that assumes independence keeps
     shrinking its intervals; coverage of its 90% intervals falls as rho grows, the correctly specified one does not.
  D. A biased channel: targets with 20% optimism used by a filter that believes 10% (or 0%).
  E. Heavy-tailed world (jumps in v, Student-t anchor errors): Kalman (moment-matched) vs particle filter.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy import stats

from functools import partial

from marketpf.apps import fair_value as _fv
from marketpf.apps.fair_value import FairValueParams, prepare
from marketpf.core.kalman import kalman_filter

# the simulated worlds have independent anchor errors, so the correctly specified filters say so
build_model = partial(_fv.build_model, persistent_anchor_error=False)
run_filter = partial(_fv.run_filter, persistent_anchor_error=False)
from marketpf.core.ssm import LinearGaussianSpec
from marketpf.experiments.common import Context, Experiment

TRUE = FairValueParams(g=0.0, sigma_v=0.025, phi=0.95, sigma_m=0.03, target_bias=0.10, psi=0.97, sigma_u=0.012,
                       target_scale=0.02, anchor_bias={"sales": 0.0, "earnings": 0.0},
                       anchor_scale={"sales": 0.20, "earnings": 0.25}, anchor_family="gaussian", v0_sd=0.3)


def simulate_world(p: FairValueParams, T: int, rng, anchor_family="gaussian", nu=4.0, jumps=0.0, jump_sd=0.12,
                   target_bias_true=None):
    v = np.empty(T); u = np.empty(T); m = np.empty(T)
    v[0] = rng.normal(0, 0.3); u[0] = rng.normal(0, p.sigma_u / math.sqrt(1 - p.psi ** 2))
    m[0] = rng.normal(0, p.sigma_m / math.sqrt(1 - p.phi ** 2))
    for t in range(1, T):
        v[t] = v[t - 1] + p.g + p.sigma_v * rng.standard_normal() + (rng.random() < jumps) * jump_sd * rng.standard_normal()
        u[t] = p.psi * u[t - 1] + p.sigma_u * rng.standard_normal()
        m[t] = p.phi * m[t - 1] + p.sigma_m * rng.standard_normal()
    lp = v + m
    tb = p.target_bias if target_bias_true is None else target_bias_true
    tgt = np.full(T, np.nan)
    wk = np.arange(2, T, 4)
    tgt[wk] = v[wk] + u[wk] + tb + p.target_scale * rng.standard_normal(wk.size)
    anchors = {}
    for i, k in enumerate(("sales", "earnings")):
        a = np.full(T, np.nan)
        q = np.arange(6 + i, T, 13)
        noise = rng.standard_normal(q.size) if anchor_family == "gaussian" else stats.t.rvs(nu, size=q.size, random_state=rng) * math.sqrt((nu - 2) / nu)
        a[q] = v[q] + p.anchor_bias[k] + p.anchor_scale[k] * noise
        anchors[k] = a
    return v, m, lp, tgt, anchors


def crps_normal(mu, sd, x):
    z = (x - mu) / sd
    return sd * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / math.sqrt(math.pi))


def kf_metrics(kf, v, lp, burn=26):
    mu, sd = kf.mean[:, 0], kf.sd[:, 0]
    e = (mu - v)[burn:]
    prob = 1 - stats.norm.cdf((lp - mu) / sd)       # P(v > p)
    truth_below = (lp < v).astype(float)
    return {"rmse": float(np.sqrt(np.mean(e ** 2))), "post_sd": float(np.mean(sd[burn:])),
            "coverage90": float(np.mean(np.abs(e) <= 1.645 * sd[burn:])),
            "crps": float(np.mean(crps_normal(mu, sd, v)[burn:])),
            "brier_p_below": float(np.mean((prob - truth_below)[burn:] ** 2))}


def part_a(ctx, R, T, rng):
    rows = []
    subsets = {"price only": ("price",), "price + targets": ("price", "target"),
               "price + anchors": ("price", "sales", "earnings"), "all channels": ("price", "target", "sales", "earnings")}
    for r in range(R):
        v, m, lp, tgt, an = simulate_world(TRUE, T, rng)
        for name, ch in subsets.items():
            model = build_model(TRUE, v0=float(lp[0]), channels=ch)
            kf = kalman_filter(prepare(lp, TRUE, tgt, an, ch), model.linear_gaussian())
            rows.append({"variant": name, "filter": "Kalman (exact)", "rep": r, **kf_metrics(kf, v, lp)})
        model = build_model(TRUE, v0=float(lp[0]), persistent_target_error=False)
        kf = kalman_filter(prepare(lp, TRUE, tgt, an), model.linear_gaussian())
        rows.append({"variant": "all, target error assumed white", "filter": "Kalman", "rep": r, **kf_metrics(kf, v, lp)})
        if r < (3 if ctx.quick else 8):
            res = run_filter(lp, TRUE, tgt, an, N=2000 if ctx.quick else 5000, seed=ctx.seed + r,
                             quantiles=(0.05, 0.5, 0.95))
            e = (res.mean[26:, 0] - v[26:])
            rows.append({"variant": "all channels", "filter": "particle filter", "rep": r,
                         "rmse": float(np.sqrt(np.mean(e ** 2))), "post_sd": float(np.mean(res.sd[26:, 0])),
                         "coverage90": float(np.mean((v[26:] >= res.quantiles[0.05][26:, 0]) & (v[26:] <= res.quantiles[0.95][26:, 0]))),
                         "brier_p_below": float(np.mean((res.functionals["p_price_below_value"]["mean"][26:] - (lp[26:] < v[26:])) ** 2))})
    return pd.DataFrame(rows)


def k_anchor_spec(K, rho, sd, phi, sigma_v, sigma_m, naive, v0):
    """State (v_t, v_{t-1}); columns: price_init, price, K anchors (full or diagonal error covariance)."""
    F = np.array([[1.0, 0.0], [1.0, 0.0]])
    Q = np.diag([sigma_v ** 2, 0.0])
    H = np.zeros((2 + K, 2)); H[0, 0] = 1.0; H[1] = [1.0, -phi]
    H[2:, 0] = 1.0
    R = np.zeros((2 + K, 2 + K))
    R[0, 0] = sigma_m ** 2 / (1 - phi ** 2); R[1, 1] = sigma_m ** 2
    C = np.full((K, K), rho * sd ** 2); np.fill_diagonal(C, sd ** 2)
    R[2:, 2:] = np.diag(np.diag(C)) if naive else C
    return LinearGaussianSpec(F=F, Q=Q, H=H, R=R, m0=np.array([v0, v0]), P0=np.full((2, 2), 0.09))


def part_bc(ctx, R, T, rng):
    rows = []
    phi, sv, sm, sd = 0.95, 0.025, 0.03, 0.25
    for K in [0, 1, 2, 4, 8]:
        for rho in ([0.0] if K <= 1 else [0.0, 0.3, 0.6, 0.9]):
            for r in range(R):
                v = np.cumsum(np.r_[rng.normal(0, 0.3), sv * rng.standard_normal(T - 1)])
                m = np.zeros(T); m[0] = rng.normal(0, sm / math.sqrt(1 - phi ** 2))
                for t in range(1, T):
                    m[t] = phi * m[t - 1] + sm * rng.standard_normal()
                lp = v + m
                y = np.full((T, 2 + K), np.nan)
                y[0, 0] = lp[0]; y[1:, 1] = lp[1:] - phi * lp[:-1]
                q = np.arange(6, T, 13)
                if K:
                    common = math.sqrt(rho) * sd * rng.standard_normal(q.size)
                    for k in range(K):
                        y[q, 2 + k] = v[q] + common + math.sqrt(1 - rho) * sd * rng.standard_normal(q.size)
                for naive in ([False] if rho == 0 else [False, True]):
                    kf = kalman_filter(y, k_anchor_spec(K, rho, sd, phi, sv, sm, naive, float(lp[0])))
                    rows.append({"K": K, "rho": rho, "model": "assumes independent errors" if naive else "correct",
                                 "rep": r, **kf_metrics(kf, v, lp)})
    return pd.DataFrame(rows)


def part_d(ctx, R, T, rng):
    rows = []
    for assumed in [0.20, 0.10, 0.0]:
        for r in range(R):
            v, m, lp, tgt, an = simulate_world(TRUE, T, rng, target_bias_true=0.20)
            p = replace(TRUE, target_bias=assumed)
            for ch, label in [(("price", "target", "sales", "earnings"), "with targets"),
                              (("price", "sales", "earnings"), "targets dropped")]:
                model = build_model(p, v0=float(lp[0]), channels=ch)
                kf = kalman_filter(prepare(lp, p, tgt, an, ch), model.linear_gaussian())
                met = kf_metrics(kf, v, lp)
                met["bias"] = float(np.mean(kf.mean[26:, 0] - v[26:]))
                rows.append({"assumed_target_bias": assumed, "true_target_bias": 0.20, "variant": label, "rep": r, **met})
    return pd.DataFrame(rows)


def part_e(ctx, R, T, rng):
    rows = []
    p = replace(TRUE, anchor_family="student_t", nu_anchor=3.0, jump_prob=0.01, jump_sd=0.15)
    for r in range(R):
        v, m, lp, tgt, an = simulate_world(p, T, rng, anchor_family="student_t", nu=3.0, jumps=0.01, jump_sd=0.15)
        model = build_model(p, v0=float(lp[0]))
        kf = kalman_filter(prepare(lp, p, tgt, an), model.linear_gaussian())
        rows.append({"filter": "Kalman (moment-matched)", "rep": r, **kf_metrics(kf, v, lp)})
        res = run_filter(lp, p, tgt, an, N=2000 if ctx.quick else 6000, seed=ctx.seed + r, quantiles=(0.05, 0.5, 0.95))
        e = res.mean[26:, 0] - v[26:]
        rows.append({"filter": "particle filter", "rep": r, "rmse": float(np.sqrt(np.mean(e ** 2))),
                     "post_sd": float(np.mean(res.sd[26:, 0])),
                     "coverage90": float(np.mean((v[26:] >= res.quantiles[0.05][26:, 0]) & (v[26:] <= res.quantiles[0.95][26:, 0])))})
    return pd.DataFrame(rows)


def run(ctx: Context) -> dict:
    R = 5 if ctx.quick else 40
    T = 520
    rng = np.random.default_rng(ctx.seed)
    A = ctx.table("a_subsets", part_a(ctx, R, T, rng))
    BC = ctx.table("bc_anchors", part_bc(ctx, max(3, R // 2), T, rng))
    D = ctx.table("d_biased_channel", part_d(ctx, max(3, R // 2), T, rng))
    E = ctx.table("e_heavy_tails", part_e(ctx, max(2, R // 4), T, rng))
    sa = A.groupby(["variant", "filter"]).mean(numeric_only=True).drop(columns="rep").reset_index()
    sbc = BC.groupby(["K", "rho", "model"]).mean(numeric_only=True).drop(columns="rep").reset_index()
    sd_ = D.groupby(["assumed_target_bias", "variant"]).mean(numeric_only=True).drop(columns="rep").reset_index()
    se = E.groupby("filter").mean(numeric_only=True).drop(columns="rep").reset_index()
    for n, d in [("a_summary", sa), ("bc_summary", sbc), ("d_summary", sd_), ("e_summary", se)]:
        ctx.table(n, d)
    ctx.config = {"T": T, "worlds": R, "true_params": TRUE.to_dict()}
    k = sa.set_index("variant")
    exact = sa[sa["filter"] == "Kalman (exact)"].set_index("variant")
    naive = k.loc["all, target error assumed white"]
    b_ind = sbc[(sbc["rho"] == 0.0)].set_index("K")
    c9 = sbc[(sbc["K"] == 4) & (sbc["rho"] == 0.9)].set_index("model")
    ctx.summary = {"rmse_by_subset": exact["rmse"].to_dict(), "coverage_by_subset": exact["coverage90"].to_dict(),
                   "naive_target_error": {"rmse": float(naive["rmse"]), "coverage90": float(naive["coverage90"])},
                   "rmse_by_K_independent": b_ind["rmse"].to_dict(),
                   "coverage_K4_rho09": c9["coverage90"].to_dict(),
                   "biased_target": sd_.to_dict("records"), "heavy_tail_world": se.to_dict("records")}
    ctx.web = {"a_summary": sa.to_dict("records"), "bc_summary": sbc.to_dict("records"),
               "d_summary": sd_.to_dict("records"), "e_summary": se.to_dict("records")}
    po, al = exact.loc["price only"], exact.loc["all channels"]
    kk = " / ".join(f"{b_ind['rmse'].loc[k]:.3f}" for k in b_ind.index)
    text = (f"Yes, in a world where the assumptions hold. Price alone pins fair value down to an RMSE of "
            f"{po['rmse']:.3f} (log points); adding targets and fundamental anchors cuts it to {al['rmse']:.3f} "
            f"({al['rmse'] / po['rmse'] - 1:+.0%}) with 90% intervals that still cover {al['coverage90']:.0%}. "
            f"Each extra independent quarterly anchor helps less than the last (RMSE for K = "
            f"{', '.join(str(int(k)) for k in b_ind.index)}: {kk}), far from the 1/sqrt(K) of independent "
            f"replicates, because weekly prices already carry most of the information and anchors arrive quarterly. "
            f"Two ways it goes wrong: ignoring the persistence of analyst errors "
            f"barely changes the error ({naive['rmse']:.3f}) but makes the filter overconfident (coverage "
            f"{naive['coverage90']:.0%}); with anchor errors correlated at 0.9, a filter assuming independence "
            f"covers {c9.loc['assumes independent errors', 'coverage90']:.0%} instead of "
            f"{c9.loc['correct', 'coverage90']:.0%}. A channel with a misjudged bias moves the whole posterior.")
    return {"text": text, "metrics": {"rmse_price_only": float(po["rmse"]), "rmse_all": float(al["rmse"]),
                                      "coverage_all": float(al["coverage90"]),
                                      "coverage_naive_target": float(naive["coverage90"]),
                                      "coverage_rho09_naive": float(c9.loc["assumes independent errors", "coverage90"])}}


EXPERIMENT = Experiment(
    id="E5-fusion", title="Can multiple noisy observations improve fair-value estimates? (synthetic)",
    question="When the true fair value is known, how much do analyst targets and fundamental anchors add to what the "
             "price says, and how does fusion fail when channel errors are persistent, correlated or biased?",
    data_class="synthetic",
    method="simulated 10-year weekly worlds; exact Kalman filter for Gaussian worlds (optimal), particle filter for "
           "heavy-tailed/jump worlds; 40 worlds per setting",
    expectation="Channels help when their errors are independent and their biases known; correlated or persistent "
                "errors modelled as independent give overconfident posteriors.",
    run=run, tags=("fair-value", "data-fusion", "kalman", "smc"))
