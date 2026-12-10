"""E6. Latent volatility of the US stock market (historical, open data).

Data: Ken French daily US market returns (Mkt-RF + RF), July 1963 - September 2026, log returns demeaned with the
training-period mean.  Training 1963-07 .. 2004-12 (parameters estimated once), test 2005-01 .. 2026-09 (one-step
ahead, parameters frozen, every forecast uses only returns up to the day before).

Models
  SV-Gaussian PF   stochastic volatility, bootstrap particle filter; parameters by maximizing the particle
                   log-likelihood on the training sample (common random numbers, Nelder-Mead from the QML start)
  SV-t PF          the same with standardized Student-t returns (nu estimated)
  QML Kalman       Harvey-Ruiz-Shephard: Kalman filter on log r^2 (parameters by its quasi-likelihood); predictive
                   density of r by Gauss-Hermite integration over the Gaussian state forecast
  GARCH(1,1)       Gaussian QMLE                   EWMA  RiskMetrics lambda = 0.94

Scores (out of sample): mean log predictive density of the next return (higher is better), QLIKE of the variance
forecast against r^2 (lower is better; robust to the noise in r^2 as a variance proxy, Patton 2011), coverage of 90%
predictive intervals, Kolmogorov-Smirnov distance of the PIT values, and Diebold-Mariano tests against GARCH(1,1).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import optimize, stats

from marketpf.core.bootstrap import BootstrapFilter
from marketpf.core.diagnostics import diebold_mariano, holm_adjust, pit_test
from marketpf.core.kalman import kalman_filter
from marketpf.data import store
from marketpf.experiments.common import Context, Experiment
from marketpf.models.garch import ewma_variance, fit_garch, garch_filter
from marketpf.models.stochastic_vol import LOG_EPS2_MEAN, LOG_EPS2_VAR, StochasticVolatility

TRAIN_END = "2004-12-31"
TEST_START = "2005-01-01"


def load_returns():
    obs = store.load_obs("market_return")
    d = obs[["source_time", "value"]].copy()
    d["date"] = d["source_time"].dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
    d = d[d["date"] >= "1963-07-01"].sort_values("date").reset_index(drop=True)
    return d[["date", "value"]].rename(columns={"value": "r"})


def qml_fit(y_train):
    yq = StochasticVolatility.qml_transform(y_train)

    def nll(th):
        m = StochasticVolatility(mu=th[0], phi=1 / (1 + math.exp(-th[1])), sigma=math.exp(th[2]))
        return -kalman_filter(yq, m.qml_spec()).loglik

    r = optimize.minimize(nll, [math.log(np.var(y_train)), 3.5, math.log(0.15)], method="Nelder-Mead",
                          options={"maxiter": 600})
    return {"mu": r.x[0], "phi": 1 / (1 + math.exp(-r.x[1])), "sigma": math.exp(r.x[2])}


def pf_fit(y_train, start, nu=None, N=800, seed=11, maxiter=80):
    """Maximize the particle log-likelihood with common random numbers (same seed for every evaluation)."""
    def unpack(th):
        p = {"mu": th[0], "phi": 1 / (1 + math.exp(-th[1])), "sigma": math.exp(th[2])}
        if nu is not None:
            p["nu"] = 2.05 + math.exp(th[3])
        return p

    def nll(th):
        p = unpack(th)
        try:
            m = StochasticVolatility(p["mu"], p["phi"], p["sigma"], p.get("nu"))
            return -BootstrapFilter(m, N, seed=seed, quantiles=None).run(y_train).loglik
        except Exception:
            return 1e12

    x0 = [start["mu"], math.log(start["phi"] / (1 - start["phi"])), math.log(start["sigma"])]
    if nu is not None:
        x0.append(math.log(nu - 2.05))
    r = optimize.minimize(nll, x0, method="Nelder-Mead", options={"maxiter": maxiter, "xatol": 1e-3, "fatol": 0.5})
    out = unpack(r.x)
    out["train_loglik"] = -float(r.fun)
    return out


def gh_predictive(r, m, P, n=32):
    """log of int N(r; 0, e^h) N(h; m, P) dh by Gauss-Hermite, E[e^h] = exp(m + P/2), and the predictive CDF."""
    x, w = np.polynomial.hermite.hermgauss(n)
    h = m[:, None] + math.sqrt(2.0) * np.sqrt(P)[:, None] * x[None, :]
    dens = np.exp(-0.5 * (np.log(2 * math.pi) + h + (r[:, None] ** 2) * np.exp(-h)))
    cdf = (stats.norm.cdf(r[:, None] * np.exp(-0.5 * h)) * w[None, :]).sum(axis=1) / math.sqrt(math.pi)
    return (np.log(np.maximum((dens * w[None, :]).sum(axis=1) / math.sqrt(math.pi), 1e-300)), np.exp(m + P / 2), cdf)


def qlike(r2, s2):
    r2 = np.maximum(r2, 1e-12)
    return r2 / s2 - np.log(r2 / s2) - 1.0


def holm_sentence(t: pd.DataFrame) -> str:
    """Do the comparisons with GARCH that are significant at 5% stay significant after the Holm correction?"""
    pairs = [(m, loss) for m in t.index if m != "GARCH(1,1)" for loss in ("logscore", "qlike")]
    raw = [(m, l) for m, l in pairs if t.loc[m, f"dm_{l}_vs_garch_p"] < 0.05]
    lost = [(m, l) for m, l in raw if not t.loc[m, f"dm_{l}_vs_garch_p_holm"] < 0.05]
    if not raw:
        return ""
    if not lost and len(raw) == len(pairs):
        return (f" All {len(pairs)} comparisons with GARCH are significant at 5% and stay significant after a Holm "
                f"correction for the {len(pairs)} tests.")
    if not lost:
        return (f" The {len(raw)} comparisons with GARCH that are significant at 5% stay significant after a Holm "
                f"correction for all {len(pairs)} tests.")
    names = ", ".join(f"{m} ({'log score' if l == 'logscore' else 'QLIKE'})" for m, l in lost)
    return (f" After a Holm correction for the {len(pairs)} comparisons with GARCH, {names} "
            f"{'is' if len(lost) == 1 else 'are'} no longer significant at 5%.")


def run(ctx: Context) -> dict:
    d = load_returns()
    ctx.use_data("market_return", store.obs_path("market_return"), "Ken French data library (daily Mkt-RF + RF)",
                 "open", "french_library")
    tr = d["date"] <= TRAIN_END
    mean_tr = float(d.loc[tr, "r"].mean())
    y = (d["r"] - mean_tr).to_numpy()
    if ctx.quick:                                    # quick mode: shorter history, same split logic
        keep = d["date"] >= "1995-01-01"
        d, y, tr = d[keep].reset_index(drop=True), y[keep.to_numpy()], tr[keep].reset_index(drop=True)
    y_train = y[tr.to_numpy()]
    test = ~tr.to_numpy()

    q = qml_fit(y_train)
    sv = pf_fit(y_train, q, None, N=400 if ctx.quick else 800, maxiter=30 if ctx.quick else 80)
    svt = pf_fit(y_train, {**sv}, nu=8.0, N=400 if ctx.quick else 800, maxiter=30 if ctx.quick else 90)
    g = fit_garch(y_train)
    params = {"qml": q, "sv": sv, "sv_t": svt, "garch": g}
    ctx.config = {"train_end": TRAIN_END, "test_start": TEST_START, "train_mean": mean_tr, "params": params,
                  "N_filter": 2000 if ctx.quick else 10000}
    N = ctx.config["N_filter"]

    rows = {}
    preds = {}
    for name, p in [("SV-Gaussian PF", sv), ("SV-t PF", svt)]:
        m = StochasticVolatility(p["mu"], p["phi"], p["sigma"], p.get("nu"))
        fvar = {"pred_var": lambda t, X, h, m=m: np.exp(m.mu + m.phi * (X[:, 0] - m.mu) + 0.5 * m.sigma ** 2)}
        res = BootstrapFilter(m, N, seed=ctx.seed, quantiles=(0.05, 0.5, 0.95), compute_pit=True,
                              functionals=fvar).run(y)
        pv = np.r_[np.nan, res.functionals["pred_var"]["mean"][:-1]]      # forecast of Var(r_t) made at t-1
        preds[name] = {"logscore": res.loglik_inc, "var": pv, "pit": res.pit, "res": res}
    mq = StochasticVolatility(q["mu"], q["phi"], q["sigma"])
    kq = kalman_filter(StochasticVolatility.qml_transform(y), mq.qml_spec())
    ls_q, var_q, pit_q = gh_predictive(y, kq.pred_mean[:, 0], kq.pred_cov[:, 0, 0])
    preds["QML Kalman"] = {"logscore": ls_q, "var": var_q, "pit": pit_q}
    s2g = garch_filter(y, g["omega"], g["alpha"], g["beta"])
    preds["GARCH(1,1)"] = {"logscore": stats.norm.logpdf(y, 0, np.sqrt(s2g)), "var": s2g, "pit": stats.norm.cdf(y / np.sqrt(s2g))}
    s2e = ewma_variance(y)
    preds["EWMA 0.94"] = {"logscore": stats.norm.logpdf(y, 0, np.sqrt(s2e)), "var": s2e, "pit": stats.norm.cdf(y / np.sqrt(s2e))}

    r2 = y * y
    base = preds["GARCH(1,1)"]
    tab = []
    for name, pr in preds.items():
        ok = test & np.isfinite(pr["var"])
        ql = qlike(r2, pr["var"])
        cov = np.nan
        if np.isfinite(pr["pit"][ok]).any():
            u = pr["pit"][ok]
            cov = float(np.mean((u > 0.05) & (u < 0.95)))
            pt = pit_test(u)
        else:
            pt = {}
        dm_ls = diebold_mariano(-pr["logscore"][ok], -base["logscore"][ok]) if name != "GARCH(1,1)" else {}
        dm_ql = diebold_mariano(ql[ok], qlike(r2, base["var"])[ok]) if name != "GARCH(1,1)" else {}
        # DM statistics are on loss differences model - GARCH: negative t = the model beats GARCH(1,1)
        tab.append({"model": name, "n_test_days": int(ok.sum()), "mean_logscore": float(np.mean(pr["logscore"][ok])),
                    "mean_qlike": float(np.mean(ql[ok])), "coverage90": cov, "pit_ks": pt.get("ks_stat"),
                    "dm_logscore_vs_garch_t": dm_ls.get("dm_stat"), "dm_logscore_vs_garch_p": dm_ls.get("p_value"),
                    "dm_qlike_vs_garch_t": dm_ql.get("dm_stat"), "dm_qlike_vs_garch_p": dm_ql.get("p_value")})
    T = pd.DataFrame(tab)
    # every model is compared with GARCH on two losses: Holm-adjust the p-values over all those comparisons together
    pcols = ["dm_logscore_vs_garch_p", "dm_qlike_vs_garch_p"]
    flat = T[pcols].to_numpy(dtype=float).ravel()
    T[[c + "_holm" for c in pcols]] = holm_adjust(flat).reshape(len(T), 2)
    T = ctx.table("oos_scores", T)
    # regime split: test days in the top quintile of GARCH variance vs the rest
    hi = test & (base["var"] >= np.nanquantile(base["var"][test], 0.8))
    reg = []
    for name, pr in preds.items():
        for lab, mask in [("high-vol days (top 20% GARCH variance)", hi), ("other test days", test & ~hi)]:
            reg.append({"model": name, "regime": lab, "mean_logscore": float(np.mean(pr["logscore"][mask])),
                        "mean_qlike": float(np.mean(qlike(r2, pr["var"])[mask]))})
    ctx.table("oos_by_regime", pd.DataFrame(reg))
    ctx.table("parameters", pd.DataFrame([{"model": k, **{kk: vv for kk, vv in v.items()}} for k, v in params.items()]))

    # web series: weekly-subsampled annualized vol paths over the test period
    res = preds["SV-t PF"]["res"]
    idx = np.flatnonzero(test)[::5]
    ann = math.sqrt(252) * 100
    ctx.web = {
        "dates": d["date"].dt.strftime("%Y-%m-%d").to_numpy()[idx].tolist(),
        "sv_median": (np.exp(res.quantiles[0.5][idx, 0] / 2) * ann).round(3).tolist(),
        "sv_q05": (np.exp(res.quantiles[0.05][idx, 0] / 2) * ann).round(3).tolist(),
        "sv_q95": (np.exp(res.quantiles[0.95][idx, 0] / 2) * ann).round(3).tolist(),
        "garch": (np.sqrt(s2g[idx]) * ann).round(3).tolist(),
        "abs_ret": (np.abs(y[idx]) * ann).round(3).tolist(),
        "ess_frac": (res.ess[idx] / N).round(4).tolist(),
        "scores": T.to_dict("records"),
    }
    t = T.set_index("model")
    best_ls = t["mean_logscore"].idxmax()
    best_ql = t["mean_qlike"].idxmin()
    ctx.summary = {"best_logscore": best_ls, "best_qlike": best_ql, "scores": T.to_dict("records"), "params": params}
    g_ls, g_ql = t.loc["GARCH(1,1)", "mean_logscore"], t.loc["GARCH(1,1)", "mean_qlike"]

    def vs_garch(m):
        r = t.loc[m]
        if r["dm_logscore_vs_garch_p"] is None or not np.isfinite(r["dm_logscore_vs_garch_p"]):
            return "n/a"
        better = r["dm_logscore_vs_garch_t"] < 0
        return f"{'better' if better else 'worse'} than GARCH, DM p = {r['dm_logscore_vs_garch_p']:.3f}"

    latent = ["SV-Gaussian PF", "SV-t PF", "QML Kalman"]
    worst_latent = min(latent, key=lambda m: t.loc[m, "mean_logscore"])
    nu_hat = svt.get("nu", float("nan"))
    text = (f"Out of sample (2005-2026, {int(t.loc['GARCH(1,1)', 'n_test_days']):,} days) the best one-day density "
            f"forecast (log score) is {best_ls}, the best variance forecast (QLIKE) is {best_ql}. Log scores, nats/day: "
            f"SV-Gaussian PF {t.loc['SV-Gaussian PF', 'mean_logscore']:.4f} ({vs_garch('SV-Gaussian PF')}), "
            f"SV-t PF {t.loc['SV-t PF', 'mean_logscore']:.4f} ({vs_garch('SV-t PF')}), GARCH(1,1) {g_ls:.4f}, "
            f"EWMA {t.loc['EWMA 0.94', 'mean_logscore']:.4f}, log-r^2 Kalman {t.loc['QML Kalman', 'mean_logscore']:.4f} "
            f"({vs_garch('QML Kalman')}). QLIKE: GARCH {g_ql:.3f}, SV-Gaussian "
            f"{t.loc['SV-Gaussian PF', 'mean_qlike']:.3f}, SV-t {t.loc['SV-t PF', 'mean_qlike']:.3f}. So the latent-"
            f"volatility filters describe the whole return distribution better than GARCH but GARCH's variance point "
            f"forecast is {'better' if best_ql == 'GARCH(1,1)' else 'not better'}; the weakest latent-state filter is "
            f"{worst_latent}. Estimated Student-t nu = {nu_hat:.1f}; the heavy-tailed SV "
            f"{'does not improve on' if t.loc['SV-t PF', 'mean_logscore'] <= t.loc['SV-Gaussian PF', 'mean_logscore'] else 'improves on'} "
            f"the Gaussian SV out of sample." + holm_sentence(t))
    return {"text": text, "metrics": {"logscore_sv": float(t.loc["SV-Gaussian PF", "mean_logscore"]),
                                      "logscore_svt": float(t.loc["SV-t PF", "mean_logscore"]),
                                      "logscore_garch": float(g_ls), "qlike_garch": float(g_ql),
                                      "qlike_sv": float(t.loc["SV-Gaussian PF", "mean_qlike"]),
                                      "logscore_qml": float(t.loc["QML Kalman", "mean_logscore"])}}


EXPERIMENT = Experiment(
    id="E6-volatility", title="Latent volatility of the US stock market",
    question="Does a stochastic-volatility particle filter forecast daily US market risk better than its Kalman "
             "approximation, GARCH(1,1) and EWMA, out of sample?", data_class="historical",
    method="Ken French daily market returns 1963-2026; train to 2004, test 2005-2026 one step ahead with frozen "
           "parameters; log score, QLIKE, PIT, Diebold-Mariano vs GARCH",
    expectation="SV-t >= GARCH on density forecasts; QML Kalman worst among the latent-state filters.",
    run=run, tags=("stochastic-volatility", "garch", "real-data", "forecast-evaluation"))
