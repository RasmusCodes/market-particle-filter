# Market Particle Filter

A nonlinear Bayesian state-estimation laboratory for financial markets: estimating hidden quantities (fair
value, volatility, demand, credit risk, liquidity) from noisy, incomplete, delayed and contradictory observations.
Particle filters, resampling schemes and Kalman filters are written from scratch in NumPy and checked against
production libraries; every real input carries the time it refers to and the time it became public.

- **Terminal (runs in the browser):** https://rasmuscodes.github.io/projects/market-particle-filter/ — a live
  particle-filter laboratory, the research results, the fair-value and demand applications, and the mathematics.
- **Mathematics:** [docs/math](docs/math) — eleven derivation notes, from Bayes' rule to the fair-value model.
- **Results:** [docs/RESULTS.md](docs/RESULTS.md) — nine experiments with questions, methods, answers and failures.

## Results at a glance

<!-- results:start -->
| | Question | Data | Answer |
|---|---|---|---|
| [E1-particles](docs/RESULTS.md#e1-particles) | How many particles are necessary? | synthetic | Particle error of the filtered mean falls like N^-0.52 (theory: -0.5). In the local-level model (T=200) N=1,000 leaves an error of 4.6% of the posterior sd and a log-likelihood sd of 0.56. The N needed for a log-likelihood sd of at most 1 grows with the series length (T=50: 300, T=200: 1,000, T=800: 3,000). How informative each observation is matters most: the N needed for a 5% mean error is 1,000 when observations are noisy (KL 0.22 nats per step) and 30,000 when observation noise is 1/30 of the state noise (KL 3.49 nats). For the same 5% accuracy the stochastic-volatility model needs 1,000 particles and the bimodal UNGM 10,000. |
| [E2-resampling](docs/RESULTS.md#e2-resampling) | When does resampling cause information loss? | synthetic | Resampling destroys information whenever the weights were not degenerate. With uniform weights, multinomial resampling adds 0.97x the variance of an iid sample while systematic adds 0.00x. With noisy observations (weights nearly equal) resampling every step gives a filter error of 0.062 posterior sds against 0.061 for resampling only when ESS < N/2; with precise observations never resampling collapses (error 26.29 vs 0.127). The loss that adaptive schedules cannot avoid is path diversity: a precise channel delayed by 40 steps is filtered with error 0.275 posterior sds against 0.046 without delay, because the particles' ancestors at that lag have coalesced. |
| [E3-outliers](docs/RESULTS.md#e3-outliers) | How robust is the filter to outliers? | synthetic | Robustness comes from the likelihood, not from the particles. With 2% outliers of 10 noise-sds the Kalman filter's RMSE is 0.0616 and the Gaussian particle filter's 0.0555, against 0.0428 for a Student-t likelihood and 0.0408 for an explicit outlier mixture; at 50 sds the Gaussian filters' error is 0.2388 while the heavy-tailed ones stay at 0.0405. Where the Gaussian particle filter beats the exact Gaussian (Kalman) answer, that is Monte Carlo failure, not robustness: its weights collapse onto the few particles nearest the outlier (ESS below 1% of N on 2.9% of steps at 50 sds, against 0.0% for the Student-t filter), which happen to be less extreme than the exact posterior. The Student-t model costs +3.1% RMSE when there are no outliers. A persistent contradictory burst is different: every model eventually follows a feed that stays wrong (burst RMSE KF 0.1151, Student-t 0.1125); heavy tails delay that, they cannot prevent it. |
| [E4-nonlinear](docs/RESULTS.md#e4-nonlinear) | When do nonlinear models outperform Kalman filters? | synthetic | Ratios of pooled RMSE, Kalman-type / particle filter (above 1 the particle filter is more accurate), with paired t-statistics over 20 datasets. Bimodal UNGM: EKF 4.5x, UKF 1.7x. Heavy-tailed noise: 1.00x at nu=30 rising to 1.26x at nu=2.5. Jumps: 1.06x at 0.5% per step, 1.19x at 10%. Stochastic volatility: the log-r^2 Kalman filter 1.05x-1.15x. Strong but smooth nonlinearity is the exception: at kappa=2 the EKF is 1.30x, but the UKF's point estimate is 0.82x the particle filter's error (t = -0.99, particle filter better in 7 of 20 datasets: not significant); the posterior there is bimodal and the UKF commits to the mode the dynamics favour. For the whole predictive distribution the particle filter is far better (0.64 nats per step in log score). |
| [E5-fusion](docs/RESULTS.md#e5-fusion) | Can multiple noisy observations improve fair-value estimates? (synthetic) | synthetic | Yes, in a world where the assumptions hold. Price alone pins fair value down to an RMSE of 0.079 (log points); adding targets and fundamental anchors cuts it to 0.047 (-40%) with 90% intervals that still cover 90%. Each extra independent quarterly anchor helps less than the last (RMSE for K = 0, 1, 2, 4, 8: 0.084 / 0.079 / 0.079 / 0.071 / 0.067), far from the 1/sqrt(K) of independent replicates, because weekly prices already carry most of the information and anchors arrive quarterly. Two ways it goes wrong: ignoring the persistence of analyst errors barely changes the error (0.056) but makes the filter overconfident (coverage 58%); with anchor errors correlated at 0.9, a filter assuming independence covers 80% instead of 90%. A channel with a misjudged bias moves the whole posterior. |
| [E6-volatility](docs/RESULTS.md#e6-volatility) | Latent volatility of the US stock market | historical | Out of sample (2005-2026, 5,470 days) the best one-day density forecast (log score) is SV-t PF, the best variance forecast (QLIKE) is GARCH(1,1). Log scores, nats/day: SV-Gaussian PF 3.2555 (better than GARCH, DM p = 0.000), SV-t PF 3.2569 (better than GARCH, DM p = 0.002), GARCH(1,1) 3.2376, EWMA 3.2232, log-r^2 Kalman 3.2134 (worse than GARCH, DM p = 0.002). QLIKE: GARCH 1.589, SV-Gaussian 1.610, SV-t 1.625. So the latent-volatility filters describe the whole return distribution better than GARCH but GARCH's variance point forecast is better; the weakest latent-state filter is QML Kalman. Estimated Student-t nu = 9.3; the heavy-tailed SV improves on the Gaussian SV out of sample. All 8 comparisons with GARCH are significant at 5% and stay significant after a Holm correction for the 8 tests. |
| [E7-fairvalue](docs/RESULTS.md#e7-fairvalue) | Probabilistic fair value on 53 large caps | historical | Fitted on 2008-2015, the model says mispricing has a half-life of 9 weeks. Out of sample (2019-2026, 53 companies) adding both channels does not significantly change the model's own 13-week price forecasts: CRPS 0.0859 with price only, 0.0874 with targets and anchors (nominally worse, DM t 2.19, p 0.029, Holm-adjusted over the 24 variant-horizon comparisons 0.192; 52 weeks: 0.1769 vs 0.1770, p 0.900). The heavy-tailed particle-filter version, run with the Gaussian fit's scales, forecasts worse than price alone (DM t +11.5): scales estimated for Gaussian errors do not carry over to Student-t errors. No variant beats a random walk (0.0806 at 13 weeks; all channels worse, DM p 0.000): the mean reversion toward fair value that the 2008-2015 fit implies did not happen. 90% intervals cover 87% at 13 weeks and 76% at 52 (random walk 89%). The value gap does not rank future returns (13-week rank IC +0.020, Newey-West t 0.66); its quintile spread earned -4.7% a year after costs. The earlier published run (Compustat's stored values, one 900-iteration Nelder-Mead pass, half-life 45 weeks) found that the channels improve the 13-week forecasts (DM t -9.3). Run to convergence on the same data (half-life 32 weeks, log-likelihood +74), the channels still improve the forecasts (DM t -9.6). Holding the converged parameters fixed, first prints and stored values give the same answer (DM t +2.2 vs +2.2 with the SEC fit, -9.0 vs -9.6 with the Compustat fit); what differs is the estimate: XBRL filing began in 2009-2011, so the 2008-2015 window holds 1,357 first-print anchor observations against 3,060, and the fits settle on half-lives of 9 and 32 weeks. One channel at a time: with the SEC fit, targets do not significantly change the 13-week forecasts (DM t -2.1) and anchors worsen them (t +7.9); with the Compustat fit, targets improve them (t -9.7, against -9.6 for both channels) and anchors improve them (t -3.9). Under every combination of data and parameters, every variant's 13-week CRPS is above the random walk's. |
| [E8-demand](docs/RESULTS.md#e8-demand) | Demand strength of hardware and semiconductor makers | historical | Out of sample (releases 2019-2026, 1197 firm-quarters, nowcast the week before each first public disclosure), the all-channel Kalman nowcast of year-on-year revenue growth has RMSE 18.3 pp against 18.5 pp for a history-only AR(1) (DM p = 0.565) and 19.0 pp for the random walk; revenue-only state-space 18.7 pp. Adding the five other channels to revenue lowers the Kalman RMSE from 18.7 to 18.3 pp (DM p = 0.000 against revenue only), but the revenue-only state-space model starts behind the AR(1), so the fused nowcast only draws level with it. The most useful single extra channel is 'stock returns' (18.5 pp). Heavy-tailed particle filter, all channels: 17.9 pp; 80% intervals cover 80% (Kalman) and 76% (particle). With the revenue channel alone both filters target the same posterior (revenue noise is Gaussian in both), so their difference is pure particle approximation error: the particle nowcasts differ from the exact Kalman ones by 7.1 pp (RMS) and score 18.3 pp against 18.7 pp. The error is large because a quarterly figure is a 13-week average published up to 16 weeks late, evaluated on states up to 28 weeks back where the particles' ancestry has collapsed (E2); that it lowered the RMSE here is not something the method promises: the exact posterior mean of the same model is the Kalman nowcast, so the gain is an accidental correlation between approximation error and model error in this sample. No configuration beats the history-only AR(1) at the 5% level (best p = 0.18). On Compustat's stored values (which can include later restatements and recasts) the all-channel Kalman nowcast scores 19.5 pp against 18.3 pp on first-reported SEC values; in neither case does it beat the AR(1) at the 5% level. |
| [E9-credit](docs/RESULTS.md#e9-credit) | Latent credit risk: Wolfspeed before its 2025 Chapter 11 | historical | Asset volatility estimated from 2018-2021 equity values alone by the particle likelihood: sigma_A = 0.50 with trading noise 0.020. The filtered one-year default probability (posterior median) was 0.0% at the end of 2021 and first exceeded 5% in the week of 2024-02-02, 20% in 2024-08-02 and 50% in 2025-01-10. In that week the 90% posterior band was 57% to 58% and the deterministic inversion gave 58%. The last weekly value of the old shares (2025-09-26) is 90%. The company filed a prepackaged Chapter 11 at the end of June 2025. One firm chosen because it failed: an illustration of the method, not a test of default prediction. |
<!-- results:end -->

## What is inside

| Part | What it does | Where |
|---|---|---|
| SMC engine | log-space importance weights, effective sample size, multinomial / stratified / systematic / residual resampling (O(N) inverse CDF), bootstrap particle filter with adaptive resampling, sequential likelihood, genealogy, posterior functionals | `src/marketpf/core/` |
| Kalman family | exact Kalman filter (Joseph form, missing data), RTS smoother, EKF, UKF, state augmentation for delayed and aggregated observations | `src/marketpf/core/kalman.py` |
| Models | linear Gaussian, nonlinear growth (UNGM) and a nonlinearity dial, Student-t / Laplace / mixture observations, stochastic volatility (Gaussian and Student-t), jump diffusion, Merton credit with trading noise, multi-channel models with missing, delayed and temporally aggregated observations | `src/marketpf/models/` |
| Data | timestamped observation store (Parquet + DuckDB); SEC EDGAR XBRL first-reported fundamentals with filing acceptance times, WRDS (Compustat, I/B/E/S, CRSP), ALFRED vintages, Ken French, Wikimedia connectors; point-in-time weekly panels | `src/marketpf/data/`, `src/marketpf/apps/panel.py` |
| Applications | probabilistic fair value (posterior, credible intervals, P(price < value), scenario probabilities, channel sensitivity); demand-strength nowcasting from six channels | `src/marketpf/apps/` |
| Research | nine experiments with ids, provenance, timestamps and standardized outputs | `src/marketpf/experiments/`, `results/` |
| Terminal | vanilla JavaScript port of the engine (bit-compatible random numbers, 34 parity checks), canvas charts, MathML mathematics | `web/` |
| Interfaces | CLI, optional FastAPI service, JSON Schemas, platform metadata | `src/marketpf/cli.py`, `src/marketpf/api/`, `schemas/` |

## Learning path

1. [Bayesian filtering](docs/math/01_bayesian_filtering.md) — prediction, update, the likelihood factorization.
2. [Importance sampling](docs/math/02_importance_sampling.md) — weights, ESS, log-sum-exp.
3. [Resampling](docs/math/03_resampling.md) — SIS degeneracy, four schemes, their variances.
4. [The bootstrap filter](docs/math/04_bootstrap_filter.md) — unbiased likelihood, path degeneracy, delays.
5. [Kalman, EKF, UKF](docs/math/05_kalman.md) — derivation from Gaussian conditioning, numerics.
6. [Stochastic volatility](docs/math/06_stochastic_volatility.md) — log-chi-square, QML, GARCH, scoring rules.
7. [Heavy tails and jumps](docs/math/07_heavy_tails_and_jumps.md) — influence functions, mixtures.
8. [Multi-channel fusion](docs/math/08_multichannel.md) — precision addition, correlated errors.
9. [Fair value](docs/math/09_fair_value.md) — the model, identification, what it is not.
10. [Credit, liquidity, demand](docs/math/10_credit_liquidity_demand.md).
11. [Estimation and evaluation](docs/math/11_estimation_and_evaluation.md) — likelihood-based estimation, honest testing.

Each note gives the intuition, the derivation step by step, the code that implements it, the production library it
is checked against, the assumptions and numerical issues, and a synthetic example with a known answer. The
terminal's laboratory shows the intermediate quantities (particle cloud, weights, ESS, resampling events, genealogy,
sequential likelihood) for six models.

## Quick start

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install --no-deps -e .
python -m marketpf selftest                        # 10 s: Philox known answers, unbiased resampling, PF vs exact Kalman
python -m pytest                                   # 81 tests (real-data tests skip without the licensed data)
python -m marketpf experiment E1 E2 E3 E4 E5 --quick    # synthetic experiments in a few minutes
python -m http.server 8860 --directory web         # terminal at http://127.0.0.1:8860 (open web/tests.html for parity)
python -m marketpf serve --port 8861               # optional REST API, docs at /docs
```

```python
import numpy as np
from marketpf import BootstrapFilter, kalman_filter
from marketpf.models.linear_gaussian import LocalLevelModel

m = LocalLevelModel(sigma_x=0.5, sigma_y=1.0)
x, y = m.simulate(200, np.random.default_rng(0))
pf = BootstrapFilter(m, N=5000, seed=1).run(y)
kf = kalman_filter(y, m.linear_gaussian())        # the exact answer the particle filter converges to
print(pf.loglik, kf.loglik, pf.resampling_rate())
```

Real data: see [docs/DATA.md](docs/DATA.md) (`python -m marketpf fetch all` needs a WRDS login for the licensed part).

## Standards this project holds itself to

- Every number is labelled `synthetic`, `historical`, `backtest` or `live`. There are no live results.
- Real inputs enter at their availability time; fundamentals are the values first filed with the SEC (no later
  restatements), with the vendor's restated history kept only as a comparison; universes are formed in the past and keep later delistings;
  parameters are estimated on early windows and frozen; scores are out of sample against simple baselines with
  Diebold-Mariano tests; trading rules are reported after costs.
- When several variants are compared with the same baseline, p-values are Holm-adjusted (E6, E7, E8), and a
  real-data result is called better or worse only if it survives the adjustment.
- Failed experiments and model revisions are reported with the original specification's results.
- The fair-value estimate is a model-implied latent value, not intrinsic value, and **no investment edge is
  claimed**: out of sample, the fair-value model's price forecasts lost to a random walk and its value gap did not
  predict returns.

## Integration with the wider platform

`project.json` (schema `rasmusquant.project/1`) and `rts.yaml` describe the project; `results/index.json`,
`results/experiments/<ID>/result.json` (schema in `schemas/`), `results/rts_experiments.json` and per-experiment
`qros-run.json` manifests expose every result with run ids, model version, timestamps and data provenance.
Nothing requires the central platform to run. Details: [docs/API.md](docs/API.md).

## Repository layout

```
src/marketpf/   core/ models/ data/ apps/ experiments/ export/ api/   the package
web/            index.html, js/ (engine, rng, charts, app), css/, data/ (exported bundle), tests.html
docs/           math/ (derivations), DATA.md, API.md, RESULTS.md
results/        experiments/<ID>/ (result.json, tables/*.csv, web.json, qros-run.json), index.json, runs.jsonl
schemas/        JSON Schemas of the exported files      config/   universes and Wikipedia article map
scripts/        make_parity.py, write_results_md.py, check_prices_wrds.py (prices vs CRSP and TAQ)   tests/  pytest suite
```

## Limitations and what is not done

- The bootstrap proposal is the only particle filter implemented; guided/auxiliary filters and particle smoothers
  (beyond the genealogy smoother) are not. Long delays therefore cost particles accuracy (E2, E8).
- The fair-value model's parameters are pooled across companies; company-specific or time-varying parameters are
  not estimated.
- No revenue consensus in the available I/B/E/S subscription. Fundamentals are first prints from SEC XBRL, which
  begin with each company's first XBRL filing (2009-2011), so the early training windows hold fewer of them;
  earnings press releases (8-K exhibits) are not parsed, so revenue enters the filters at the 10-Q/10-K filing,
  typically days to weeks after the announcement (see docs/DATA.md).
- The liquidity model (`src/marketpf/models/liquidity.py`) is tested on simulated data only; no real-data experiment
  uses it. The credit model's real-data use is one case study (E9), not a test of default prediction.

MIT licence. Nothing in this repository is investment advice.
