---
title: "Estimating what markets hide: a particle-filter laboratory"
subtitle: Sequential Monte Carlo written from scratch and tested against Kalman filters, then applied to latent volatility, fair value and demand with point-in-time data - including where it fails.
date: 2026-11-29
draft: false
featured: false
toc: false
tags: [state-space models, particle filters, kalman filter, bayesian statistics, volatility, fair value, nowcasting]
category: Market simulators and trading research
status: done
period: Nov 2026
stack: [Python, NumPy, SciPy, pandas, JavaScript]
highlights:
  - {label: "Browser engine vs Python", value: "34 of 34 checks; log-likelihoods equal to 13 digits"}
  - {label: "Daily density forecasts 2005-2026", value: "SV particle filter beats GARCH (DM p = 0.002)"}
  - {label: "Fair-value model vs random walk, 2019-2026", value: "Lost out of sample (p < 0.001)"}
  - {label: "Research experiments", value: "9, failures and revisions reported"}
links:
  - {label: "Code on GitHub", url: "https://github.com/RasmusCodes/market-particle-filter"}
  - {label: "The mathematics, derived step by step", url: "https://github.com/RasmusCodes/market-particle-filter/tree/main/docs/math"}
  - {label: "All results", url: "https://github.com/RasmusCodes/market-particle-filter/blob/main/docs/RESULTS.md"}
  - {label: "Terminal, full screen", url: "/apps/market-particle-filter/"}
cover: /media/market-particle-filter/cover.png
cover_alt: Particle cloud of a bimodal nonlinear benchmark over 60 time steps; the particle-filter mean follows the true hidden state while an extended Kalman filter repeatedly locks onto the mirror-image mode.
---

Most of what matters in markets is never observed directly: a company's underlying demand, the volatility of an index, how far a price is from what the evidence supports. What we see are noisy, delayed, sometimes contradictory readings of it. A particle filter estimates such hidden quantities by carrying thousands of weighted guesses forward in time, moving each with the model's dynamics and re-weighting it by how well it explains every new observation. I wrote the whole machinery from scratch - importance weights, four resampling schemes, the bootstrap filter, Kalman, extended and unscented Kalman filters - checked it against statsmodels, filterpy and the `particles` library, asked five research questions about when it works, and applied it to four hidden quantities on real, point-in-time data: market volatility, fair value, demand and credit risk.

The terminal below runs the same engine in your browser (a JavaScript port that draws the same random numbers as the Python package and reproduces its log-likelihoods to 13 digits). In the laboratory you can change the number of particles, the resampling rule and the noise, inject outliers or make two channels contradict each other, and step through the particle cloud, the weights, the resampling events and the genealogy of the particles. The other tabs hold the research results, the fair-value and demand applications on real data, and the mathematics.

<link rel="stylesheet" href="/apps/market-particle-filter/css/mpf.css?v=20261201a">

<div id="mpf-app" class="mpf mpf-embed" data-hash="off"><p class="mpf-loading">Loading the terminal...</p></div>

<script type="module" src="/apps/market-particle-filter/js/app.js?v=20261211a"></script>

## What I found

| Question | Answer |
|---|---|
| How many particles are necessary? | Error falls like N^-0.5 as theory says, but the number needed depends on how much each observation teaches: 1,000 particles give a 5% error when observations are noisy, 30,000 when observation noise is 1/30 of the state noise. Keeping the likelihood estimate's standard deviation near 1 takes N roughly proportional to the series length (300, 1,000 and 3,000 for 50, 200 and 800 steps). |
| When does resampling lose information? | Whenever the weights were not degenerate: with equal weights multinomial resampling adds the variance of a fresh sample, systematic resampling adds none. Never resampling collapses (an error of 26 posterior standard deviations). What adaptive schedules cannot avoid is lost path diversity: a precise channel delayed 40 steps is filtered with six times the error of the same channel without delay. |
| How robust is the filter to outliers? | Robustness comes from the likelihood, not from the particles. At 50-sigma outliers the Gaussian filters' error is six times that of a Student-t or mixture likelihood, which cost 3% when there are no outliers. A persistent contradictory feed is eventually believed by every model. |
| When do nonlinear models beat Kalman filters? | When the posterior stops looking Gaussian. On a bimodal benchmark the extended Kalman filter's error is 4.5 times the particle filter's and the unscented filter's 1.7 times; with very heavy-tailed noise the Kalman filter's is 1.26 times, with frequent jumps 1.19 times, for stochastic volatility 1.05-1.15 times. The exception: under strong but smooth nonlinearity the unscented filter's point estimate is statistically indistinguishable from the particle filter's (20 datasets, t = -0.99), although the particle filter's predictive distribution is far better. |
| Do more channels improve fair value? | In simulation, yes: targets and fundamental anchors cut the fair-value error by 40% with calibrated intervals, while treating persistent analyst errors as independent cuts 90% coverage to 58%. On 53 large caps the answer hinges on one estimated number, how fast mispricing decays. Fitted on fundamentals as first filed with the SEC, the half-life is 9 weeks and adding targets and anchors together does not significantly change the model's own 13-week price forecasts (nominally worse, Diebold-Mariano t = +2.2, but not significant once the 24 variant-horizon comparisons are corrected for); fitted on Compustat's restated history it is 32 weeks and they make them clearly better (t = -9.6). The anchors are the channel that flips: on their own they make the forecasts worse under the 9-week fit (t = +7.9) and better under the 32-week one (t = -3.9), while targets alone make no significant difference under the 9-week fit and do as well as both channels under the 32-week fit (t = -9.7). With the parameters held fixed the two data sources agree, so the difference is the estimate: XBRL filing starts in 2009-2011 and leaves the 2008-2015 fit with fewer than half the anchors. (An earlier version of this page quoted the Compustat result from an optimizer pass that had not converged; it holds after convergence.) Under every combination every version forecast worse than a random walk (in the main run all six versions significantly so, after the same correction), and the value gap did not predict returns (rank IC +0.02, t = 0.7; quintile spread -5% a year after costs). |
| Latent market volatility, 2005-2026 | Both stochastic-volatility particle filters gave better one-day density forecasts than GARCH(1,1) (log score, Diebold-Mariano p = 0.002 and < 0.001, both still significant after correcting for the eight comparisons with GARCH); GARCH's variance point forecast was better (QLIKE); the log-squared-return Kalman approximation was the weakest latent-volatility filter. |
| Demand strength of 56 hardware and semiconductor makers | On revenue as first filed with the SEC, adding industry production, peers' results, EPS-consensus revisions, Wikipedia attention and stock returns improves on the same model with revenue alone (18.7 to 18.3 percentage points RMSE, p < 0.001), but that model starts behind a history-only AR(1), so the fused nowcast only draws level with it (18.5, p = 0.57; 1,197 releases 2019-2026, each nowcast made the week before the earnings announcement). No configuration beats the AR(1) (best p = 0.18), and Compustat's restated history gives the same answer. On quarterly revenue the particle filter's nowcasts deviate from the exact Kalman answer by 7 points because of path degeneracy. |
| Latent credit risk: Wolfspeed | The filtered one-year default probability passed 5% in February 2024, 20% in August 2024 and 50% in January 2025, before the prepackaged Chapter 11 at the end of June 2025. With trading noise estimated at 2%, equity pins asset value down tightly, so the particle filter's band (57-58% at that point) adds little to the textbook Merton inversion (58%). One firm chosen because it failed: an illustration, not a test. |

The fair-value numbers deserve a warning of their own: the latent value is what the model's measurement equations jointly point to, not intrinsic value. Out of sample its mean-reversion did not show up, so the showcase posteriors in the terminal (NVDA, NFLX, AAOI, MSFT) are a disciplined summary of what price, analysts and fundamentals say - not a forecast, and not a recommendation.

## Data

Every real observation is stored with the time it refers to and the time it became public, and the filters only see it from that moment: Compustat prices at the close, revenue and earnings as first filed with the SEC from the second the 10-Q or 10-K was accepted, I/B/E/S consensus at its snapshot date, first-release industrial production at its vintage date (ALFRED), Wikipedia page views two days after the month ends. A vendor database stores the latest version of each quarter, so a backtest "as of 2019" can see a restatement from 2021; the first prints avoid that. They agree with Compustat within 0.5% for 89% of non-financial company-quarters; the larger gaps are either definitions (Altria and Philip Morris report revenue including excise taxes) or later recasts for divested businesses (HPE, Motorola Solutions, Wolfspeed, Walgreens, CommScope), which a backtest on restated values sees years too early. Both fundamentals-based experiments are also run on Compustat's restated history for comparison. Universes are formed on 31 December 2015 and keep the companies that were later acquired. Parameters are estimated on early windows and frozen; scores are out of sample against random walks, AR(1), GARCH and EWMA. The WRDS data are licensed and not redistributed; the published results on them are derived (scores, parameters, posterior summaries), and the terminal shows weekly closing prices of the four showcase companies for context.

## How it is built

A Python package (`marketpf`) with the filtering engine, ten state-space models (linear Gaussian, nonlinear, heavy-tailed, stochastic volatility, jump diffusion, Merton credit, multi-channel with missing, delayed and temporally aggregated observations), a timestamped data store on Parquet and DuckDB with an SEC EDGAR connector for first-reported fundamentals, the two applications, nine experiments that write standardized JSON and CSV with run identifiers, model version and data provenance, an optional FastAPI service, and 81 tests. Eleven notes derive every algorithm from Bayes' rule. The terminal is plain JavaScript with its own canvas charts and MathML for the mathematics.

## Limits

- Only the bootstrap particle filter is implemented; guided and auxiliary filters and particle smoothers are not, which is why long publication delays cost particles accuracy.
- The fair-value parameters are pooled across companies, and the I/B/E/S subscription used here has no revenue estimates (the demand model uses EPS-consensus revisions instead).
- First-reported fundamentals come from XBRL filings, which began in 2009-2011, so the early estimation windows hold fewer of them; revenue reaches the filters with the 10-Q or 10-K, usually days to weeks after the earnings announcement, because press releases are not parsed.
