# Results

Generated from `results/experiments/<ID>/result.json` by `scripts/write_results_md.py`; every number below is read from those files. Data classes: `synthetic` = simulated with a known answer, `historical` = real data evaluated out of sample, `backtest` = simulated trading with costs. Nothing here is live trading or a recommendation.

## E1-particles

**How many particles are necessary?** · data class: `synthetic`

**Question.** How does particle-filter accuracy scale with the number of particles, the series length and the informativeness of the observations?

**Method.** bootstrap PF vs exact Kalman filter (local level) and vs 200k-particle reference runs (stochastic volatility, UNGM); 25-40 replicate runs per setting

**Expected beforehand.** Mean error ~ N^-1/2; Var(log L^) ~ T/N; informative observations need many more particles.

**Answer.** Particle error of the filtered mean falls like N^-0.52 (theory: -0.5). In the local-level model (T=200) N=1,000 leaves an error of 4.6% of the posterior sd and a log-likelihood sd of 0.56. The N needed for a log-likelihood sd of at most 1 grows with the series length (T=50: 300, T=200: 1,000, T=800: 3,000). How informative each observation is matters most: the N needed for a 5% mean error is 1,000 when observations are noisy (KL 0.22 nats per step) and 30,000 when observation noise is 1/30 of the state noise (KL 3.49 nats). For the same 5% accuracy the stochastic-volatility model needs 1,000 particles and the bimodal UNGM 10,000.

- Run `E1-particles-20261209T120152-f8025d`, model `mpf-1.0.0`, config hash `0cdbbdd21879a92b`, 2026-12-09T12:01:52Z to 2026-12-09T12:07:41Z (350 s)
- Data: simulated data only
- Tables: [`a_local_level.csv`](../results/experiments/E1-particles/tables/a_local_level.csv), [`a_summary.csv`](../results/experiments/E1-particles/tables/a_summary.csv), [`b_informativeness.csv`](../results/experiments/E1-particles/tables/b_informativeness.csv), [`b_kl.csv`](../results/experiments/E1-particles/tables/b_kl.csv), [`b_summary.csv`](../results/experiments/E1-particles/tables/b_summary.csv), [`c_nonlinear.csv`](../results/experiments/E1-particles/tables/c_nonlinear.csv), [`c_summary.csv`](../results/experiments/E1-particles/tables/c_summary.csv)

## E2-resampling

**When does resampling cause information loss?** · data class: `synthetic`

**Question.** When does resampling help, when does it only add noise, and what does it do to the particles' past?

**Method.** repeated resampling of fixed weighted samples; 4 schemes x 7 ESS thresholds x 3 information regimes on the local-level model (exact Kalman reference); genealogies; delayed channels vs augmented Kalman

**Expected beforehand.** Resampling uniform-ish weights only adds noise (multinomial most); never resampling collapses; path degeneracy makes long delays costly.

**Answer.** Resampling destroys information whenever the weights were not degenerate. With uniform weights, multinomial resampling adds 0.97x the variance of an iid sample while systematic adds 0.00x. With noisy observations (weights nearly equal) resampling every step gives a filter error of 0.062 posterior sds against 0.061 for resampling only when ESS < N/2; with precise observations never resampling collapses (error 26.29 vs 0.127). The loss that adaptive schedules cannot avoid is path diversity: a precise channel delayed by 40 steps is filtered with error 0.275 posterior sds against 0.046 without delay, because the particles' ancestors at that lag have coalesced.

- Run `E2-resampling-20261209T120742-973c15`, model `mpf-1.0.0`, config hash `25a56f4140851cd2`, 2026-12-09T12:07:42Z to 2026-12-09T12:09:24Z (102 s)
- Data: simulated data only
- Tables: [`a_added_variance.csv`](../results/experiments/E2-resampling/tables/a_added_variance.csv), [`b_schedules.csv`](../results/experiments/E2-resampling/tables/b_schedules.csv), [`b_summary.csv`](../results/experiments/E2-resampling/tables/b_summary.csv), [`c_delay.csv`](../results/experiments/E2-resampling/tables/c_delay.csv), [`c_summary.csv`](../results/experiments/E2-resampling/tables/c_summary.csv)

## E3-outliers

**How robust is the filter to outliers?** · data class: `synthetic`

**Question.** What do isolated outliers and persistent contradictory observations do to Gaussian and heavy-tailed filters?

**Method.** local level with injected outliers (size 0-50 sds, rate 0-20%, bursts); KF vs Gaussian, Student-t and mixture particle filters; 30 datasets per setting

**Expected beforehand.** Gaussian filters (KF or PF) are dragged in proportion to the outlier; heavy tails bound the influence at a small cost on clean data; bursts are eventually believed.

**Answer.** Robustness comes from the likelihood, not from the particles. With 2% outliers of 10 noise-sds the Kalman filter's RMSE is 0.0616 and the Gaussian particle filter's 0.0555, against 0.0428 for a Student-t likelihood and 0.0408 for an explicit outlier mixture; at 50 sds the Gaussian filters' error is 0.2388 while the heavy-tailed ones stay at 0.0405. Where the Gaussian particle filter beats the exact Gaussian (Kalman) answer, that is Monte Carlo failure, not robustness: its weights collapse onto the few particles nearest the outlier (ESS below 1% of N on 2.9% of steps at 50 sds, against 0.0% for the Student-t filter), which happen to be less extreme than the exact posterior. The Student-t model costs +3.1% RMSE when there are no outliers. A persistent contradictory burst is different: every model eventually follows a feed that stays wrong (burst RMSE KF 0.1151, Student-t 0.1125); heavy tails delay that, they cannot prevent it.

- Run `E3-outliers-20261209T120924-a8347e`, model `mpf-1.0.0`, config hash `37c5adc18259e45a`, 2026-12-09T12:09:24Z to 2026-12-09T12:12:16Z (172 s)
- Data: simulated data only
- Tables: [`runs.csv`](../results/experiments/E3-outliers/tables/runs.csv), [`summary.csv`](../results/experiments/E3-outliers/tables/summary.csv)

## E4-nonlinear

**When do nonlinear models outperform Kalman filters?** · data class: `synthetic`

**Question.** As nonlinearity, tail weight, jump intensity and volatility-of-volatility grow, when does the particle filter beat the Kalman filter and its extended/unscented variants?

**Method.** five dials from Kalman-exact to Kalman-wrong; 20 datasets per level; RMSE vs truth, 90% coverage, log predictive score

**Expected beforehand.** Ratios near 1 in the Gaussian corner, rising with each dial.

**Answer.** Ratios of pooled RMSE, Kalman-type / particle filter (above 1 the particle filter is more accurate), with paired t-statistics over 20 datasets. Bimodal UNGM: EKF 4.5x, UKF 1.7x. Heavy-tailed noise: 1.00x at nu=30 rising to 1.26x at nu=2.5. Jumps: 1.06x at 0.5% per step, 1.19x at 10%. Stochastic volatility: the log-r^2 Kalman filter 1.05x-1.15x. Strong but smooth nonlinearity is the exception: at kappa=2 the EKF is 1.30x, but the UKF's point estimate is 0.82x the particle filter's error (t = -0.99, particle filter better in 7 of 20 datasets: not significant); the posterior there is bimodal and the UKF commits to the mode the dynamics favour. For the whole predictive distribution the particle filter is far better (0.64 nats per step in log score).

> Metric revision recorded after the first full run: the summary first used the median of per-dataset RMSEs. With strong nonlinearity the posterior is bimodal, the UKF commits to one mode and is either nearly exact or far off, so per-dataset RMSEs are bimodal and their median (UKF/PF 0.81 at kappa=2) misstates expected accuracy; a check with 3,000-100,000 particles showed the particle filter had converged. Headline ratios now use the pooled RMSE sqrt(mean MSE), which the posterior mean minimizes; median ratios stay in the table.

- Run `E4-nonlinear-20261209T121217-0f11f2`, model `mpf-1.0.0`, config hash `e922de77257d9709`, 2026-12-09T12:12:17Z to 2026-12-09T12:13:59Z (102 s)
- Data: simulated data only
- Tables: [`rmse_ratios.csv`](../results/experiments/E4-nonlinear/tables/rmse_ratios.csv), [`runs.csv`](../results/experiments/E4-nonlinear/tables/runs.csv), [`summary.csv`](../results/experiments/E4-nonlinear/tables/summary.csv)

## E5-fusion

**Can multiple noisy observations improve fair-value estimates? (synthetic)** · data class: `synthetic`

**Question.** When the true fair value is known, how much do analyst targets and fundamental anchors add to what the price says, and how does fusion fail when channel errors are persistent, correlated or biased?

**Method.** simulated 10-year weekly worlds; exact Kalman filter for Gaussian worlds (optimal), particle filter for heavy-tailed/jump worlds; 40 worlds per setting

**Expected beforehand.** Channels help when their errors are independent and their biases known; correlated or persistent errors modelled as independent give overconfident posteriors.

**Answer.** Yes, in a world where the assumptions hold. Price alone pins fair value down to an RMSE of 0.079 (log points); adding targets and fundamental anchors cuts it to 0.047 (-40%) with 90% intervals that still cover 90%. Each extra independent quarterly anchor helps less than the last (RMSE for K = 0, 1, 2, 4, 8: 0.084 / 0.079 / 0.079 / 0.071 / 0.067), far from the 1/sqrt(K) of independent replicates, because weekly prices already carry most of the information and anchors arrive quarterly. Two ways it goes wrong: ignoring the persistence of analyst errors barely changes the error (0.056) but makes the filter overconfident (coverage 58%); with anchor errors correlated at 0.9, a filter assuming independence covers 80% instead of 90%. A channel with a misjudged bias moves the whole posterior.

- Run `E5-fusion-20261209T121359-da2aab`, model `mpf-1.0.0`, config hash `43f0f4a9a8607836`, 2026-12-09T12:13:59Z to 2026-12-09T12:15:20Z (80 s)
- Data: simulated data only
- Tables: [`a_subsets.csv`](../results/experiments/E5-fusion/tables/a_subsets.csv), [`a_summary.csv`](../results/experiments/E5-fusion/tables/a_summary.csv), [`bc_anchors.csv`](../results/experiments/E5-fusion/tables/bc_anchors.csv), [`bc_summary.csv`](../results/experiments/E5-fusion/tables/bc_summary.csv), [`d_biased_channel.csv`](../results/experiments/E5-fusion/tables/d_biased_channel.csv), [`d_summary.csv`](../results/experiments/E5-fusion/tables/d_summary.csv), [`e_heavy_tails.csv`](../results/experiments/E5-fusion/tables/e_heavy_tails.csv), [`e_summary.csv`](../results/experiments/E5-fusion/tables/e_summary.csv)

## E6-volatility

**Latent volatility of the US stock market** · data class: `historical`

**Question.** Does a stochastic-volatility particle filter forecast daily US market risk better than its Kalman approximation, GARCH(1,1) and EWMA, out of sample?

**Method.** Ken French daily market returns 1963-2026; train to 2004, test 2005-2026 one step ahead with frozen parameters; log score, QLIKE, PIT, Diebold-Mariano vs GARCH

**Expected beforehand.** SV-t >= GARCH on density forecasts; QML Kalman worst among the latent-state filters.

**Answer.** Out of sample (2005-2026, 5,470 days) the best one-day density forecast (log score) is SV-t PF, the best variance forecast (QLIKE) is GARCH(1,1). Log scores, nats/day: SV-Gaussian PF 3.2555 (better than GARCH, DM p = 0.000), SV-t PF 3.2569 (better than GARCH, DM p = 0.002), GARCH(1,1) 3.2376, EWMA 3.2232, log-r^2 Kalman 3.2134 (worse than GARCH, DM p = 0.002). QLIKE: GARCH 1.589, SV-Gaussian 1.610, SV-t 1.625. So the latent-volatility filters describe the whole return distribution better than GARCH but GARCH's variance point forecast is better; the weakest latent-state filter is QML Kalman. Estimated Student-t nu = 9.3; the heavy-tailed SV improves on the Gaussian SV out of sample. All 8 comparisons with GARCH are significant at 5% and stay significant after a Holm correction for the 8 tests.

- Run `E6-volatility-20261210T223731-a0e66c`, model `mpf-1.0.0`, config hash `183e4076d542bbe8`, 2026-12-10T22:37:31Z to 2026-12-10T23:00:01Z (1350 s)
- Data: market_return (Ken French data library (daily Mkt-RF + RF), open, french_library)
- Tables: [`oos_by_regime.csv`](../results/experiments/E6-volatility/tables/oos_by_regime.csv), [`oos_scores.csv`](../results/experiments/E6-volatility/tables/oos_scores.csv), [`parameters.csv`](../results/experiments/E6-volatility/tables/parameters.csv)

## E7-fairvalue

**Probabilistic fair value on 53 large caps** · data class: `historical`

**Question.** On real data, do analyst targets and fundamental anchors improve the fair-value posterior's forecasts of future prices, and does the estimated value gap predict returns out of sample?

**Method.** weekly point-in-time panel 2003-2026 (Compustat prices, I/B/E/S targets, first-reported SEC XBRL fundamentals); pooled Gaussian MLE on 2008-2015; Kalman and heavy-tailed particle filters; test 2019-2026: CRPS/log score/coverage vs random walk with DM tests, rank ICs and quintile spreads after costs

**Expected beforehand.** Calibrated intervals are achievable; beating a random walk on price forecasts or finding a robust value-gap return premium is unlikely.

**Answer.** Fitted on 2008-2015, the model says mispricing has a half-life of 9 weeks. Out of sample (2019-2026, 53 companies) adding both channels does not significantly change the model's own 13-week price forecasts: CRPS 0.0859 with price only, 0.0874 with targets and anchors (nominally worse, DM t 2.19, p 0.029, Holm-adjusted over the 24 variant-horizon comparisons 0.192; 52 weeks: 0.1769 vs 0.1770, p 0.900). The heavy-tailed particle-filter version, run with the Gaussian fit's scales, forecasts worse than price alone (DM t +11.5): scales estimated for Gaussian errors do not carry over to Student-t errors. No variant beats a random walk (0.0806 at 13 weeks; all channels worse, DM p 0.000): the mean reversion toward fair value that the 2008-2015 fit implies did not happen. 90% intervals cover 87% at 13 weeks and 76% at 52 (random walk 89%). The value gap does not rank future returns (13-week rank IC +0.020, Newey-West t 0.66); its quintile spread earned -4.7% a year after costs. The earlier published run (Compustat's stored values, one 900-iteration Nelder-Mead pass, half-life 45 weeks) found that the channels improve the 13-week forecasts (DM t -9.3). Run to convergence on the same data (half-life 32 weeks, log-likelihood +74), the channels still improve the forecasts (DM t -9.6). Holding the converged parameters fixed, first prints and stored values give the same answer (DM t +2.2 vs +2.2 with the SEC fit, -9.0 vs -9.6 with the Compustat fit); what differs is the estimate: XBRL filing began in 2009-2011, so the 2008-2015 window holds 1,357 first-print anchor observations against 3,060, and the fits settle on half-lives of 9 and 32 weeks. One channel at a time: with the SEC fit, targets do not significantly change the 13-week forecasts (DM t -2.1) and anchors worsen them (t +7.9); with the Compustat fit, targets improve them (t -9.7, against -9.6 for both channels) and anchors improve them (t -3.9). Under every combination of data and parameters, every variant's 13-week CRPS is above the random walk's.

> Estimation passes (log-likelihood, half-life in weeks): pass 0 41589.1, 10.0 (cached); pass 1 41723.0, 8.8 (cached); pass 2 41730.3, 8.9 (cached); pass 3 41730.5, 8.9 (cached). Converged: a restart of the simplex gains less than 1.0 log-likelihood unit.

> Model revision recorded before the full run: the development run (quick mode, 11 companies) had no persistent anchor-error state; its fit set the sales-anchor noise to 2.4% and its 52-week intervals covered 78%. Following E5 (persistent errors treated as white noise -> overconfidence), a common AR(1) anchor error was added; the old specification is still reported as the variant 'all channels, anchor errors assumed white'.

- Run `E7-fairvalue-20261212T011735-2e4433`, model `mpf-1.0.0`, config hash `017db8f89711da23`, 2026-12-12T01:17:35Z to 2026-12-12T01:41:44Z (1449 s)
- Data: prices (WRDS Compustat secd, licensed, exchange_close); analyst_targets (WRDS I/B/E/S ptgsumu, licensed, ibes_statpers); fundamentals_sec (SEC EDGAR XBRL companyfacts (first reported), open, sec_acceptance); fundamentals (WRDS Compustat fundq (comparison only), licensed, compustat_rdq)
- Tables: [`forecast_scores.csv`](../results/experiments/E7-fairvalue/tables/forecast_scores.csv), [`fundamentals_source_comparison.csv`](../results/experiments/E7-fairvalue/tables/fundamentals_source_comparison.csv), [`parameter_sensitivity.csv`](../results/experiments/E7-fairvalue/tables/parameter_sensitivity.csv), [`parameters.csv`](../results/experiments/E7-fairvalue/tables/parameters.csv), [`showcase_AAOI_sensitivity.csv`](../results/experiments/E7-fairvalue/tables/showcase_AAOI_sensitivity.csv), [`showcase_MSFT_sensitivity.csv`](../results/experiments/E7-fairvalue/tables/showcase_MSFT_sensitivity.csv), [`showcase_NFLX_sensitivity.csv`](../results/experiments/E7-fairvalue/tables/showcase_NFLX_sensitivity.csv), [`showcase_NVDA_sensitivity.csv`](../results/experiments/E7-fairvalue/tables/showcase_NVDA_sensitivity.csv), [`value_gap_ic.csv`](../results/experiments/E7-fairvalue/tables/value_gap_ic.csv), [`value_gap_spread.csv`](../results/experiments/E7-fairvalue/tables/value_gap_spread.csv), [`variants_vs_price_only.csv`](../results/experiments/E7-fairvalue/tables/variants_vs_price_only.csv)

## E8-demand

**Demand strength of hardware and semiconductor makers** · data class: `historical`

**Question.** Does fusing industry production, peers' results, analyst revisions, Wikipedia attention and stock returns into a latent demand state nowcast reported revenue growth better than history alone?

**Method.** 56 companies (formed 2015-12-31), weekly point-in-time channels with delays and mixed frequencies; revenue as first filed with the SEC (Compustat's stored values as a comparison); calibration 2005-2016; nowcasts the week before each 2019-2026 first public disclosure; Kalman and particle filters

**Expected beforehand.** Peers and industry data help a little; returns and attention add little; nothing replaces the company's own guidance (not in this data set).

**Answer.** Out of sample (releases 2019-2026, 1197 firm-quarters, nowcast the week before each first public disclosure), the all-channel Kalman nowcast of year-on-year revenue growth has RMSE 18.3 pp against 18.5 pp for a history-only AR(1) (DM p = 0.565) and 19.0 pp for the random walk; revenue-only state-space 18.7 pp. Adding the five other channels to revenue lowers the Kalman RMSE from 18.7 to 18.3 pp (DM p = 0.000 against revenue only), but the revenue-only state-space model starts behind the AR(1), so the fused nowcast only draws level with it. The most useful single extra channel is 'stock returns' (18.5 pp). Heavy-tailed particle filter, all channels: 17.9 pp; 80% intervals cover 80% (Kalman) and 76% (particle). With the revenue channel alone both filters target the same posterior (revenue noise is Gaussian in both), so their difference is pure particle approximation error: the particle nowcasts differ from the exact Kalman ones by 7.1 pp (RMS) and score 18.3 pp against 18.7 pp. The error is large because a quarterly figure is a 13-week average published up to 16 weeks late, evaluated on states up to 28 weeks back where the particles' ancestry has collapsed (E2); that it lowered the RMSE here is not something the method promises: the exact posterior mean of the same model is the Kalman nowcast, so the gain is an accidental correlation between approximation error and model error in this sample. No configuration beats the history-only AR(1) at the 5% level (best p = 0.18). On Compustat's stored values (which can include later restatements and recasts) the all-channel Kalman nowcast scores 19.5 pp against 18.3 pp on first-reported SEC values; in neither case does it beat the AR(1) at the 5% level.

> Model revision recorded before the full run: in the development run (quick mode, 16 companies) the peers channel used the quarterly residual sd for every weekly peer median, which counts the same quarter several times (RMSE 15.7 pp vs 13.7 revenue-only). Its noise is now inflated by sqrt(mean reporting weeks per quarter) measured on the training window, as for the monthly channels.

> Revenue = first-reported SEC XBRL values, available to the filter only at the 10-Q/10-K acceptance time; growth is like for like (the filing's own year-ago comparative). Each nowcast is made the week before the number's first public disclosure: the earnings announcement (Compustat report date) when it precedes the filing, as it usually does, so no nowcast contains the market's or analysts' reaction to the announced number.

> Training sample (2005-2016): 1312 firm-quarters with first-reported SEC revenue against 2387 on Compustat. XBRL filing began in 2009-2011, so the SEC calibration rests on fewer and later quarters; the test window is the same for both.

- Run `E8-demand-20261209T123647-3e332d`, model `mpf-1.0.0`, config hash `4ebb0da9a3fa2a96`, 2026-12-09T12:36:47Z to 2026-12-09T12:39:56Z (188 s)
- Data: fundamentals (WRDS Compustat fundq, licensed, compustat_rdq); prices (WRDS Compustat secd, licensed, exchange_close); analyst_eps (WRDS I/B/E/S statsumu_epsus, licensed, ibes_statpers); industry (ALFRED first releases, open, alfred_vintage); alt_attention (Wikimedia pageviews, open, wikimedia_monthly); market_return (Ken French, open, french_library); fundamentals_sec (SEC EDGAR XBRL companyfacts (first reported), open, sec_acceptance)
- Tables: [`calibration_regressions.csv`](../results/experiments/E8-demand/tables/calibration_regressions.csv), [`calibration_regressions_compustat.csv`](../results/experiments/E8-demand/tables/calibration_regressions_compustat.csv), [`fundamentals_source_comparison.csv`](../results/experiments/E8-demand/tables/fundamentals_source_comparison.csv), [`nowcasts.csv`](../results/experiments/E8-demand/tables/nowcasts.csv), [`nowcasts_compustat.csv`](../results/experiments/E8-demand/tables/nowcasts_compustat.csv), [`scores.csv`](../results/experiments/E8-demand/tables/scores.csv), [`scores_compustat.csv`](../results/experiments/E8-demand/tables/scores_compustat.csv)

## E9-credit

**Latent credit risk: Wolfspeed before its 2025 Chapter 11** · data class: `historical`

**Question.** What does a Merton particle filter with trading noise say about a real issuer's default probability, week by week, as its equity collapses?

**Method.** weekly Compustat equity value and report-date debt 2018-2025; sigma_A and noise by profile particle likelihood on 2018-2021; 20,000-particle filter; one-year PD posterior vs deterministic inversion

**Expected beforehand.** Rising PD with wide uncertainty as equity becomes a deep out-of-the-money call; a case study only.

**Answer.** Asset volatility estimated from 2018-2021 equity values alone by the particle likelihood: sigma_A = 0.50 with trading noise 0.020. The filtered one-year default probability (posterior median) was 0.0% at the end of 2021 and first exceeded 5% in the week of 2024-02-02, 20% in 2024-08-02 and 50% in 2025-01-10. In that week the 90% posterior band was 57% to 58% and the deterministic inversion gave 58%. The last weekly value of the old shares (2025-09-26) is 90%. The company filed a prepackaged Chapter 11 at the end of June 2025. One firm chosen because it failed: an illustration of the method, not a test of default prediction.

> Case study with a known outcome (one firm chosen because it failed): it illustrates the method and is not evidence that the model predicts defaults. Risk-free rate from the French library; default point = short-term + half of long-term debt (KMV). Asset volatility is held at its 2018-2021 estimate, when leverage was low; with rising leverage a constant sigma_A probably overstates asset risk later, so the later PDs lean high.

- Run `E9-credit-20261209T123957-7075a7`, model `mpf-1.0.0`, config hash `07a142f979ddf4a6`, 2026-12-09T12:39:57Z to 2026-12-09T12:40:13Z (16 s)
- Data: prices (WRDS Compustat secd, licensed, exchange_close); fundamentals (WRDS Compustat fundq, licensed, compustat_rdq); french_rf (Ken French data library (daily RF), open, french_library)
- Tables: [`pd_path.csv`](../results/experiments/E9-credit/tables/pd_path.csv), [`profile_likelihood.csv`](../results/experiments/E9-credit/tables/profile_likelihood.csv)
