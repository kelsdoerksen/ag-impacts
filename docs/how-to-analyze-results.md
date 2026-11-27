# How to analyse the yield experiment results

This covers how to read `skill` and `r_anom` from `run_yield_experiment.py` /
`report_yield_experiment.py`, what counts as a good, OK or weak result, and
how to present it. See `docs/yield-targets.md` for the targets themselves.

## Why the skill numbers look small

`skill = 1 − RMSE_model / RMSE_null`. Three things keep it small:

1. **The null is strong.** It is each district's own baseline (its linear
   trend with `--detrend`), fitted on training years only. It is not a
   national average. The model gets credit only for predicting how far a
   year sits above or below that district's trend.
2. **It is RMSE-based, not MSE-based.** Many papers report
   `1 − MSE/MSE_null` (equal to the R² of the anomalies), which is roughly
   double ours for small values. To convert: `MSE skill = 1 − (1 − skill)²`.
   For example 0.057 → 0.11.
3. **It is capped by the correlation.** A perfectly calibrated model with
   anomaly correlation r reaches at most `skill = 1 − √(1 − r²)`:

| r_anom | maximum RMSE skill (ours) | MSE skill / anomaly R² (common in papers) |
|---|---|---|
| 0.2 | 0.02 | 0.04 |
| 0.3 | 0.05 | 0.09 |
| 0.4 | 0.08 | 0.16 |
| 0.5 | 0.13 | 0.25 |
| 0.6 | 0.20 | 0.36 |
| 0.7 | 0.29 | 0.49 |
| 0.8 | 0.40 | 0.64 |

So a skill of 0.13 corresponds to r = 0.5, a quarter of the interannual
variance explained. That is respectable. Treat **`r_anom` as the headline**
and skill as a check on calibration: skill well below the cap for its r
means the predictions are mis-scaled (see `sd_ratio_anom` below).

## Rough guide by input

These are rules of thumb, not formal thresholds. What counts as "good"
depends on what the model is given.

| | none | weak | OK | good |
|---|---|---|---|---|
| **ERA5** (observed weather, the ceiling), district level | r < 0.1 | 0.1–0.3 | 0.3–0.5 | > 0.5 |
| **DCPP FY1** (≈ a seasonal forecast) | r < 0.1 | 0.1–0.2 | 0.2–0.35 | > 0.35 |
| **DCPP FY2–FY3** (decadal) | ≈ 0 is the expected answer | > 0.1 consistently | — | — |

- **ERA5 is the ceiling.** It shows how much yield variation weather
  explains at all, with this feature set and this yield data. Well-measured
  US county maize with heat-stress features can reach roughly 0.5–0.7.
  Noisy municipal statistics (Brazil) sit lower.
- **DCPP FY1 cannot beat ERA5.** In ENSO-driven regions (Zambia, southern
  and north-eastern Brazil, Argentina), 0.2–0.35 would be a meaningful
  result.
- **FY2–FY3:** interannual weather is essentially unpredictable two to
  three years ahead, so ≈ 0 is not a failure.

## How to present results

1. **Headline `r_anom`.** For a "% of variance explained", give `r_anom²`.
   Brazil ERA5: 0.33² ≈ 11%.
2. **Show the fraction of ERA5's skill that DCPP keeps,
   `r_anom(DCPP) / r_anom(ERA5)`.** This is the research question. Brazil
   (RF, anomaly, detrended, previous-season NDVI and fPAR, shifted labels):
   - **FY1:** 0.17 / 0.33 ≈ **50%**.
   - **FY2:** ≈ 0%.
   - **FY3:** ≈ 20%, but treat that as noise unless it repeats in other
     AOIs.

   The message: "DCPP FY1 keeps about half of what perfect weather
   knowledge gives; by FY2 nothing is left."
3. **Mind the effective sample size.** Districts within a year share
   their weather, so there are about 20 independent years, not tens of
   thousands of rows.
   - **Probably noise:** differences of a few hundredths in r between runs.
   - **Worth discussing:** the same pattern across AOIs or across folds.
4. **Check whether a result rests on one or two years.** The year-by-year
   skill chart (report section 3) shows it. A good average carried by a
   single strong El Niño year is a different story from a consistent gain.
5. **Look at the subset where the signal should be.**
   - **Large producers:** Brazil's largest-quarter municipalities by maize
     area reach r = 0.38 against 0.33 overall.
   - **Water-limited regions:** Rio Grande do Sul reaches 0.54.

   Where water limits yield and the data are good, the signal is clearly
   there. The national average is pulled down by noisy small producers and
   by mixing the two maize seasons.

## Other columns worth checking

| column | what to look for |
|---|---|
| `sd_ratio_anom` | sd of predicted ÷ observed anomaly. A calibrated model sits near `r_anom`, not near 1. Well above `r_anom` means over-amplified predictions (overfitting) |
| `r_space_mean` | mean within-year correlation across districts: did the model get the *map* of a year's anomaly right? |
| `rmse_pct` | the model's RMSE as % of mean yield ("the ERA5/DCPP-driven model is typically off by X% of normal yield"). Says how big the error is, not whether the model helped, because a volatile district has a high value under any model |
| `rmse_clim_pct` | climatology's RMSE (the district trend line) as % of mean yield. Quote it beside `rmse_pct`: Brazil ERA5 28.6% vs climatology 30.3%. It is the same for every run of one AOI, apart from small differences in the rows each run covers |
| `r2` | on absolute yield. Near 0.8–0.9 for almost any model, because location dominates. Don't quote it as skill |
| `n_trees` (xgb) | trees kept by early stopping. Very few at FY2–FY3 means there was nothing learnable at that lead, which is a finding in itself |
| `t_skill`, `t_skill_zero` (delta / zscore) | quote `t_skill`. `t_skill_zero` includes free credit for reversion (see `docs/yield-targets.md`) |

## Current Brazil reading (2026-11-12 runs, shifted labels)

| source | r_anom | skill | reading |
|---|---|---|---|
| ERA5 | 0.33 | 0.057 | OK, held down by data quality |
| DCPP FY1 | 0.17 | 0.010 | weak but real, about half the ceiling |
| DCPP FY2 | 0.00 | −0.015 | none, as expected |
| DCPP FY3 | 0.06 | −0.005 | none, as expected |
