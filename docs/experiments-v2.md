# Experiments v2: ensembles, probabilities, windows, TabPFN, cross-region sequences

Five additions on top of the AGU suite. Everything keeps the existing rules:
whole-year folds, training-only baselines, ERA5 and DCPP differing only in the
feature source.

| what | where | flag |
|---|---|---|
| one model per DCPP member, spread "for free" | `run_yield_experiment.py` | `--source dcpp:members --member-train separate\|pooled` |
| tercile target (below / near / above), probabilistic | `run_yield_experiment.py` | `--target tercile` |
| tercile probabilities from any regression | `run_yield_experiment.py` | `--prob` |
| 3-year mean target | `run_yield_experiment.py` | `--window 3` |
| TabPFN v2 | `models.py` | `--model tabpfn` (`pip install "tabpfn>=6.4,<7"`) |
| one cross-AOI sequence model on dekads from sowing | `run_sequence_experiment.py` | `--split loyo\|loao` |
| dekad stores | `era5_features.py`, `compare_dcpp_era5.py` | `--reduce dekads` |
| the grid | `run_experiment_suite.py` | `--grid v2` |

## Probabilities: what the numbers mean

Categories are **per-unit Gaussian terciles of the detrended residual**:
below if the residual is under −0.43 × the unit's training-year residual sd,
above if over +0.43 sd. Fit inside every fold, so climatology is
(1/3, 1/3, 1/3) and every skill score is against it (`probabilistic.py`).

Two leave-one-year-out artifacts were found on real HU maize and designed out.
Both gave a zero-skill forecast free probabilistic skill:

1. *Empirical* tercile edges + a Gaussian forecast: holding out a drought year
   raises that fold's lower edge (r = −0.86), so P(below) rose in drought
   years. Zero forecast: RPSS +0.05, AUC 0.78. Gaussian edges: 0.000 / 0.500.
2. A dressing width of RMS(error)/sd varied 1.0–3.0× by fold and tracked the
   held-out year. Now the width is sd × √(SSE_model / SSE_climatology) on the
   same inner folds, so climatology gets exactly 1/3 each.

Controls after the fix (HU, LOYO): DCPP ridge shrunk to zero RPSS −0.000;
ERA5 features shuffled across years, xgb, RPSS −0.003.

- `rpss`: ranked probability skill score. The headline.
- `bss_below`, `auc_below`: the "60% chance of a below-normal season" number,
  calibration+resolution and discrimination respectively.
- `auc_below_pred`: discrimination of the point forecast alone. The dressing
  width is fit per fold; with a near-constant prediction its fold noise is all
  P(below) can rank by (HU 3-year DCPP: `auc_below` 0.31 vs `_pred` 0.57).
  A big gap between the two means: don't read `auc_below`.
- `crpss`: continuous version, against the unit's own training residuals.
- `spread_skill`: member spread / ensemble-mean RMSE. 1 = consistent.

Three variants per run, prefixed:

- `raw_`: count the members' predictions in each tercile. **This is
  over-confident by construction**: the members' spread is ten weather
  realisations through one fitted model and has no model error in it. On the
  synthetic test panel `spread_skill` was ~0.2 and raw RPSS less than half the
  dressed RPSS. Report it to show the gap, don't quote it as the forecast.
- `dressed_`: each member gets a Gaussian kernel so the total variance
  matches the forecast's error on training years it did not see
  (`--dress-folds`, default 4 inner year-folds, costs 4 extra fits per fold).
- `q_`: TabPFN's own predictive quantiles, pooled over members. No dressing
  needed, so tabpfn defaults to `--dress-folds 0`.

The unprefixed `p_*` / `rpss` is the best available: `q_` > `dressed_` > `raw_`.

## The comparison the member arms are for

`fyN` (`dcpp:ens`, mean of the member *inputs*) vs `fyNm` (`dcpp:members`,
mean of the member *outputs*), on matched rows, by r2_anom and by rpss. The
suite collector already rescores them on the intersection of rows.

## 3-year windows

Target = mean yield over H..H+2 (all three observed), climate = mean of the
three seasons' features, read at leads F, F+1, F+2 of **one** initialisation
s = H − F. Only leads 1–3 are built, so `mean3` runs at era5, fy1 and fy1m
only. Folds drop every training window overlapping the held-out one (starts
H−2..H+2): without that buffer two training targets contain 2/3 of the test
window's yields. 2003–2022 gives 18 windows and only ~6 independent ones, so
expect wide intervals.

## TabPFN

`pip install "tabpfn>=6.4,<7"` into the same env as everything else. No pins
on pandas or scikit-learn (2.2.1 had pandas < 3, scikit-learn < 1.7 and
would have downgraded both). From 6.x the default model is the gated
TabPFN-2.5, so `models.TabPFNModel` requests the open **v2** checkpoint
explicitly, which also stops an HF token from silently switching models.
Checked 2026-12-01: 6.4.1 and 2.2.1 agree to 0.003 RPSS / 0.001 r2_anom on
the same folds. The weights download on first use, no token. The context is capped
at 10k rows by year-stratified subsampling (US, BR, AR), recorded as
`n_context_`. On CPU a 10k-row context is minutes per fold; use the lab PC's
GPU if there is one.

## Cross-region sequence model

Run in the torch env (`ag-deeplearning` on the Mac).

- **Input**: dekad stores, 3 pre-sowing + up to 24 dekads from each unit's own
  sowing date, ragged after harvest (masked). Per-unit climatological
  anomalies by default (`--input-norm anom`), which for DCPP is also the
  lead-dependent drift correction.
- **Target**: per-unit z-score about the detrended trend, training years only.
- **Model**: GRU + learned AOI embedding, embedding dropout to an "unknown"
  token, AOI-balanced sampling (BR would otherwise be the whole model), early
  stopping on held-out training years, 3 seeds averaged per fold.
- **`--split loyo`**: every AOI trained and tested, one year out.
- **`--split loao`**: the held-out AOI is never seen (unknown embedding), and
  `--year-blocks` blocks of years are held out too, so the test AOI-year is
  never in training in any form. AOIs x blocks fits.
- **dcpp:members**: trains on all members' sequences, predicts each,
  raw + dressed probabilities as above.

## Build order on the lab PC

1. Dekad stores (stage 3 only; the stage-2 cubes already exist for leads 1–3):

```sh
S=/mnt/crl_storage/personal_folders/kdoerksen
AOIS=US,FR,HU,RO,SN,ML,BF,ET,ZM,AR,BR,MG
# plan first, then --go. Builds ERA5 and every member at fy1 newest-run.
python python/compare_dcpp_era5.py --share $S --aois $AOIS \
    --harvest-years 2003-2022 --forecast-years 1 --slice-policy newest-run \
    --stage aggregate --reduce dekads --features gdd,edd,tavg,vpd,pr
```

2. Preflight the grid, then run it (two sessions, as for the AGU suite):

```sh
python python/run_experiment_suite.py --grid v2 --share $S --preflight
python python/run_experiment_suite.py --grid v2 --share $S --models ridge,logreg --go
python python/run_experiment_suite.py --grid v2 --share $S --models tabpfn --go
python python/run_experiment_suite.py --grid v2 --share $S --collect
```

3. Sequence runs:

```sh
P=python   # the torch env
$P python/run_sequence_experiment.py --share $S --aois $AOIS --source era5 --split loyo --go
$P python/run_sequence_experiment.py --share $S --aois $AOIS --source era5 --split loao --go
$P python/run_sequence_experiment.py --share $S --aois $AOIS --source dcpp:members \
    --forecast-year 1 --slice-policy newest-run --split loyo --go
$P python/run_sequence_experiment.py --share $S --aois $AOIS --source dcpp:members \
    --forecast-year 1 --slice-policy newest-run --split loao --go
```
