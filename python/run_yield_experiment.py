#!/usr/bin/env python
"""
Train and score a tabular yield model against a named feature source.

One command answers one question: how much of next season's yield can be
predicted from THIS set of engineered features. Swap --source era5 for
--source dcpp:ens and nothing else changes, so the difference in score is the
cost of forecasting the weather rather than observing it.

    source      era5 | dcpp:<member> | dcpp:ens | dcpp:members  (yield_features.py)
    scope       one model per AOI, or --combine for a single pooled model
    split       --test-year Y (one held-out year) or --loo (every year in turn)
    model       rf | gbm | xgb | ridge | enet | mlp | tabpfn   (models.py)
    extras      --add ndvi,fpar,soil_moisture,yield_history
    target      yield | anomaly | delta | zscore | direction | tercile
    window      --window 3: the target is mean yield over H..H+2

PROBABILISTIC OUTPUT (--prob, and always for tercile / dcpp:members)

Every regression run can also say "P(below-normal) = 0.6". The categories are
per-unit terciles of the detrended residual, fit on training years only
(probabilistic.TercileLabeller), so climatology is (1/3, 1/3, 1/3) and every
skill score is against it. Up to three sets of probabilities per run:

    raw_      dcpp:members only. Count the members' predictions in each
              tercile: "the spread for free". Climate uncertainty only, so
              over-confident; reported to show how much.
    dressed_  each member (or the single prediction) gets a Gaussian kernel
              sized so the total variance matches the forecast's error on
              training years it did not see (--dress-folds inner folds).
    q_        tabpfn only: its own predictive quantiles (per member, pooled).

The unprefixed p_below/p_near/p_above are the best available of q_ > dressed_
> raw_. Headline: rpss (ranked probability skill score vs climatology), with
bss_below / auc_below for the decision-relevant category.

PER-MEMBER ENSEMBLES (--source dcpp:members)

    --member-train separate   one model per member, trained and tested on that
                              member's features (10 fits per fold)
    --member-train pooled     one model on all members' training rows stacked,
                              applied to each member's test features
Either way the prediction is the ensemble mean of the member predictions and
the spread is theirs. Compare against --source dcpp:ens on the same rows:
that is the "average the inputs" model, this is "average the outputs".

THREE-YEAR WINDOWS (--window 3)

Target = mean yield over H..H+2, climate = mean of the three seasons' features,
all three from the initialisation s = H - F for a hindcast. Overlapping
windows share years, so a fold holding out window H also drops every training
window that overlaps it (starts H-2 .. H+2). Without that buffer the held-out
window's own yields are 2/3 of two training targets.

FOLDS ARE WHOLE YEARS, ALWAYS

The districts of a country share their weather, so their residuals are
correlated within a year: for Zambian maize r ~ 0.28. Holding out random ROWS
leaves ~70 near-duplicates of each test row in the training set and reports a
score that has nothing to do with forecasting. Every split here removes a
calendar year entirely, which is also what a real forecast faces.

WHAT THE METRICS MEAN

Absolute yield is dominated by which district a row is from -- a productive
county out-yields a marginal one by more than weather ever moves either. A
model can therefore post a healthy R2 having learned only the map. Three
numbers separate that from forecast skill:

    r2            absolute, on kg/ha. Includes the between-unit spread, so it
                  is ~0.8-0.9 for almost any model. Do not quote it as skill.
    r2_anom       1 - SSE/SSE_clim: the share of each unit's interannual
                  variance (about its own training-only baseline) the model
                  explains. = 1 - (1 - skill)^2. The R2 to quote.
    rmse_clim     the per-unit climatology null: predict each unit's own mean
                  (or its fitted trend, with --detrend), fit on TRAINING years
                  only. This is the bar a forecast has to clear.
    rmse_clim_pct rmse_clim as % of mean yield, to sit beside rmse_pct:
                  "model off by X% of normal yield, climatology by Y%".
    skill         1 - rmse/rmse_clim. Positive means the features beat
                  climatology; negative means they are worse than knowing
                  nothing but the district.
    r_anom        correlation after each unit's own baseline is removed from
                  both sides -- the interannual signal, and the number that
                  corresponds to r_anom in compare_dcpp_era5.py.
    r_space       within one year, across units. Reported per fold: it answers
                  "did the model get the geography of this year's anomaly
                  right", which r_anom pooled over folds can hide.

The baseline is re-fit inside every fold on that fold's training rows. Fitting
it once on all years would let the held-out year set its own reference, which
inflates every anomaly metric above.

Examples
--------
    # ERA5 features, US only, leave-one-year-out, random forest
    python python/run_yield_experiment.py --aois US --source era5 --loo

    # the same experiment on the FY1 hindcast ensemble mean
    python python/run_yield_experiment.py --aois US --source dcpp:ens \
        --forecast-year 1 --loo

    # pool the small AOIs to get the sample count up, hold out 2018
    python python/run_yield_experiment.py --aois HU,RO,FR --combine \
        --source era5 --test-year 2018 --add ndvi,yield_history
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import CountyBaseline
from models import CLASSIFIERS, REGRESSORS, SUPPORTED_MODELS, YieldModel
from probabilistic import (TERCILE_CLASSES, TercileLabeller, crps_climatology,
                           crps_ensemble, crps_gaussian_mixture, dressing_sigma,
                           probs_from_ensemble, probs_from_gaussian_mixture,
                           reliability_table, score_probabilistic, spread_skill)
from era5_features import DEFAULT_SLICE_POLICY, SLICE_POLICIES, lead_tag
from yield_features import COVARIATES, DEFAULT_SHARE, Roots, build, parse_source

# A fold with a handful of rows produces a correlation that is mostly noise.
MIN_TEST_ROWS = 5


def parse_years(spec: str) -> list[int]:
    """'2002-2022', '2004,2006', or a mixture."""
    out: set[int] = set()
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part.lstrip("-"):
            lo, hi = part.split("-", 1)
            out |= set(range(int(lo), int(hi) + 1))
        else:
            out.add(int(part))
    return sorted(out)


def _r(a, b) -> float:
    """Pearson r, NaN rather than an exception when it is undefined."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return float("nan")
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def _r2(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss_res = float(((y - p) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return float("nan") if ss_tot == 0 else 1.0 - ss_res / ss_tot


def _r2_anom(y, p, c) -> float:
    """Share of the squared anomaly about the unit's own baseline that the model
    removes: 1 - SSE(model) / SSE(climatology), with the denominator UNCENTRED.

    This is the "proportion of interannual variance explained" and equals
    1 - (1 - skill)^2. Centring the denominator on the anomalies' own mean (as
    _r2 does) is wrong here: within one held-out year that mean is the year's
    national shock, so the score becomes skill against an oracle that already
    knows the shock -- a model that reproduces climatology exactly scored -4.1
    in a synthetic drought year instead of 0, and one that predicted the shock
    exactly scored -0.01 instead of +0.56. Same bug as fixed in
    run_loo_experiment.py in 7fdac09.
    """
    y, p, c = (np.asarray(v, float) for v in (y, p, c))
    ss_clim = float(((y - c) ** 2).sum())
    return float("nan") if ss_clim == 0 else 1.0 - float(((y - p) ** 2).sum()) / ss_clim


def _rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


def score(df: pd.DataFrame) -> dict:
    """Metrics for a set of predictions already carrying baseline columns.

    `df` needs y_true, y_pred, y_clim, unit, harvest_year -- all in kg/ha, so
    an anomaly-target run is inverted back before it gets here and every number
    below is comparable across targets.
    """
    y, p, c = df["y_true"].to_numpy(), df["y_pred"].to_numpy(), df["y_clim"].to_numpy()
    rmse, rmse_c = _rmse(y, p), _rmse(y, c)
    return {
        "n": int(len(df)),
        "n_units": int(df["unit"].nunique()),
        "mean_yield": float(y.mean()),
        "rmse": rmse,
        "rmse_pct": 100.0 * rmse / float(y.mean()) if y.mean() else float("nan"),
        "mae": float(np.mean(np.abs(y - p))),
        "r2": _r2(y, p),
        "rmse_clim": rmse_c,
        "rmse_clim_pct": 100.0 * rmse_c / float(y.mean()) if y.mean() else float("nan"),
        "skill": 1.0 - rmse / rmse_c if rmse_c else float("nan"),
        "r_raw": _r(y, p),
        "r_anom": _r(y - c, p - c),
        "r2_anom": _r2_anom(y, p, c),
        "bias": float(np.mean(p - y)),
        "sd_ratio_anom": (float(np.std(p - c) / np.std(y - c))
                          if np.std(y - c) else float("nan")),
    }


# ================= reference-relative targets: delta, zscore =================

class RefTarget:
    """A target expressed against a reference the forecaster already holds.

        T = (y[u,t] - R[u,t]) / S[u,t]

    delta    R = y[u,t-k]                      S = 1, or R/100 with pct
             "how much will yield change from year t-k", kg/ha or %
    zscore   R = mean of y[u, t-k-w+1 .. t-k]  S = sd of the same years
             "how many of its recent standard deviations will yield move"

    `end` (k) is the most recent year in the reference. It has to be at least
    the lead time: a lead-F forecast is issued before harvest t-F+1 exists, so
    a reference that includes it is a number nobody has yet. --target-lags
    sets it; the default is max(1, F).

    R and S come from the full yield table (yref{k} columns, attached by
    yield_features.reference_yields), not from the rows that survived the
    feature join, so a missing climate year does not erase a reference year.
    Nothing is fit here: R and S are fixed functions of past yields, so there
    is no training-only fitting to get wrong.

    THE NULL. Year-to-year changes revert: after a drought the next change is
    almost certainly up. A model scored against T = 0 (no change / same as the
    recent mean) collects that reversion for free, with or without weather.
    The honest null is the one every other target is scored against -- the
    unit's training-only climatology c (its trend, with --detrend) -- written
    in target units as T_clim = (c - R) / S. It already contains the
    reversion. `skill` (kg/ha) and `t_skill` (target units) are both taken
    against it; `t_skill_zero` against T = 0 is reported only to show how
    much of a naive score is reversion.

    THE ref_clim FEATURE. Weather features cannot see last year's yield, so
    without help the model cannot learn reversion and loses to the null by
    construction. T_clim is therefore added as a feature (disable with
    --no-ref-feature): the model then has the null in hand and can only gain
    on it through the weather.
    """

    def __init__(self, kind: str, end: int, window: int = 5, pct: bool = False,
                 floor: float = 0.05, min_obs: int = 3):
        if kind not in ("delta", "zscore"):
            raise ValueError(kind)
        self.kind, self.end = kind, int(end)
        self.window = int(window) if kind == "zscore" else 1
        self.pct, self.floor = bool(pct), float(floor)
        self.min_obs = min(int(min_obs), self.window)

    @property
    def lags(self) -> list[int]:
        return list(range(self.end, self.end + self.window))

    @property
    def tag(self) -> str:
        if self.kind == "delta":
            return f"delta-lag{self.end}{'-pct' if self.pct else ''}"
        return f"z{self.window}-lag{self.end}"

    def describe(self) -> str:
        if self.kind == "delta":
            unit = "% of" if self.pct else "kg/ha vs"
            return f"change from year t-{self.end} ({unit} y[t-{self.end}])"
        last = self.end + self.window - 1
        return (f"z-score vs years t-{last}..t-{self.end} (mean, sd; sd floored "
                f"at {self.floor:g} x mean; >= {self.min_obs} of {self.window} years)")

    def ref_scale(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """(R, S) per row; NaN where the reference is unavailable."""
        if self.kind == "delta":
            R = df[f"yref{self.end}"].to_numpy(float)
            if self.pct:
                S = np.where(R > 0, R / 100.0, np.nan)
            else:
                S = np.where(np.isfinite(R), 1.0, np.nan)
            return R, S
        v = df[[f"yref{k}" for k in self.lags]].to_numpy(float)
        n = np.isfinite(v).sum(axis=1)
        # Rows with < 2 reference years warn here and are masked just below.
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            R = np.nanmean(np.where(n[:, None] > 0, v, 0.0), axis=1)
            sd = np.nanstd(v, axis=1, ddof=1)
        # Five values give a noisy sd, and repeated yields (common in
        # municipal statistics) give exactly zero. Floor it so a flat history
        # cannot turn an ordinary year into a 20-sigma event.
        S = np.fmax(np.nan_to_num(sd, nan=0.0), self.floor * R)
        bad = (n < self.min_obs) | ~(R > 0)
        R, S = np.where(bad, np.nan, R), np.where(bad, np.nan, S)
        return R, S


def score_target(df: pd.DataFrame) -> dict:
    """Native-unit metrics for a RefTarget run (columns t_true/t_pred/t_clim)."""
    t, p, c = (df[k].to_numpy(float) for k in ("t_true", "t_pred", "t_clim"))
    rm, rc, r0 = _rmse(t, p), _rmse(t, c), _rmse(t, np.zeros_like(t))
    return {"t_rmse": rm, "t_rmse_clim": rc,
            "t_skill": 1.0 - rm / rc if rc else float("nan"),
            "t_rmse_zero": r0,
            "t_skill_zero": 1.0 - rm / r0 if r0 else float("nan"),
            "t_skill_clim_vs_zero": 1.0 - rc / r0 if r0 else float("nan"),
            "t_r": _r(t, p), "t_r_clim": _r(t, c)}


# ======================== the direction target ========================

DIRECTION_CLASSES = ["down", "flat", "up"]


class DirectionLabeller:
    """sign(y[u,t] - y[u,t-k]) with a dead band, fit on training rows only.

    THE BAND. "About the same" needs a width, and it cannot be a fixed number
    of kg/ha: a district whose yield swings 40% year to year and one that
    swings 5% would get bands that mean completely different things. So the
    width is tau * sigma(u,k), where sigma(u,k) is that unit's own standard
    deviation of its k-year differences. tau is in units of the unit's typical
    year-to-year movement, which makes the three classes comparable across
    districts and across AOIs.

    SIGMA IS k-SPECIFIC. The spread of a five-year difference is much larger
    than that of a one-year difference -- for a random walk it grows like
    sqrt(k) -- so a band fitted at k=1 and reused at k=5 would put almost
    everything in "up" or "down". Each lag gets its own sigma.

    FIT ON TRAINING ROWS ONLY. sigma is a property of the distribution the
    model is being asked to predict, so estimating it with the held-out year
    included leaks that year into its own class boundary. A unit with fewer
    than `min_years` differences falls back to the pooled training sigma.

    tau = 0 removes the flat class, giving a plain binary up/down.
    """

    def __init__(self, lag: int, tau: float = 0.5, min_years: int = 4):
        self.lag = int(lag)
        self.tau = float(tau)
        self.min_years = max(int(min_years), 2)
        self.sigma: dict = {}
        self.sigma_global = 1.0
        self.n_fallback = 0

    @property
    def ref_col(self) -> str:
        return f"yref{self.lag}"

    def diffs(self, df: pd.DataFrame) -> np.ndarray:
        return df["yield"].to_numpy(float) - df[self.ref_col].to_numpy(float)

    def fit(self, train: pd.DataFrame):
        d = self.diffs(train)
        units = train["unit"].to_numpy()
        ok = np.isfinite(d)
        self.sigma_global = float(np.std(d[ok], ddof=1)) if ok.sum() > 1 else 1.0
        if not np.isfinite(self.sigma_global) or self.sigma_global <= 0:
            self.sigma_global = 1.0
        self.n_fallback = 0
        for u in np.unique(units):
            sel = (units == u) & ok
            if sel.sum() < self.min_years:
                self.n_fallback += 1
                continue
            sd = float(np.std(d[sel], ddof=1))
            self.sigma[u] = sd if np.isfinite(sd) and sd > 0 else self.sigma_global
        return self

    def label(self, df: pd.DataFrame) -> np.ndarray:
        """Class per row; NaN where the reference year is missing."""
        d = self.diffs(df)
        sig = np.array([self.sigma.get(u, self.sigma_global)
                        for u in df["unit"].to_numpy()])
        band = self.tau * sig
        out = np.full(len(df), "up", dtype=object)
        out[d < -band] = "down"
        if self.tau > 0:
            out[np.abs(d) <= band] = "flat"
        out[~np.isfinite(d)] = None
        return out

    def classes(self) -> list[str]:
        return DIRECTION_CLASSES if self.tau > 0 else ["down", "up"]


def heidke(y_true, y_pred, classes) -> float:
    """Heidke skill score: accuracy corrected for the agreement expected by
    chance from the two marginal distributions. 0 means no better than a
    forecast that reproduces the observed class frequencies at random, 1 is
    perfect. The standard summary for a categorical forecast, and the reason
    raw accuracy is not quoted alone -- with an imbalanced flat band, always
    predicting the common class can score 0.6 at HSS 0."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    n = len(y_true)
    if n == 0:
        return float("nan")
    acc = float((y_true == y_pred).mean())
    exp = sum((y_true == c).sum() * (y_pred == c).sum() for c in classes) / n ** 2
    return float("nan") if exp >= 1 else (acc - exp) / (1 - exp)


def score_direction(df: pd.DataFrame, classes, major: str) -> dict:
    """Metrics for one set of direction predictions.

    `major` is the TRAINING majority class, so acc_major measures the honest
    null -- what a forecast that had learned nothing but the base rate would
    have scored on this same test set.
    """
    import warnings
    from sklearn.metrics import balanced_accuracy_score, f1_score
    y, p = df["y_true"].to_numpy(), df["y_pred"].to_numpy()
    # macro F1 is taken over the full class set on purpose, so that a fold in
    # which a class never occurred still contributes a 0 rather than being
    # quietly averaged out. sklearn warns that y_pred holds a label y_true
    # does not; that is the case being measured, not a mistake.
    warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
    out = {
        "n": int(len(df)),
        "n_units": int(df["unit"].nunique()),
        "acc": float((y == p).mean()),
        "bacc": float(balanced_accuracy_score(y, p)),
        "f1_macro": float(f1_score(y, p, average="macro",
                                   labels=list(classes), zero_division=0)),
        "acc_major": float((y == major).mean()),
        "hss": heidke(y, p, classes),
    }
    out["skill"] = ((out["acc"] - out["acc_major"]) / (1 - out["acc_major"])
                    if out["acc_major"] < 1 else float("nan"))
    for c in classes:
        obs, pred = (y == c), (p == c)
        out[f"n_{c}"] = int(obs.sum())
        out[f"recall_{c}"] = float((pred & obs).sum() / obs.sum()) if obs.sum() else float("nan")
        out[f"prec_{c}"] = float((pred & obs).sum() / pred.sum()) if pred.sum() else float("nan")
    if len(classes) == 2 and "p_up" in df.columns:
        from sklearn.metrics import roc_auc_score
        try:
            out["auc"] = float(roc_auc_score((y == "up").astype(int),
                                             df["p_up"].to_numpy()))
        except ValueError:
            out["auc"] = float("nan")
    return out


def fit_fold_direction(train, test, feats, lab: DirectionLabeller,
                       model_type: str, seed: int,
                       mlp_hidden=None, mlp_alpha=None):
    """Fit on `train`, predict the direction class for `test`.

    The labeller is fit here, inside the fold, for the same reason the
    regression baseline is: the band is estimated from the training years only.
    """
    lab.fit(train)
    y_tr = lab.label(train)
    y_te = lab.label(test)
    keep_tr, keep_te = pd.notna(y_tr), pd.notna(y_te)
    if keep_te.sum() < MIN_TEST_ROWS or keep_tr.sum() < 20:
        return None, None, None
    tr, te = train[keep_tr], test[keep_te]
    y_tr, y_te = y_tr[keep_tr].astype(str), y_te[keep_te].astype(str)
    if len(np.unique(y_tr)) < 2:
        return None, None, None

    model = YieldModel(model_type, random_state=seed, task="classify",
                       mlp_hidden=mlp_hidden, mlp_alpha=mlp_alpha)
    model.fit(tr[feats], y_tr, groups=tr["harvest_year"].to_numpy())
    pred = np.asarray(model.predict(te[feats])).astype(str)

    out = te[["aoi", "unit", "adm2_id", "harvest_year", "yield"]].copy()
    out["y_ref"] = te[lab.ref_col].to_numpy()
    out["delta"] = lab.diffs(te)
    out["band"] = [lab.tau * lab.sigma.get(u, lab.sigma_global)
                   for u in te["unit"]]
    out["y_true"] = y_te
    out["y_pred"] = pred
    out["correct"] = (y_te == pred).astype(int)
    proba = model.predict_proba(te[feats])
    if proba is not None and model.classes_ is not None:
        for i, c in enumerate(model.classes_):
            out[f"p_{c}"] = proba[:, i]
    vals, counts = np.unique(y_tr, return_counts=True)
    imp = model.feature_importances_
    out.attrs["alpha"] = model.alpha_
    out.attrs["n_trees"] = getattr(model, "n_trees_", None)
    return out, (np.asarray(imp, float) if imp is not None else None), str(vals[counts.argmax()])


def fit_fold(train: pd.DataFrame, test: pd.DataFrame, feats: list[str],
             model_type: str, target: str, seed: int, detrend: bool,
             mlp_hidden=None, mlp_alpha=None, ref: "RefTarget | None" = None,
             ref_feature: bool = True, quantiles=None):
    """Fit on `train`, predict `test`, return predictions in kg/ha.

    The per-unit baseline is fit here, on training rows only, and is used for
    two separate purposes: as the reference every anomaly metric is taken
    against, and -- when --target anomaly -- as the offset the model actually
    learns on. Both have to come from the same training-only fit.

    With `ref` (--target delta | zscore) the model learns T = (y - R) / S
    instead, and the prediction is mapped back to kg/ha as R + S T_hat, so
    every kg/ha metric stays comparable with the other targets. The baseline
    is expressed in target units as T_clim = (c - R) / S: the null, and (with
    ref_feature) an extra input. See RefTarget.
    """
    # One row per unit-year for the baseline: a dcpp:members frame repeats
    # each yield once per member, which would inflate every unit's count.
    tb = train.drop_duplicates(["unit", "harvest_year"])
    base = CountyBaseline(detrend=detrend).fit(
        tb["unit"].to_numpy(), tb["yield"].to_numpy(),
        years=tb["harvest_year"].to_numpy() if detrend else None)

    yr_tr = train["harvest_year"].to_numpy() if detrend else None
    yr_te = test["harvest_year"].to_numpy() if detrend else None
    clim_te = base.inverse(test["unit"].to_numpy(), np.zeros(len(test)),
                           standardize=False, years=yr_te)

    X_tr, X_te = train[feats], test[feats]
    y_tr = train["yield"].to_numpy(float)
    if target == "anomaly":
        y_tr = base.transform(train["unit"].to_numpy(), y_tr,
                              standardize=False, years=yr_tr)
    elif ref is not None:
        R_tr, S_tr = ref.ref_scale(train)
        R_te, S_te = ref.ref_scale(test)
        clim_tr = base.inverse(train["unit"].to_numpy(), np.zeros(len(train)),
                               standardize=False, years=yr_tr)
        tclim_tr = (clim_tr - R_tr) / S_tr
        tclim_te = (clim_te - R_te) / S_te
        y_tr = (y_tr - R_tr) / S_tr
        if ref_feature:
            X_tr = X_tr.assign(ref_clim=tclim_tr)
            X_te = X_te.assign(ref_clim=tclim_te)

    model = YieldModel(model_type, random_state=seed, mlp_hidden=mlp_hidden,
                       mlp_alpha=mlp_alpha)
    # groups = the training rows' years, so a CV-tuned linear model picks its
    # penalty by holding out whole years too.
    model.fit(X_tr, y_tr, groups=train["harvest_year"].to_numpy())

    def to_kgha(v):
        if target == "anomaly":
            return base.inverse(test["unit"].to_numpy(), v,
                                standardize=False, years=yr_te)
        if ref is not None:
            return R_te + S_te * v
        return v

    pred = np.asarray(model.predict(X_te), float)
    t_pred = pred
    pred = to_kgha(pred)
    # A monotone map, so quantiles in target units map to quantiles in kg/ha.
    qk = None
    if quantiles is not None:
        qt = model.predict_quantiles(X_te, quantiles)
        if qt is not None:
            qk = np.column_stack([to_kgha(qt[:, j]) for j in range(qt.shape[1])])

    out = test[["aoi", "unit", "adm2_id", "harvest_year", "yield"]].copy()
    out = out.rename(columns={"yield": "y_true"})
    out["y_pred"] = pred
    out["y_clim"] = clim_te
    out["residual"] = out["y_pred"] - out["y_true"]
    if qk is not None:
        for j in range(qk.shape[1]):
            out[f"_q{j}"] = qk[:, j]
    if ref is not None:
        out["y_ref"], out["s_ref"] = R_te, S_te
        out["t_true"] = (out["y_true"].to_numpy(float) - R_te) / S_te
        out["t_pred"], out["t_clim"] = t_pred, tclim_te
    imp = model.feature_importances_
    out.attrs["alpha"] = model.alpha_
    out.attrs["n_trees"] = getattr(model, "n_trees_", None)
    return out, (np.asarray(imp, float) if imp is not None else None)

# ===================== windows, members, probabilities =====================

# Quantile levels asked of a model with a predictive distribution (tabpfn).
# Equally spaced, so the pooled points behave as an ensemble for CRPS.
PROB_QUANTILES = np.linspace(0.02, 0.98, 49)


def train_rows(years: pd.Series, held, window: int) -> np.ndarray:
    """Training mask: drop the held-out years and, for windowed targets,
    every window that shares a year with them (starts within w-1 of one)."""
    held = np.atleast_1d(held)
    y = years.to_numpy()
    d = np.min(np.abs(y[:, None] - held[None, :]), axis=1)
    return d >= max(1, window)


def _fold_kw(a, hidden, ref, ref_feature):
    return dict(model_type=a.model, target=a.target_fit, seed=a.seed,
                detrend=a.detrend, mlp_hidden=hidden, mlp_alpha=a.mlp_alpha,
                ref=ref, ref_feature=ref_feature)


def _collapse_members(long: pd.DataFrame) -> pd.DataFrame:
    """Member rows -> one row per unit-year: ensemble mean, spread, members."""
    key = ["unit", "harvest_year"]
    wide = long.pivot_table(index=key, columns="member", values="y_pred")
    first = long.drop_duplicates(key).set_index(key)
    keep = [c for c in ("aoi", "adm2_id", "y_true", "y_clim", "y_ref", "s_ref",
                        "t_true", "t_clim") if c in first.columns]
    # Columns are gathered and joined in one concat: with TabPFN's 49
    # quantiles x 10 members that is ~500 columns, and adding them one at a
    # time fragments the frame (thousands of PerformanceWarnings per job).
    cols = {"y_pred": wide.mean(axis=1), "ens_sd": wide.std(axis=1, ddof=1),
            "n_members": wide.notna().sum(axis=1)}
    if "t_pred" in long.columns:
        cols["t_pred"] = long.groupby(key)["t_pred"].mean().loc[wide.index]
    for m in wide.columns:
        cols[f"pm_{m}"] = wide[m]
    qcols = sorted((c for c in long.columns if c.startswith("_q")),
                   key=lambda c: int(c[2:]))
    for c in qcols:            # (unit-year, member) quantiles, member-major
        w = long.pivot_table(index=key, columns="member", values=c).loc[wide.index]
        for m in w.columns:
            cols[f"{c}_{m}"] = w[m]
    out = pd.concat([first[keep].loc[wide.index], pd.DataFrame(cols)], axis=1)
    out["residual"] = out["y_pred"] - out["y_true"]
    return out.reset_index()


def fit_fold_any(train, test, feats, a, hidden, ref, ref_feature, quantiles=None):
    """fit_fold, or its per-member ensemble when the frame has a member column."""
    kw = _fold_kw(a, hidden, ref, ref_feature)
    if "member" not in test.columns:
        return fit_fold(train, test, feats, quantiles=quantiles, **kw)
    if a.member_train == "separate":
        parts, imps = [], []
        for m in sorted(test["member"].unique()):
            o, imp = fit_fold(train[train["member"] == m], test[test["member"] == m],
                              feats, quantiles=quantiles, **kw)
            parts.append(o.assign(member=m))
            imps.append(imp)
        long = pd.concat(parts, ignore_index=True)
        imps = [i for i in imps if i is not None]
        imp = np.mean(np.vstack(imps), axis=0) if imps else None
        attrs = parts[0].attrs
    else:
        long, imp = fit_fold(train, test, feats, quantiles=quantiles, **kw)
        attrs = long.attrs
        long = long.assign(member=test["member"].to_numpy())
    out = _collapse_members(long)
    out.attrs.update(attrs)
    return out, imp


def fit_labeller(train, detrend) -> TercileLabeller:
    """Tercile edges from the training rows' detrended residuals."""
    tb = train.drop_duplicates(["unit", "harvest_year"])
    yrs = tb["harvest_year"].to_numpy() if detrend else None
    base = CountyBaseline(detrend=detrend).fit(tb["unit"].to_numpy(),
                                              tb["yield"].to_numpy(), years=yrs)
    clim = base.inverse(tb["unit"].to_numpy(), np.zeros(len(tb)),
                        standardize=False, years=yrs)
    lab = TercileLabeller().fit(tb["unit"].to_numpy(),
                                tb["yield"].to_numpy(float) - clim)
    return lab, base


def dress_error(train, feats, a, hidden, ref, ref_feature, lab) -> float:
    """sqrt(SSE_model / SSE_clim) on inner folds of TRAINING years.

    In-sample residuals would understate the error, most of all for a forest,
    and the dressed probabilities would come out over-confident by exactly
    that amount. So the training years are split into --dress-folds groups,
    the full fit (members and all) is repeated without each, and the error is
    measured on the group left out.

    WHY A RATIO TO CLIMATOLOGY'S ERROR, NOT TO THE UNIT SD. The kernel is
    sigma = ratio * s(u). The first version used RMS(error / s(u)), and on
    real HU maize the resulting width ranged 1.0-3.0 x s(u) across folds and
    tracked the held-out year (r = -0.54 for 3-year windows): the inner-fold
    error also contains the baseline's own extrapolation error, which depends
    on which years are held out. A zero forecast then got a fold-dependent
    width and an AUC(below) of 0.77 from nothing. Measuring the climatology's
    error on the same inner folds and taking the ratio cancels whatever
    inflates both, and gives climatology exactly sigma = s(u), i.e. exactly
    (1/3, 1/3, 1/3) against the Gaussian tercile edges. Errors are scaled by
    s(u) first so volatile units do not dominate the sums.
    """
    yrs = np.array(sorted(train["harvest_year"].unique()))
    k = min(a.dress_folds, len(yrs))
    if k < 2:
        return float("nan")
    rng = np.random.default_rng(a.seed)
    # Windowed targets drop every training window within w-1 years of a held
    # year, so a RANDOM group of 4-5 years would delete nearly all 17 training
    # windows. Contiguous blocks lose only their two edges.
    groups = (np.array_split(yrs, k) if a.window > 1
              else np.array_split(rng.permutation(yrs), k))
    sse_m, sse_c = 0.0, 0.0
    for grp in groups:
        tr = train[train_rows(train["harvest_year"], grp, a.window)]
        va = train[train["harvest_year"].isin(grp)]
        if tr["harvest_year"].nunique() < 3 or va.empty:
            continue
        o, _ = fit_fold_any(tr, va, feats, a, hidden, ref, ref_feature)
        sd = lab.sd_for(o["unit"])
        y = o["y_true"].to_numpy(float)
        sse_m += float((((y - o["y_pred"].to_numpy(float)) / sd) ** 2).sum())
        sse_c += float((((y - o["y_clim"].to_numpy(float)) / sd) ** 2).sum())
    if sse_c <= 0:
        return float("nan")
    return float(np.sqrt(sse_m / sse_c))


def add_probabilities(train, pred, feats, a, hidden, ref, ref_feature) -> pd.DataFrame:
    """Tercile probabilities (and CRPS) for one fold's regression predictions."""
    lab, _ = fit_labeller(train, a.detrend)
    units = pred["unit"].to_numpy()
    q1, q2 = lab.edges_for(units)
    clim = pred["y_clim"].to_numpy(float)
    rt = pred["y_true"].to_numpy(float) - clim
    pred = pred.assign(y_cat=lab.label(units, rt), q1=q1, q2=q2, resid_true=rt,
                       resid_pred=pred["y_pred"].to_numpy(float) - clim).copy()
    pred["crps_clim"] = crps_climatology(lab, units, rt)
    sd_u = lab.sd_for(units)

    pm = [c for c in pred.columns if c.startswith("pm_")]
    members = pred[pm].to_numpy(float) - clim[:, None] if pm else None
    variants = []
    if members is not None:
        P = probs_from_ensemble(members, q1, q2)
        for i, c in enumerate(TERCILE_CLASSES):
            pred[f"raw_p_{c}"] = P[:, i]
        pred["raw_crps"] = crps_ensemble(members, rt)
        variants.append("raw_")

    qc = [c for c in pred.columns if c.startswith("_q")]
    if qc:
        pts = pred[qc].to_numpy(float) - clim[:, None]
        P = probs_from_ensemble(pts, q1, q2)
        for i, c in enumerate(TERCILE_CLASSES):
            pred[f"q_p_{c}"] = P[:, i]
        pred["q_crps"] = crps_ensemble(pts, rt)
        variants.append("q_")
        pred = pred.drop(columns=qc)

    if a.dress_folds and a.dress_folds > 1:
        rel = dress_error(train, feats, a, hidden, ref, ref_feature, lab)
        if np.isfinite(rel):
            err_var = (rel * sd_u) ** 2
            centre = members if members is not None else pred["resid_pred"].to_numpy(float)
            if members is not None:
                var_m = np.nan_to_num(np.nanvar(members, axis=1, ddof=1))
                sig = np.sqrt(np.maximum(err_var - var_m, 0.1 * err_var))
            else:
                sig = np.sqrt(err_var)
            P = probs_from_gaussian_mixture(centre, sig, q1, q2)
            for i, c in enumerate(TERCILE_CLASSES):
                pred[f"dressed_p_{c}"] = P[:, i]
            pred["dressed_crps"] = crps_gaussian_mixture(centre, sig, rt)
            pred["dress_sigma"] = sig
            pred.attrs["dress_rel_err"] = rel
            variants.append("dressed_")

    best = next((v for v in ("q_", "dressed_", "raw_") if v in variants), None)
    if best:
        for c in TERCILE_CLASSES:
            pred[f"p_{c}"] = pred[f"{best}p_{c}"]
        pred["crps"] = pred[f"{best}crps"]
    pred.attrs["prob_variants"] = variants
    pred.attrs["prob_best"] = best
    return pred


def prob_metrics(df: pd.DataFrame, variants) -> dict:
    out = {}
    if "p_below" not in df.columns:
        return out
    out.update(score_probabilistic(df))
    for v in variants:
        out.update(score_probabilistic(df, v))
    out.update(spread_skill(df))
    return out


def fit_fold_tercile(train, test, feats, a, hidden):
    """Classify below / near / above normal; probabilities averaged over members.

    The labeller (per-unit tercile edges on detrended residuals) is fit on the
    training rows inside the fold. With dcpp:members each member's features
    give a probability vector, and the forecast is their average -- for
    --member-train separate, from that member's own classifier.
    """
    lab, base = fit_labeller(train, a.detrend)

    def resid(df):
        yrs = df["harvest_year"].to_numpy() if a.detrend else None
        c = base.inverse(df["unit"].to_numpy(), np.zeros(len(df)),
                         standardize=False, years=yrs)
        return df["yield"].to_numpy(float) - c, c

    r_tr, _ = resid(train)
    y_tr = lab.label(train["unit"].to_numpy(), r_tr)
    ok = pd.notna(y_tr)
    if len(np.unique(y_tr[ok].astype(str))) < 2:
        return None, None

    def fit_predict(tr, ytr, te):
        # Terciles are scored as probabilities, so C is chosen by log-loss.
        model = YieldModel(a.model, random_state=a.seed, task="classify",
                           mlp_hidden=hidden, mlp_alpha=a.mlp_alpha,
                           clf_scoring="neg_log_loss")
        model.fit(tr[feats], ytr.astype(str), groups=tr["harvest_year"].to_numpy())
        P = np.asarray(model.predict_proba(te[feats]), float)
        cls = [str(c) for c in model.classes_]
        full = np.zeros((len(te), 3))
        for i, c in enumerate(TERCILE_CLASSES):
            if c in cls:
                full[:, i] = P[:, cls.index(c)]
        imp = model.feature_importances_
        return full, (np.asarray(imp, float) if imp is not None else None)

    tr = train[ok]
    ytr = y_tr[ok]
    if "member" in test.columns and a.member_train == "separate":
        P = np.zeros((len(test), 3))
        imps = []
        for m in sorted(test["member"].unique()):
            sm, tm = (tr["member"] == m).to_numpy(), (test["member"] == m).to_numpy()
            P[tm], imp = fit_predict(tr[sm], ytr[sm], test[tm])
            imps.append(imp)
        imps = [i for i in imps if i is not None]
        imp = np.mean(np.vstack(imps), axis=0) if imps else None
    else:
        P, imp = fit_predict(tr, ytr, test)

    r_te, c_te = resid(test)
    out = test[["aoi", "unit", "adm2_id", "harvest_year"]].copy()
    out["y_true"] = test["yield"].to_numpy(float)
    out["y_clim"] = c_te
    out["resid_true"] = r_te
    for i, c in enumerate(TERCILE_CLASSES):
        out[f"p_{c}"] = P[:, i]
    if "member" in test.columns:
        out = (out.groupby(["aoi", "unit", "adm2_id", "harvest_year"], as_index=False)
               .mean(numeric_only=True))
    q1, q2 = lab.edges_for(out["unit"].to_numpy())
    out["q1"], out["q2"] = q1, q2
    out["y_cat"] = lab.label(out["unit"].to_numpy(), out["resid_true"].to_numpy())
    out["y_pred_cat"] = np.array(TERCILE_CLASSES)[
        out[[f"p_{c}" for c in TERCILE_CLASSES]].to_numpy().argmax(axis=1)]
    return out, imp


def run_scope(df: pd.DataFrame, feats: list[str], folds: list[int], label: str,
              a, lab: "DirectionLabeller | None" = None,
              ref: "RefTarget | None" = None):
    """Every fold for one model scope (one AOI, or the pooled set).

    `lab` present means the direction task: the labeller carries the lag and
    the band, and the metrics are categorical rather than squared-error.
    `ref` present means a delta / zscore target: rows without a usable
    reference are dropped up front, and native-unit metrics are added.
    """
    preds, per_fold, imps = [], [], []
    ref_feature = ref is not None and not getattr(a, "no_ref_feature", False)
    names = feats + (["ref_clim"] if ref_feature else [])
    if ref is not None:
        R, S = ref.ref_scale(df)
        ok = np.isfinite(R) & np.isfinite(S) & (S > 0)
        print(f"  reference available for {int(ok.sum()):,}/{len(df):,} rows "
              f"({ref.describe()})")
        df = df[ok].reset_index(drop=True)
        folds = [y for y in folds if y in set(df["harvest_year"])]
    classes = lab.classes() if lab else None
    hidden = ([int(x) for x in a.mlp_hidden.split(",") if x.strip()]
              if getattr(a, "mlp_hidden", None) else None)
    window = getattr(a, "window", 1)
    want_prob = getattr(a, "prob", False)
    quantiles = PROB_QUANTILES if (want_prob and a.model == "tabpfn") else None
    variants = []
    for yr in folds:
        test = df[df["harvest_year"] == yr]
        train = df[train_rows(df["harvest_year"], [yr], window)]
        if len(test) < MIN_TEST_ROWS or train["harvest_year"].nunique() < 3:
            print(f"    {yr}: SKIPPED -- {len(test)} test row(s), "
                  f"{train['harvest_year'].nunique()} training year(s)")
            continue

        if a.target == "tercile":
            p, imp = fit_fold_tercile(train, test, feats, a, hidden)
            if p is None:
                print(f"    {yr}: SKIPPED -- one tercile class only in training")
                continue
            m = score_probabilistic(p)
            per_fold.append({"scope": label, "test_year": yr,
                             "n_train": int(len(train)), "n": int(len(p)),
                             "n_units": int(p["unit"].nunique()), **m})
            preds.append(p.assign(scope=label, test_year=yr))
            print(f"    {yr}: n={len(p):>5}  rpss={m['rpss']:+.3f}  "
                  f"bss_below={m['bss_below']:+.3f}  hss={m['hss']:+.3f}")
        elif lab is not None:
            p, imp, major = fit_fold_direction(train, test, feats, lab,
                                               a.model, a.seed, hidden,
                                               a.mlp_alpha)
            if p is None:
                print(f"    {yr}: SKIPPED -- too few labelled rows (reference "
                      f"year t-{lab.lag} missing, or one class only)")
                continue
            m = score_direction(p, classes, major)
            if p.attrs.get("alpha") is not None:
                m["alpha"] = float(p.attrs["alpha"])
            per_fold.append({"scope": label, "test_year": yr,
                             "n_train": int(len(train)), "major": major, **m})
            preds.append(p.assign(scope=label, test_year=yr))
            print(f"    {yr}: n={m['n']:>5}  acc={m['acc']:.3f}  "
                  f"bacc={m['bacc']:.3f}  hss={m['hss']:+.3f}  "
                  f"(null {m['acc_major']:.3f})")
        else:
            p, imp = fit_fold_any(train, test, feats, a, hidden, ref, ref_feature,
                                  quantiles)
            if want_prob:
                p = add_probabilities(train, p, feats, a, hidden, ref, ref_feature)
                variants = p.attrs.get("prob_variants", variants)
            p = p.drop(columns=[c for c in p.columns if c.startswith("_q")])
            m = score(p)
            if ref is not None:
                m.update(score_target(p))
            m.update(prob_metrics(p, variants))
            if "dress_rel_err" in p.attrs:
                m["dress_rel_err"] = float(p.attrs["dress_rel_err"])
            # The selected penalty is a diagnostic in its own right: pinned at
            # the top of the grid means that fold's CV found no signal and the
            # model was shrunk to the mean on purpose.
            if p.attrs.get("alpha") is not None:
                m["alpha"] = float(p.attrs["alpha"])
            # Trees kept by early stopping (xgb). Very few in most folds means
            # the held-out years found little to learn beyond the null.
            if p.attrs.get("n_trees") is not None:
                m["n_trees"] = int(p.attrs["n_trees"])
            # Within this one year, across units: did the model place the
            # anomaly correctly in space.
            m["r_space"] = _r(p["y_true"] - p["y_clim"], p["y_pred"] - p["y_clim"])
            per_fold.append({"scope": label, "test_year": yr,
                             "n_train": int(len(train)), **m})
            preds.append(p.assign(scope=label, test_year=yr))
            print(f"    {yr}: n={m['n']:>5}  rmse={m['rmse']:>8,.0f}  "
                  f"skill={m['skill']:+.3f}  r_space={m['r_space']:+.3f}"
                  + (f"  t_skill={m['t_skill']:+.3f}" if ref is not None else "")
                  + (f"  rpss={m['rpss']:+.3f}" if "rpss" in m else "")
                  + (f"  trees={m['n_trees']}" if "n_trees" in m else ""))

        if imp is not None and len(imp) == len(names):
            imps.append(imp)

    if not preds:
        raise SystemExit(f"[{label}] no fold produced predictions")

    allp = pd.concat(preds, ignore_index=True)
    if a.target == "tercile":
        overall = {"scope": label, "test_year": "ALL", "n_folds": len(per_fold),
                   "n": int(len(allp)), "n_units": int(allp["unit"].nunique()),
                   **score_probabilistic(allp)}
    elif lab is not None:
        # Pooled over folds, the null is the overall observed base rate of the
        # class that was most often the training majority.
        major = pd.Series([f["major"] for f in per_fold]).mode()[0]
        overall = {"scope": label, "test_year": "ALL", "n_folds": len(per_fold),
                   "major": major, **score_direction(allp, classes, major)}
        if "alpha" in per_fold[0]:
            overall["alpha"] = float(np.median([f["alpha"] for f in per_fold]))
    else:
        overall = {"scope": label, "test_year": "ALL",
                   "n_folds": len(per_fold), **score(allp)}
        if ref is not None:
            overall.update(score_target(allp))
        overall.update(prob_metrics(allp, variants))
        if "alpha" in per_fold[0]:
            overall["alpha"] = float(np.median([f["alpha"] for f in per_fold]))
        if "n_trees" in per_fold[0]:
            overall["n_trees"] = float(np.median([f["n_trees"] for f in per_fold]))
        # Mean of the per-fold spatial correlations: the pooled r_anom above
        # mixes the spatial and interannual parts, this one is purely spatial.
        overall["r_space_mean"] = float(np.nanmean([f["r_space"] for f in per_fold]))
    allp.attrs["prob_variants"] = variants

    imp_df = pd.DataFrame(columns=["scope", "feature", "importance"])
    if imps:
        mean_imp = np.mean(np.vstack(imps), axis=0)
        imp_df = (pd.DataFrame({"scope": label, "feature": names,
                                "importance": mean_imp})
                  .sort_values("importance", ascending=False))
    return allp, pd.DataFrame(per_fold + [overall]), imp_df


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    g = p.add_argument_group("what to read")
    g.add_argument("--aois", required=True, help="comma-separated, e.g. US,HU,ZM")
    g.add_argument("--source", default="era5",
                   help="era5 | dcpp:<member> | dcpp:ens | dcpp:members")
    g.add_argument("--forecast-year", type=int, default=None,
                   help="DCPP lead time; default 0 for era5, 1 for dcpp")
    g.add_argument("--slice-policy", choices=list(SLICE_POLICIES),
                   default=DEFAULT_SLICE_POLICY,
                   help="which stage-3 DCPP store to read: fixed-init (fy{F}_) or "
                        "newest-run (fy{F}n_, the season assembled from the newest "
                        "run no newer than s = H - F, so more of it sits at lead 1). "
                        "Build the store with era5_features.py --slice-policy first.")
    g.add_argument("--crop", default="corn")
    g.add_argument("--reduce", choices=["season", "blocks", "dekads"], default="season",
                   help="whole-season aggregates, or season-relative windows")
    g.add_argument("--years", default="2002-2022", help="harvest years")
    g.add_argument("--add", default="", help=f"covariates: {','.join(COVARIATES)}")
    g.add_argument("--phenology-lag", type=int, default=1,
                   help="seasons back for ndvi/fpar/soil_moisture (>=1)")
    g.add_argument("--phenology-suffix", default=None)
    g.add_argument("--yield-lags", type=int, default=3)
    g.add_argument("--yield-shift", default="",
                   help="per-AOI correction to the yield harvest_year label, "
                        "e.g. BR=-1 (see python/check_harvest_offset.py)")
    g.add_argument("--share", default=DEFAULT_SHARE)
    g.add_argument("--era5-root"), g.add_argument("--dcpp-root")
    g.add_argument("--targets-root", help="holds {AOI}_processed_data")

    g = p.add_argument_group("how to fit")
    g.add_argument("--combine", action="store_true",
                   help="one pooled model over all AOIs (default: one each)")
    g.add_argument("--test-year", type=int, help="hold out this year only")
    g.add_argument("--loo", action="store_true",
                   help="leave-one-year-out over every available year")
    g.add_argument("--model", choices=SUPPORTED_MODELS, default="rf",
                   help=f"regression: {', '.join(REGRESSORS)}; "
                        f"direction: {', '.join(CLASSIFIERS)}")
    g.add_argument("--target",
                   choices=["yield", "anomaly", "direction", "delta", "zscore",
                            "tercile"],
                   default="yield",
                   help="'yield' predicts kg/ha. 'anomaly' subtracts each "
                        "unit's training-only baseline first, so the model "
                        "spends its capacity on interannual variation instead "
                        "of the map. 'direction' classifies this year against "
                        "a prior year as up / flat / down. 'delta' predicts "
                        "the change from year t-k (kg/ha, or %% with --pct). "
                        "'zscore' predicts (y - mean)/sd of the --z-window "
                        "years ending at t-k. 'tercile' classifies below / "
                        "near / above each unit's own detrended terciles "
                        "(training years) with probabilistic output. See "
                        "docs/yield-targets.md")
    g.add_argument("--window", type=int, default=1,
                   help="target = mean yield over this many consecutive harvest "
                        "years starting at H (3 for a 3-year mean). Climate is "
                        "the mean of those seasons, leads F..F+w-1 of ONE "
                        "initialisation. Folds drop overlapping windows")
    g.add_argument("--prob", action="store_true",
                   help="regression: also issue tercile probabilities (raw "
                        "member counts, dressed, tabpfn quantiles) and score "
                        "them with RPSS / BSS / CRPS. On by default for "
                        "dcpp:members")
    g.add_argument("--dress-folds", type=int, default=None,
                   help="inner year-folds used to size the dressing kernel "
                        "(0 = no dressed probabilities). Costs this many extra "
                        "fits per outer fold. Default 4, or 0 for tabpfn, whose "
                        "own predictive quantiles already give probabilities")
    g.add_argument("--member-train", choices=["separate", "pooled"],
                   default="separate",
                   help="dcpp:members: one model per member, or one model on "
                        "all members' rows stacked")
    g.add_argument("--target-lags", default=None,
                   help="direction: how many years back the reference year "
                        "is; comma-separated fits one model per lag, e.g. "
                        "1,2,3,5 (default 1). delta / zscore: one value, the "
                        "most recent reference year (default max(1, "
                        "--forecast-year)). Each must be >= --forecast-year")
    g.add_argument("--pct", action="store_true",
                   help="delta only: change in %% of y[t-k] instead of kg/ha")
    g.add_argument("--z-window", type=int, default=5,
                   help="zscore only: number of past years in the reference")
    g.add_argument("--z-floor", type=float, default=0.05,
                   help="zscore only: floor on the reference sd, as a fraction "
                        "of the reference mean")
    g.add_argument("--no-ref-feature", action="store_true",
                   help="delta / zscore: do not give the model the baseline "
                        "in target units (ref_clim) as an input")
    g.add_argument("--flat-band", type=float, default=0.5,
                   help="direction only: half-width of the 'about the same' "
                        "class, in units of each unit's own standard deviation "
                        "of its k-year yield differences (training years only). "
                        "0 removes the flat class, giving binary up/down")
    g.add_argument("--detrend", action="store_true",
                   help="per-unit baseline is a line in year, not a flat mean. "
                        "Use it where a technology trend dominates (US maize)")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--mlp-hidden", default=None,
                   help="MLP layer sizes, e.g. 64,32 (default) or 128,64,32")
    g.add_argument("--mlp-alpha", type=float, default=None,
                   help="pin the MLP's weight decay instead of selecting it by "
                        "grouped CV. The search costs n_splits extra network "
                        "fits per fold, so pin it once you know the decade")

    g = p.add_argument_group("output")
    g.add_argument("--out-dir", default=None,
                   help="default {share}/experiments")
    g.add_argument("--tag", default=None, help="appended to the run directory name")
    g.add_argument("--go", action="store_true",
                   help="without this, print the plan and exit")
    a = p.parse_args(argv)

    if bool(a.test_year) == bool(a.loo):
        raise SystemExit("choose exactly one of --test-year Y or --loo")
    try:
        kind, member = parse_source(a.source)
    except ValueError as exc:
        raise SystemExit(str(exc))
    if a.forecast_year is None:
        a.forecast_year = 0 if kind == "era5" else 1
    if kind == "era5" and a.forecast_year != 0:
        raise SystemExit("ERA5 is observed: --forecast-year must be 0")
    if kind == "dcpp" and a.forecast_year < 1:
        raise SystemExit("a hindcast needs --forecast-year >= 1")
    if kind == "era5" and a.slice_policy != DEFAULT_SLICE_POLICY:
        raise SystemExit("--slice-policy applies to a hindcast only; ERA5 is "
                         "observed and has no initialisation")

    is_members = kind == "dcpp" and member == "members"
    if a.window < 1:
        raise SystemExit("--window must be >= 1")
    if a.window > 1 and a.target not in ("yield", "anomaly", "tercile"):
        raise SystemExit(
            f"--window {a.window} works with --target yield | anomaly | tercile; "
            f"{a.target} compares against single prior years, which is a "
            f"different question from a multi-year mean")
    if is_members and a.target == "direction":
        raise SystemExit("--source dcpp:members does not support --target "
                         "direction; use tercile for a categorical ensemble")
    if is_members or a.target == "tercile":
        a.prob = a.target != "tercile"
    if a.dress_folds is None:
        a.dress_folds = 0 if a.model == "tabpfn" else 4
    # The tercile task trains a classifier; the fold code reads target_fit.
    a.target_fit = a.target
    allowed = CLASSIFIERS if a.target in ("direction", "tercile") else REGRESSORS
    if a.model not in allowed:
        raise SystemExit(
            f"--model {a.model} cannot do --target {a.target}; "
            f"choose from {', '.join(allowed)}")

    tlags, ref = [], None
    if a.target in ("delta", "zscore"):
        ends = parse_years(a.target_lags) if a.target_lags else [max(1, a.forecast_year)]
        if len(ends) != 1:
            raise SystemExit(f"--target {a.target} takes one --target-lags value, "
                             f"got {a.target_lags!r}; run once per lag")
        if ends[0] < max(1, a.forecast_year):
            raise SystemExit(
                f"--target-lags {ends[0]} is shorter than the lead time "
                f"({a.forecast_year}): the reference would include a harvest "
                f"that has not happened when the forecast is issued.")
        if a.target == "zscore" and a.z_window < 2:
            raise SystemExit("--z-window must be >= 2 (an sd needs two years)")
        if a.pct and a.target != "delta":
            raise SystemExit("--pct applies to --target delta only")
        ref = RefTarget(a.target, ends[0], a.z_window, a.pct, a.z_floor)
        tlags = ref.lags
    elif a.target == "direction":
        tlags = parse_years(a.target_lags or "1")
        if not tlags or min(tlags) < 1:
            raise SystemExit(f"--target-lags must be >= 1, got {a.target_lags!r}")
        # The reference year has to be observable when the forecast is issued.
        # A lead-F forecast is made before harvest year H-F+1 exists, so
        # comparing H against H-1 at F=2 asks the model to beat a number
        # nobody has yet.
        bad = [k for k in tlags if k < a.forecast_year]
        if bad:
            raise SystemExit(
                f"--target-lags {bad} are shorter than the lead time "
                f"({a.forecast_year}): at forecast year {a.forecast_year} the "
                f"most recent observable harvest is t-{a.forecast_year}, so the "
                f"reference year must be at least that far back.")
        if a.flat_band < 0:
            raise SystemExit("--flat-band must be >= 0")

    aois = [x.strip() for x in a.aois.split(",") if x.strip()]
    covs = [x.strip() for x in a.add.split(",") if x.strip()]
    bad = [c for c in covs if c not in COVARIATES]
    if bad:
        raise SystemExit(f"unknown --add {bad}; choose from {COVARIATES}")
    years = parse_years(a.years)
    yshift = {}
    for tok in filter(None, (x.strip() for x in a.yield_shift.split(","))):
        k, _, v = tok.partition("=")
        try:
            yshift[k.strip()] = int(v)
        except ValueError:
            raise SystemExit(f"--yield-shift wants AOI=int, got {tok!r}")
    stray = sorted(set(yshift) - set(aois))
    if stray:
        raise SystemExit(f"--yield-shift names AOI(s) not in --aois: {stray}")

    # A lead-F forecast is issued on 1 Nov (H-F), when the latest complete
    # season is H-F, so --phenology-lag below F hands the model NDVI that did
    # not exist at the issue date. That is allowed on purpose: holding the
    # phenology lag fixed across leads (e.g. lag 1 everywhere, "last season's
    # NDVI is always in hand") keeps the covariates identical between runs, so
    # the only thing that differs is the climate source. It is noted rather
    # than refused, and recorded in run_meta.json.
    phen = [c for c in covs if c != "yield_history"]
    phen_note = ""
    if phen and a.phenology_lag < max(1, a.forecast_year):
        phen_note = (f"{', '.join(phen)} at lag {a.phenology_lag} postdates the "
                     f"FY{a.forecast_year} issue date (latest observable season "
                     f"H-{a.forecast_year}); covariates are held fixed across "
                     f"leads, not issue-date-realistic")

    roots = Roots.resolve(a.share, a.era5_root, a.dcpp_root, a.targets_root)
    out_root = Path(a.out_dir) if a.out_dir else roots.share / "experiments"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    split = f"test{a.test_year}" if a.test_year else "loo"
    scope_tag = "pooled" if a.combine else "peraoi"
    tgt = ref.tag if ref is not None else a.target
    if a.target == "direction":
        tgt = (f"dir-lag{'-'.join(str(k) for k in tlags)}"
               f"-b{a.flat_band:g}".replace(".", "p"))
    if a.window > 1:
        tgt = f"{tgt}-w{a.window}"
    if is_members:
        tgt = f"{tgt}-mem{a.member_train[:3]}"
    run_id = "_".join(filter(None, [
        a.source.replace(":", "-"),
        lead_tag(a.forecast_year, a.slice_policy).rstrip("_") or "fy0",
        a.model, tgt,
        scope_tag, split, "-".join(aois) if len(aois) <= 4 else f"{len(aois)}aois",
        a.tag, stamp]))
    run_dir = out_root / run_id

    print("=" * 78)
    print("yield experiment")
    print("=" * 78)
    print(f"  AOIs          : {', '.join(aois)}"
          f"{'  (pooled into one model)' if a.combine else '  (one model each)'}")
    print(f"  source        : {a.source}   forecast year {a.forecast_year}"
          + (f"   slice policy {a.slice_policy}" if kind == "dcpp" else ""))
    print(f"  features      : {a.reduce}"
          f"{'  + ' + ', '.join(covs) if covs else ''}")
    if phen:
        print(f"  phenology lag : {a.phenology_lag} season(s)")
    if phen_note:
        print(f"  note          : {phen_note}")
    print(f"  harvest years : {years[0]}-{years[-1]}")
    if yshift:
        print(f"  yield shift   : " + ", ".join(f"{k} {v:+d}" for k, v in yshift.items()))
    print(f"  split         : {'leave-one-year-out' if a.loo else f'hold out {a.test_year}'}"
          + (f", dropping training windows within {a.window - 1} yr" if a.window > 1 else ""))
    if a.window > 1:
        print(f"  window        : target = mean yield over H..H+{a.window - 1}; climate "
              f"= mean of those seasons"
              + (f", leads {a.forecast_year}..{a.forecast_year + a.window - 1} of "
                 f"s = H - {a.forecast_year}" if kind == "dcpp" else ""))
    if is_members:
        print(f"  members       : every member kept; --member-train {a.member_train}; "
              f"prediction = ensemble mean of member predictions")
    if a.prob or a.target == "tercile":
        print(f"  probabilistic : per-unit detrended terciles (training years); "
              f"RPSS/BSS vs climatology"
              + (f"; dressing from {a.dress_folds} inner year-folds"
                 if a.prob and a.dress_folds > 1 else ""))
    if a.target == "direction":
        band = ("binary up/down" if a.flat_band == 0
                else f"flat band +/-{a.flat_band:g} sd of each unit's "
                     f"k-year differences")
        print(f"  model         : {a.model}   target direction vs t-"
              f"{', t-'.join(str(k) for k in tlags)}")
        print(f"  classes       : {band}")
    else:
        print(f"  model         : {a.model}   target {a.target}"
              f"{'   detrended baseline' if a.detrend else ''}")
    if ref is not None:
        print(f"  target        : {ref.describe()}")
        print(f"  null          : per-unit {'trend' if a.detrend else 'mean'} "
              f"in target units{'' if a.no_ref_feature else ', also given to the model as ref_clim'}")
    print(f"  out           : {run_dir}")
    if not a.go:
        print("\nPlan only. Re-run with --go.")
        return 0

    print("\nassembling:")
    try:
        df, feats, infos = build(roots, aois, a.source, a.crop, a.forecast_year,
                                 a.reduce, years, covs, a.phenology_lag,
                                 a.yield_lags, a.phenology_suffix,
                                 ref_lags=tlags, slice_policy=a.slice_policy,
                                 yield_shift=yshift, window=a.window)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"\ncannot assemble the design matrix:\n{exc}")

    # Pooled absolute-yield fits need some way to tell the AOIs apart, or the
    # model attributes a national yield level to whichever feature happens to
    # correlate with it. An anomaly target removes the level already.
    if a.combine and len(aois) > 1 and a.target == "yield":
        dummies = pd.get_dummies(df["aoi"], prefix="aoi").astype(float)
        df = pd.concat([df, dummies], axis=1)
        feats = feats + list(dummies.columns)
        print(f"  + {len(dummies.columns)} AOI indicator(s) for the pooled "
              f"absolute-yield fit")

    folds = [a.test_year] if a.test_year else sorted(df["harvest_year"].unique())
    if a.test_year and a.test_year not in set(df["harvest_year"]):
        raise SystemExit(
            f"--test-year {a.test_year} is not in the assembled data "
            f"({df.harvest_year.min()}-{df.harvest_year.max()})")

    run_dir.mkdir(parents=True, exist_ok=True)
    scopes = [("pooled", df)] if a.combine else \
             [(aoi, d) for aoi, d in df.groupby("aoi", sort=True)]

    # One model per (scope, target lag). Separate models rather than a
    # multi-output one: the five "is it above t-k" questions have very
    # different base rates and very different amounts of signal, and a shared
    # output head would hide that behind one averaged loss. Running them in one
    # invocation gives the same comparison without the coupling.
    jobs = [(lbl, sub, None) for lbl, sub in scopes] if a.target != "direction" \
        else [(f"{lbl} t-{k}", sub, DirectionLabeller(k, a.flat_band))
              for lbl, sub in scopes for k in tlags]

    preds, folds_tbl, imps = [], [], []
    for label, sub, lab in jobs:
        sub = sub.reset_index(drop=True)
        if lab is not None:
            n_ref = int(sub[lab.ref_col].notna().sum())
            print(f"\n{label}: {len(sub):,} samples ({n_ref:,} with a t-{lab.lag} "
                  f"reference), {sub.unit.nunique()} units, {len(feats)} features")
        else:
            print(f"\n{label}: {len(sub):,} samples, {sub.unit.nunique()} units, "
                  f"{len(feats)} features")
        pr, ft, im = run_scope(sub, feats,
                               [y for y in folds if y in set(sub.harvest_year)],
                               label, a, lab, ref)
        preds.append(pr), folds_tbl.append(ft), imps.append(im)

    variants = sorted({v for pr in preds for v in pr.attrs.get("prob_variants", [])})
    pred_df = pd.concat(preds, ignore_index=True)
    fold_df = pd.concat(folds_tbl, ignore_index=True)
    imp_df = pd.concat(imps, ignore_index=True)

    pred_df.to_csv(run_dir / "predictions.csv", index=False)
    fold_df.to_csv(run_dir / "metrics_by_fold.csv", index=False)
    fold_df[fold_df.test_year == "ALL"].to_csv(run_dir / "metrics_overall.csv",
                                               index=False)
    imp_df.to_csv(run_dir / "importances.csv", index=False)

    if "p_below" in pred_df.columns:
        rel = [reliability_table(pred_df).assign(variant="best")]
        rel += [reliability_table(pred_df, v).assign(variant=v.rstrip("_"))
                for v in variants]
        pd.concat(rel, ignore_index=True).to_csv(run_dir / "reliability.csv",
                                                 index=False)

    if a.target == "tercile":
        from probabilistic import rps, onehot
        P = pred_df[[f"p_{c}" for c in TERCILE_CLASSES]].to_numpy(float)
        pred_df["rps"] = rps(P, onehot(pred_df["y_cat"]))
        unit = (pred_df.groupby(["scope", "aoi", "adm2_id"])
                .agg(n=("rps", "size"), rps=("rps", "mean"))
                .assign(rpss=lambda d: 1 - d.rps / (2 / 9))
                .reset_index().sort_values("rpss", ascending=False))
    elif a.target == "direction":
        unit = (pred_df.groupby(["scope", "aoi", "adm2_id"])
                .agg(n=("correct", "size"), acc=("correct", "mean"),
                     mean_delta=("delta", "mean"), mean_band=("band", "mean"))
                .reset_index().sort_values("acc", ascending=False))
    else:
        unit = (pred_df.assign(sq=lambda d: d.residual ** 2,
                               sq_clim=lambda d: (d.y_clim - d.y_true) ** 2)
                .groupby(["scope", "aoi", "adm2_id"])
                .agg(n=("y_true", "size"), mean_yield=("y_true", "mean"),
                     rmse=("sq", lambda s: float(np.sqrt(s.mean()))),
                     rmse_clim=("sq_clim", lambda s: float(np.sqrt(s.mean()))))
                .assign(skill=lambda d: 1 - d.rmse / d.rmse_clim,
                        r2_anom=lambda d: 1 - (d.rmse / d.rmse_clim) ** 2)
                .reset_index().sort_values("skill", ascending=False))
    unit.to_csv(run_dir / "metrics_by_unit.csv", index=False)

    meta = {"run_id": run_id, "created": stamp, "argv": sys.argv[1:],
            "aois": aois, "combine": bool(a.combine), "source": a.source,
            "forecast_year": a.forecast_year, "slice_policy": a.slice_policy,
            "crop": a.crop, "reduce": a.reduce,
            "covariates": covs, "phenology_lag": a.phenology_lag if phen else None,
            "yield_min_lag": max(1, a.forecast_year) if "yield_history" in covs else None,
            "yield_shift": yshift,
            "model": a.model, "target": a.target, "window": a.window,
            # Version stamp the suite checks before counting a run as done.
            "logreg_cv": "grouped-years" if a.model == "logreg" else None,
            "member_train": a.member_train if is_members else None,
            "prob": bool(a.prob), "prob_variants": variants,
            "dress_folds": a.dress_folds if a.prob else None,
            "detrend": bool(a.detrend), "seed": a.seed,
            "target_lags": tlags, "flat_band": a.flat_band,
            "ref_target": ({"kind": ref.kind, "end": ref.end,
                            "window": ref.window, "pct": ref.pct,
                            "floor": ref.floor, "min_obs": ref.min_obs,
                            "ref_feature": not a.no_ref_feature,
                            "describe": ref.describe()} if ref else None),
            "years": [years[0], years[-1]], "n_features": len(feats),
            "features": feats, "sources": infos,
            "overall": fold_df[fold_df.test_year == "ALL"].to_dict("records")}
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str))

    if a.target == "tercile":
        cols = ["scope", "n", "n_units", "n_folds", "rpss", "bss_below", "bss_above",
                "auc_below", "auc_above", "acc", "hss"]
    elif a.target == "direction":
        cols = ["scope", "n", "n_units", "n_folds", "acc", "acc_major", "skill",
                "bacc", "hss", "f1_macro", "alpha"] + \
               [c for c in fold_df.columns if c.startswith(("n_down", "n_flat",
                                                            "n_up", "recall_"))] + \
               (["auc"] if "auc" in fold_df.columns else [])
    else:
        cols = ["scope", "n", "n_units", "n_folds", "rmse", "rmse_pct", "rmse_clim",
                "rmse_clim_pct",
                "skill", "r2_anom", "r2", "r_anom", "r_space_mean", "bias",
                "sd_ratio_anom", "alpha", "n_trees"]
        if ref is not None:
            cols += ["t_rmse", "t_rmse_clim", "t_skill", "t_skill_zero",
                     "t_skill_clim_vs_zero", "t_r"]
        cols += ["rpss", "bss_below", "auc_below", "auc_below_pred", "crpss"] + \
            [f"{v}{k}" for v in variants for k in ("rpss", "crpss")] + \
            ["spread_skill"]
    cols = [c for c in cols if c in fold_df.columns]
    summary = fold_df[fold_df.test_year == "ALL"][cols].copy()
    for c in ("n", "n_units", "n_folds"):
        summary[c] = summary[c].astype(int)
    print("\n" + "=" * 78)
    print(f"{a.source} fy{a.forecast_year} / {a.model} / target {a.target}")
    print("=" * 78)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    if a.target == "direction":
        print("\n  acc_major is the base-rate null: always predict the training "
              "majority class.")
        print("  skill = (acc - acc_major)/(1 - acc_major); hss corrects "
              "accuracy for chance agreement.")
        print("  bacc averages recall over classes, so a model that ignores the "
              "rare class cannot hide in it.")
    else:
        print("\n  skill > 0 means the features beat the per-unit climatology null.")
        if ref is not None:
            print(f"  t_* are in target units ({ref.describe()}).")
            print("  t_skill is against the same climatology null; t_skill_zero is "
                  "against T = 0 and")
            print("  includes free credit for reversion -- t_skill_clim_vs_zero "
                  "is how much of it")
            print("  the null alone collects.")
    print(f"\nwrote {len(list(run_dir.glob('*')))} file(s) to {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
