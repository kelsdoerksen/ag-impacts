"""
Tercile categories and probabilistic scores for yield forecasts.

The question a decadal forecast can actually answer is categorical and
probabilistic -- "60% chance of a below-normal season" -- not a kg/ha point
value. This module holds the pieces every probabilistic path shares, so a
tercile classifier, a per-member ensemble and a sequence model are all scored
by the same code against the same climatology.

TERCILES ARE PER UNIT, ABOUT THE UNIT'S OWN TREND, FROM TRAINING YEARS ONLY

"Below normal" has to mean the same thing in a district that swings 40% a
year and one that swings 5%, and it has to mean "below this unit's normal",
not "below the national mean" -- otherwise a marginal district is
below-normal every year and the forecast learns the map. So:

    r(u,t)   = y(u,t) - c(u,t)          c = CountyBaseline trend, training years
    s(u)     = sd of r(u, training years)
    class    = below if r < -0.4307 s(u), above if r > +0.4307 s(u), else near

+-0.4307 sd are the terciles of a Gaussian, so each class is ~1/3 of years and
climatology is (1/3, 1/3, 1/3), the reference every skill score is taken
against. Fit inside every fold: estimating s(u) with the held-out year
included would let that year set its own class boundary.

WHY GAUSSIAN EDGES AND NOT EMPIRICAL QUANTILES. The first version used each
unit's empirical 1/3 and 2/3 quantiles, and a zero-skill forecast scored
RPSS +0.05, AUC(below) 0.78 on real HU maize. Under leave-one-year-out,
holding out a drought year removes the training set's lowest residual, which
raises that fold's empirical q1 (r = -0.86 against the held-out year's mean
residual). A Gaussian predictive distribution evaluated against that q1 then
puts MORE probability on "below" exactly in drought years -- skill from the
fold, not the forecast, and strongest where units share the shock. Edges in
the same parametric family as the dressing make a zero forecast give 1/3
regardless of the fold: measured RPSS 0.000, AUC 0.500 on the same rows.

A unit with fewer than `min_years` training residuals takes the median s(u)
of the units in its AOI (the "AOI:" prefix of the unit key).

SCORES

    rps / rpss      ranked probability score over the 3 ordered categories,
                    and its skill vs climatology. The headline: it rewards
                    putting probability in the right category AND near it.
    bs_below/above  Brier score for the outer categories, and BSS vs 1/3.
                    "P(below-normal)" is the number a user acts on.
    auc_below/above discrimination only, insensitive to calibration.
    auc_below_pred  the same from the point forecast alone; see the comment in
                    score_probabilistic for why both are reported.
    crps / crpss    continuous ranked probability score for an ensemble or a
                    Gaussian predictive distribution, vs the unit's training
                    residual distribution. Only when a continuous forecast
                    exists (regression paths, not the classifier).
    spread_skill    mean ensemble sd / rmse of the ensemble mean. 1 is a
                    statistically consistent ensemble; < 1 is over-confident.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

TERCILE_CLASSES = ["below", "near", "above"]


Z_TERCILE = float(norm.ppf(2 / 3))      # 0.4307


class TercileLabeller:
    """Per-unit Gaussian tercile edges on detrended residuals, fit on training rows."""

    def __init__(self, min_years: int = 5):
        self.min_years = int(min_years)
        self.sd: dict = {}              # unit -> residual sd (own, or AOI fallback)
        self.resid: dict = {}           # unit -> training residuals (CRPS clim)
        self.sd_group: dict = {}        # AOI prefix -> median unit sd
        self.sd_global = 1.0
        self.n_fallback = 0

    @staticmethod
    def _group(u) -> str:
        return str(u).split(":", 1)[0]

    def fit(self, units, resid):
        units, resid = np.asarray(units), np.asarray(resid, float)
        ok = np.isfinite(resid)
        units, resid = units[ok], resid[ok]
        self.sd, self.resid, self.n_fallback = {}, {}, 0
        own = {}
        for u in np.unique(units):
            r = resid[units == u]
            self.resid[u] = r
            if len(r) >= self.min_years:
                s = float(np.std(r, ddof=1))
                if s > 0:
                    own[u] = s
        groups: dict = {}
        for u, s in own.items():
            groups.setdefault(self._group(u), []).append(s)
        self.sd_group = {g: float(np.median(v)) for g, v in groups.items()}
        self.sd_global = float(np.median(list(own.values()))) if own else \
            (float(np.std(resid, ddof=1)) if len(resid) > 1 else 1.0)
        for u in self.resid:
            if u in own:
                self.sd[u] = own[u]
            else:
                self.n_fallback += 1
                self.sd[u] = self.sd_group.get(self._group(u), self.sd_global)
        return self

    def sd_for(self, units) -> np.ndarray:
        return np.array([self.sd.get(u, self.sd_group.get(self._group(u), self.sd_global))
                         for u in np.asarray(units)], float)

    def edges_for(self, units) -> tuple[np.ndarray, np.ndarray]:
        s = self.sd_for(units)
        return -Z_TERCILE * s, Z_TERCILE * s

    def label(self, units, resid) -> np.ndarray:
        q1, q2 = self.edges_for(units)
        r = np.asarray(resid, float)
        out = np.full(len(r), "near", dtype=object)
        out[r < q1] = "below"
        out[r > q2] = "above"
        out[~np.isfinite(r)] = None
        return out


# ============================ forecast -> probabilities ============================

def probs_from_ensemble(members: np.ndarray, q1, q2) -> np.ndarray:
    """(n, M) member residual forecasts -> (n, 3) by counting.

    Coarse by construction: with 10 members the only probabilities available
    are multiples of 0.1, and 0 and 1 are reachable, which RPS punishes hard
    when wrong. Reported because it is "the spread for free"; the dressed
    version is the one to quote.
    """
    m = np.asarray(members, float)
    q1, q2 = np.asarray(q1)[:, None], np.asarray(q2)[:, None]
    ok = np.isfinite(m)
    n = ok.sum(axis=1).clip(min=1)
    below = ((m < q1) & ok).sum(axis=1) / n
    above = ((m > q2) & ok).sum(axis=1) / n
    return np.column_stack([below, 1 - below - above, above])


def probs_from_gaussian_mixture(members: np.ndarray, sigma, q1, q2) -> np.ndarray:
    """Each member dressed with N(0, sigma^2), probabilities of the mixture.

    `members` may be (n,) -- a single deterministic forecast dressed with its
    own error distribution -- or (n, M). sigma is per row.
    """
    m = np.asarray(members, float)
    if m.ndim == 1:
        m = m[:, None]
    s = np.asarray(sigma, float)[:, None]
    q1, q2 = np.asarray(q1)[:, None], np.asarray(q2)[:, None]
    with np.errstate(invalid="ignore"):
        pb = np.nanmean(norm.cdf((q1 - m) / s), axis=1)
        pa = np.nanmean(norm.sf((q2 - m) / s), axis=1)
    return np.column_stack([pb, 1 - pb - pa, pa])


def dressing_sigma(resid_var: float, members: np.ndarray | None) -> np.ndarray:
    """Kernel width so the dressed ensemble's total variance matches the error.

    The members' spread is only the CLIMATE part of the uncertainty: ten
    realisations of the weather pushed through one fitted model. It knows
    nothing of the model's own error, which for yield is most of it, so a raw
    member ensemble is badly over-confident. Dressing adds the missing part:
    each member gets a Gaussian kernel of variance

        s^2 = max(sigma_err^2 - var_members, floor * sigma_err^2)

    where sigma_err^2 is the held-out error variance of the ensemble-mean
    forecast. The mixture then has (approximately) sigma_err^2 in total.
    `resid_var` must come from years the model did not train on.
    """
    if members is None or np.ndim(members) == 1:
        return np.full(1 if members is None else len(members), np.sqrt(resid_var))
    var_m = np.nanvar(np.asarray(members, float), axis=1, ddof=1)
    var_m = np.nan_to_num(var_m, nan=0.0)
    return np.sqrt(np.maximum(resid_var - var_m, 0.1 * resid_var))


# =================================== scores ===================================

def onehot(labels, classes=TERCILE_CLASSES) -> np.ndarray:
    lab = np.asarray(labels).astype(str)
    return np.column_stack([(lab == c).astype(float) for c in classes])


def rps(p: np.ndarray, o: np.ndarray) -> np.ndarray:
    """Ranked probability score per row, normalised to [0, 1]."""
    cp, co = np.cumsum(p, axis=1), np.cumsum(o, axis=1)
    k = p.shape[1]
    return ((cp - co) ** 2)[:, :-1].sum(axis=1) / (k - 1)


def crps_ensemble(members: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """Fair-free (standard) CRPS of an ensemble, per row: E|X-y| - 0.5 E|X-X'|."""
    m = np.asarray(members, float)
    if m.ndim == 1:
        m = m[:, None]
    y = np.asarray(obs, float)[:, None]
    t1 = np.nanmean(np.abs(m - y), axis=1)
    # E|X - X'| over all ordered pairs from the sorted sample, O(M log M):
    #   (2 / M^2) sum_i (2i - M - 1) x_(i),  i = 1..M
    # The pairwise form needs (n, M, M) memory -- gigabytes for 490 pooled
    # quantile points on a US fold. Rows with NaN members use their finite ones.
    x = np.sort(m, axis=1)                         # NaN sorts last
    n = np.isfinite(x).sum(axis=1)
    i = np.arange(1, x.shape[1] + 1)[None, :]
    w = (2 * i - n[:, None] - 1).astype(float)
    w[i > n[:, None]] = 0.0
    t2 = 2.0 * np.nansum(w * np.nan_to_num(x), axis=1) / np.maximum(n, 1) ** 2
    return t1 - 0.5 * t2


def crps_gaussian_mixture(members: np.ndarray, sigma, obs) -> np.ndarray:
    """CRPS of an equally weighted Gaussian mixture, closed form per row.

    For a mixture sum_i w_i N(mu_i, s^2):
        CRPS = sum_i w_i A(y - mu_i, s) - 0.5 sum_ij w_i w_j A(mu_i - mu_j, s*sqrt2)
    with A(m, s) = m(2 Phi(m/s) - 1) + 2 s phi(m/s)  (Grimit et al. 2006).
    """
    m = np.asarray(members, float)
    if m.ndim == 1:
        m = m[:, None]
    s = np.asarray(sigma, float)[:, None]
    y = np.asarray(obs, float)[:, None]

    def A(mu, sd):
        z = mu / sd
        return mu * (2 * norm.cdf(z) - 1) + 2 * sd * norm.pdf(z)

    t1 = np.nanmean(A(y - m, s), axis=1)
    d = m[:, :, None] - m[:, None, :]
    t2 = np.nanmean(A(d, s[:, :, None] * np.sqrt(2)), axis=(1, 2))
    return t1 - 0.5 * t2


def crps_climatology(lab: TercileLabeller, units, resid_obs) -> np.ndarray:
    """CRPS of the unit's own training residuals used as an ensemble."""
    out = np.full(len(resid_obs), np.nan)
    pooled = np.concatenate(list(lab.resid.values())) if lab.resid else np.array([0.0])
    for i, (u, y) in enumerate(zip(np.asarray(units), np.asarray(resid_obs, float))):
        r = lab.resid.get(u)
        if r is None or len(r) < 3:
            r = pooled / (lab.sd_global or 1.0) * lab.sd.get(u, lab.sd_global)
        out[i] = float(crps_ensemble(r[None, :], np.array([y]))[0])
    return out


def score_probabilistic(df: pd.DataFrame, prefix: str = "") -> dict:
    """Metrics from columns p_below/p_near/p_above and y_cat (observed class).

    Optional: crps, crps_clim (per row) and ens_sd, resid_true, resid_pred for
    spread-skill. `prefix` names a variant (raw_, dressed_) so several sets of
    probabilities from one run can sit in one metrics row.
    """
    import warnings
    from sklearn.exceptions import UndefinedMetricWarning
    from sklearn.metrics import roc_auc_score
    # Within one held-out year every unit can share a class (a national
    # drought), so a per-fold AUC is often undefined. It is returned as NaN.
    warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
    P = df[[f"{prefix}p_{c}" for c in TERCILE_CLASSES]].to_numpy(float)
    O = onehot(df["y_cat"])
    clim = np.full_like(P, 1 / 3)
    r, rc = rps(P, O).mean(), rps(clim, O).mean()
    out = {f"{prefix}rps": float(r),
           f"{prefix}rpss": float(1 - r / rc) if rc else float("nan")}
    for i, c in ((0, "below"), (2, "above")):
        bs = float(((P[:, i] - O[:, i]) ** 2).mean())
        bsc = float(((1 / 3 - O[:, i]) ** 2).mean())
        out[f"{prefix}bss_{c}"] = 1 - bs / bsc if bsc else float("nan")
        try:
            out[f"{prefix}auc_{c}"] = float(roc_auc_score(O[:, i], P[:, i]))
        except ValueError:
            out[f"{prefix}auc_{c}"] = float("nan")
    # Discrimination of the POINT forecast, independent of the dressing width.
    # The kernel width is fit per fold, and with a near-constant prediction its
    # fold-to-fold noise is all P(below) has left to rank by: on HU 3-year
    # windows auc_below was 0.31 while auc_below_pred was 0.57. A large gap
    # between the two means the probabilities are being ranked by the width.
    if not prefix and "resid_pred" in df.columns:
        rp = df["resid_pred"].to_numpy(float)
        for i, c, sgn in ((0, "below", -1.0), (2, "above", 1.0)):
            try:
                out[f"auc_{c}_pred"] = float(roc_auc_score(O[:, i], sgn * rp))
            except ValueError:
                out[f"auc_{c}_pred"] = float("nan")
    pred = np.array(TERCILE_CLASSES)[P.argmax(axis=1)]
    obs = df["y_cat"].astype(str).to_numpy()
    out[f"{prefix}acc"] = float((pred == obs).mean())
    out[f"{prefix}hss"] = _heidke(obs, pred)
    if f"{prefix}crps" in df.columns and "crps_clim" in df.columns:
        c, cc = df[f"{prefix}crps"].mean(), df["crps_clim"].mean()
        out[f"{prefix}crps"] = float(c)
        out[f"{prefix}crpss"] = float(1 - c / cc) if cc else float("nan")
    return out


def spread_skill(df: pd.DataFrame) -> dict:
    if "ens_sd" not in df.columns:
        return {}
    err = df["resid_true"].to_numpy(float) - df["resid_pred"].to_numpy(float)
    rmse = float(np.sqrt(np.nanmean(err ** 2)))
    sd = float(np.sqrt(np.nanmean(df["ens_sd"].to_numpy(float) ** 2)))
    return {"ens_spread": sd, "ens_rmse": rmse,
            "spread_skill": sd / rmse if rmse else float("nan")}


def reliability_table(df: pd.DataFrame, prefix: str = "", bins: int = 10) -> pd.DataFrame:
    """Forecast probability vs observed frequency, per outer category."""
    rows = []
    O = onehot(df["y_cat"])
    for i, c in ((0, "below"), (2, "above")):
        p = df[f"{prefix}p_{c}"].to_numpy(float)
        b = np.clip((p * bins).astype(int), 0, bins - 1)
        for k in range(bins):
            sel = b == k
            if sel.any():
                rows.append({"category": c, "bin": k, "p_lo": k / bins,
                             "p_hi": (k + 1) / bins, "n": int(sel.sum()),
                             "p_mean": float(p[sel].mean()),
                             "obs_freq": float(O[sel, i].mean())})
    return pd.DataFrame(rows)


def _heidke(y, p, classes=TERCILE_CLASSES) -> float:
    n = len(y)
    if n == 0:
        return float("nan")
    acc = float((y == p).mean())
    exp = sum((y == c).sum() * (p == c).sum() for c in classes) / n ** 2
    return float("nan") if exp >= 1 else (acc - exp) / (1 - exp)
