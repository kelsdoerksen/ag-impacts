#!/usr/bin/env python
"""
One sequence model across every AOI, on the crop-calendar timeline.

Input is the dekad store (era5_features.py --reduce dekads): for each unit-year
a sequence of 10-day windows counted from that unit's own sowing date, so step
k means "k dekads after sowing" in Hungary and in Zambia alike. One GRU reads
every AOI's sequences, conditioned on a learned AOI embedding, and predicts the
unit's standardised, detrended yield anomaly. The question is whether a climate
response learned in one region transfers to another.

    source    era5 | dcpp:ens | dcpp:<member> | dcpp:members
    split     loyo    leave one YEAR out, every AOI trained and tested
              loao    leave one AOI out: train on the other AOIs, test on the
                      held-out one with an "unknown region" embedding. Years
                      are held out too, in --year-blocks blocks, so the test
                      AOI-year is never in training in any form.
              loao-last
                      the operational version of loao: for each AOI, forecast
                      only its LATEST harvest year H (or its last --last-n
                      years, one fold each) from a model trained on the OTHER
                      AOIs using only years < H -- what a forecaster issuing
                      for H would actually have. The held-out AOI contributes
                      its climate climatology and its own yield history
                      (years < H) to the baseline, never a training row.
    arch      gru     the sequence model (default)
              ridge   GroupedRidgeCV on the same normalised dekads, flattened
              tabpfn  TabPFN v2 on the same flattened dekads
              Same folds, inputs, target and probability code, so the
              architectures differ in nothing else. ridge/tabpfn get no AOI
              information (they are region-agnostic by construction).
    target    z = (y - trend_u(t)) / sd_u   per unit, training years only

Run in the torch env (ag-deeplearning on the Mac):

    python python/run_sequence_experiment.py --aois HU,RO,FR,US --source era5 \\
        --split loyo --go
    python python/run_sequence_experiment.py --aois HU,RO,FR,US,ZM,BR \\
        --source dcpp:members --forecast-year 1 --slice-policy newest-run \\
        --split loao --go

WHY EACH DESIGN CHOICE

* Dekads, not blocks. Blocks are equal fractions of each unit's season, so a
  block is 25 days in Senegal and 39 in Argentina; a model pooled across AOIs
  would read the same sequence position as different lengths of time.

* Anomaly inputs by default (--input-norm anom). Each unit's climate is
  expressed against its own training-years climatology, dekad by dekad. That
  is what lets a response learned in a hot country apply in a cool one, and
  for DCPP it is the standard lead-dependent drift/bias correction: the model's
  climatology is removed rather than the observed one, so a warm-biased
  hindcast is not read as a hot year. Climatology uses CLIMATE from training
  years only -- for a held-out AOI that is its climate, never its yields.

* The target is a per-unit z-score, so one loss serves districts that yield
  1 t/ha and 11 t/ha, and countries whose interannual swing differs ten-fold.

* AOI embedding with dropout. During training the AOI id is replaced by an
  "unknown" token with probability --emb-drop, so the model also learns a
  region-agnostic response. A held-out AOI is always "unknown": that is the
  transfer test. Under loyo the true embedding is used.

* AOI-balanced sampling. Brazil has 4,704 units and Hungary 20. Unweighted,
  the pooled model would be a Brazil model. Each AOI contributes equally per
  epoch (--no-balance to turn off).

* Early stopping on held-out training YEARS, never rows: districts share a
  year's weather, so a random-row validation set is near-duplicates of training.
  The same validation rows give the residual spread used for tercile
  probabilities, so those are sized on data the network did not fit.

* dcpp:members trains on every member's sequence (ten weather realisations of
  each unit-year) and predicts each member separately; the forecast is their
  mean and the spread is theirs, scored as raw and dressed probabilities.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_loader import CountyBaseline  # noqa: E402
from era5_features import DEFAULT_SLICE_POLICY, SLICE_POLICIES, lead_tag  # noqa: E402
from probabilistic import (TERCILE_CLASSES, TercileLabeller,  # noqa: E402
                           crps_climatology, crps_ensemble, crps_gaussian_mixture,
                           probs_from_ensemble, probs_from_gaussian_mixture,
                           reliability_table, score_probabilistic, spread_skill)
from run_yield_experiment import _r, parse_years, score  # noqa: E402
from yield_features import (DEFAULT_SHARE, DEKAD_COL, Roots, build,  # noqa: E402
                            parse_source)

KEY = ["unit", "harvest_year"]


# ================================ data ================================

def to_tensor(df: pd.DataFrame, feats: list[str]):
    """Wide dekad columns -> X (n, T, C), mask (n, T), channel names."""
    parsed = [(c, DEKAD_COL.match(c)) for c in feats]
    chans = sorted({m.group("base") for c, m in parsed if m})
    steps = sorted({int(m.group("k")) for c, m in parsed if m})
    X = np.full((len(df), len(steps), len(chans)), np.nan, dtype=np.float32)
    for ci, ch in enumerate(chans):
        for ti, k in enumerate(steps):
            col = f"{ch}_d{k:02d}"
            if col in df.columns:
                X[:, ti, ci] = df[col].to_numpy(np.float32)
    mask = np.isfinite(X).all(axis=2)
    return X, mask, chans, steps


def normalise(X, mask, df, train_years, how: str):
    """Per-fold input scaling, statistics from training YEARS only.

    anom: x - mean_u(x over training years), per unit/step/channel, divided by
          the AOI's pooled sd of those anomalies per step/channel.
    raw:  (x - mean) / sd per step/channel over all training rows.
    both: the two concatenated along channels.
    """
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)   # all-NaN padding steps
    tr = df["harvest_year"].isin(train_years).to_numpy()
    out = []
    if how in ("raw", "both"):
        mu = np.nanmean(X[tr], axis=0)
        sd = np.nanstd(X[tr], axis=0)
        out.append((X - mu) / np.where(sd > 0, sd, 1.0))
    if how in ("anom", "both"):
        A = np.full_like(X, np.nan)
        units = df["unit"].to_numpy()
        aois = df["aoi"].to_numpy()
        for u in np.unique(units):
            sel = units == u
            ref = sel & tr
            if not ref.any():
                continue
            A[sel] = X[sel] - np.nanmean(X[ref], axis=0)
        for a in np.unique(aois):
            sel = aois == a
            ref = sel & tr
            sd = np.nanstd(A[ref], axis=0) if ref.any() else np.ones(X.shape[1:])
            A[sel] = A[sel] / np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
        out.append(A)
    Z = np.concatenate(out, axis=2)
    Z[~mask] = 0.0
    Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
    # Position and in-season flag: the GRU sees where in the season it is.
    T = X.shape[1]
    pos = np.broadcast_to((np.arange(T, dtype=np.float32) / T)[None, :, None],
                          (len(X), T, 1))
    return np.concatenate([Z, pos, mask[:, :, None].astype(np.float32)], axis=2)


def fit_target(df: pd.DataFrame, train_years, detrend: bool):
    """Per-unit trend and sd from training years; z for every row."""
    tb = df[df["harvest_year"].isin(train_years)].drop_duplicates(KEY)
    yrs = tb["harvest_year"].to_numpy() if detrend else None
    base = CountyBaseline(detrend=detrend).fit(tb["unit"].to_numpy(),
                                              tb["yield"].to_numpy(float), years=yrs)
    ya = df["harvest_year"].to_numpy() if detrend else None
    u = df["unit"].to_numpy()
    z = base.transform(u, df["yield"].to_numpy(float), standardize=True, years=ya)
    c = base.inverse(u, np.zeros(len(df)), standardize=False, years=ya)
    s = base.inverse(u, np.ones(len(df)), standardize=True, years=ya) - c
    lab = TercileLabeller().fit(tb["unit"].to_numpy(),
                                tb["yield"].to_numpy(float) -
                                base.inverse(tb["unit"].to_numpy(), np.zeros(len(tb)),
                                             standardize=False, years=yrs))
    return z.astype(np.float32), c, s, lab


# ================================ model ================================

def make_model(n_in, n_aoi, hidden, emb_dim, dropout):
    import torch
    from torch import nn

    class SeqNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.unknown = n_aoi
            self.emb = nn.Embedding(n_aoi + 1, emb_dim)
            self.gru = nn.GRU(n_in + emb_dim, hidden, batch_first=True)
            self.head = nn.Sequential(
                nn.Linear(2 * hidden + emb_dim, hidden), nn.ReLU(),
                nn.Dropout(dropout), nn.Linear(hidden, 1))

        def forward(self, x, m, aoi):
            e = self.emb(aoi)
            h, _ = self.gru(torch.cat([x, e[:, None, :].expand(-1, x.shape[1], -1)], 2))
            mf = m.float()[:, :, None]
            mean = (h * mf).sum(1) / mf.sum(1).clamp(min=1)
            last_idx = (m.long().cumsum(1).argmax(1))
            last = h[torch.arange(len(h)), last_idx]
            return self.head(torch.cat([mean, last, e], 1)).squeeze(1)

    return SeqNet()


def train_one(Xtr, Mtr, Atr, ytr, wtr, Xva, Mva, Ava, yva, n_aoi, a, seed, device):
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = make_model(Xtr.shape[2], n_aoi, a.hidden, a.emb_dim, a.dropout).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    T = lambda v, dt=torch.float32: torch.as_tensor(v, dtype=dt, device=device)  # noqa: E731
    xv, mv, av, yv = T(Xva), T(Mva, torch.bool), T(Ava, torch.long), T(yva)
    p = wtr / wtr.sum()
    n_per_epoch = min(len(Xtr), a.samples_per_epoch)
    best, best_state, bad, hist = np.inf, None, 0, []
    for ep in range(a.epochs):
        net.train()
        idx = rng.choice(len(Xtr), n_per_epoch, replace=True, p=p)
        for b in range(0, n_per_epoch, a.batch):
            j = idx[b:b + a.batch]
            aoi = Atr[j].copy()
            drop = rng.random(len(j)) < a.emb_drop
            aoi[drop] = n_aoi
            loss = torch.nn.functional.mse_loss(
                net(T(Xtr[j]), T(Mtr[j], torch.bool), T(aoi, torch.long)), T(ytr[j]))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(torch.nn.functional.mse_loss(net(xv, mv, av), yv))
        hist.append(vl)
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    net.load_state_dict(best_state)
    return net, best, len(hist)


def predict(net, X, M, A, device, batch=4096):
    import torch
    out = []
    net.eval()
    with torch.no_grad():
        for b in range(0, len(X), batch):
            out.append(net(torch.as_tensor(X[b:b + batch], device=device),
                           torch.as_tensor(M[b:b + batch], device=device),
                           torch.as_tensor(A[b:b + batch], dtype=torch.long,
                                           device=device)).cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def fit_tabular(a, Xn, z, w, is_fit, is_val, is_test, years):
    """ridge / tabpfn on the flattened normalised dekads, same rows as the GRU.

    AOI balance by resampling with the same 1/n_aoi weights the GRU's sampler
    uses: Brazil's 4,704 units would otherwise be most of every fit. TabPFN's
    context is capped at 10k rows, so it gets a balanced 10k draw.
    """
    from models import YieldModel
    flat = Xn.reshape(len(Xn), -1)
    rng = np.random.default_rng(a.seed)
    idx = np.flatnonzero(is_fit)
    n = min(len(idx), 10_000 if a.arch == "tabpfn" else a.tabular_rows)
    p = w[idx] / w[idx].sum() if a.balance else None
    pick = rng.choice(idx, n, replace=a.balance, p=p)
    # --device reaches TabPFN too: without it tabpfn takes cuda:0 and
    # collides with a suite TabPFN session on the same GPU (OOM, 2026-12-02).
    model = YieldModel(a.arch, random_state=a.seed, device=a.device)
    model.fit(flat[pick], z[pick], groups=years[pick])
    zv = np.asarray(model.predict(flat[is_val]), float)
    zt = np.asarray(model.predict(flat[is_test]), float)
    return zv, zt, [{"val_mse": float(np.mean((z[is_val] - zv) ** 2)),
                     "epochs": 0, "alpha": getattr(model, "alpha_", None)}]


# ================================ folds ================================

def make_folds(df, split: str, year_blocks: int, seed: int, last_n: int = 1):
    """[(held_aois or None, held_years, year_max)].

    held_aois None means test every AOI. year_max, when set, restricts
    TRAINING to harvest years < year_max (loao-last: nothing from the
    forecast year or after, in any AOI).
    """
    years = np.array(sorted(df["harvest_year"].unique()))
    if split == "loyo":
        return [(None, [int(y)], None) for y in years]
    if split == "loao-last":
        # "Latest" means latest with real coverage: cy-bench BF reports ~45
        # provinces a year to 2014 and ONE from 2016, so its literal last
        # years would score a single unit. Years with fewer than half the
        # AOI's median units-per-year are passed over.
        out = []
        for aoi, g in df.groupby("aoi", sort=True):
            n_u = g.drop_duplicates(["unit", "harvest_year"]).groupby("harvest_year")["unit"].size()
            good = sorted(n_u[n_u >= 0.5 * n_u.median()].index)
            skipped = sorted(set(n_u.index[n_u.index > good[-1]]))
            if skipped:
                print(f"  {aoi}: last year(s) {skipped} skipped, "
                      f"{n_u.loc[skipped].tolist()} unit(s) vs median {int(n_u.median())}")
            for h in good[-last_n:]:
                out.append(([aoi], [int(h)], int(h)))
        return out
    rng = np.random.default_rng(seed)
    blocks = np.array_split(rng.permutation(years), max(1, year_blocks))
    return [([aoi], sorted(int(y) for y in b), None)
            for aoi in sorted(df["aoi"].unique()) for b in blocks]


def run_fold(df, X, M, aoi_idx, held_aois, held_years, a, device, year_max=None):
    years = set(df["harvest_year"].unique())
    train_years = sorted(years - set(held_years))
    if year_max is not None:
        train_years = [y for y in train_years if y < year_max]
    is_test = df["harvest_year"].isin(held_years).to_numpy().copy()
    in_held_aoi = (df["aoi"].isin(held_aois).to_numpy() if held_aois
                   else np.zeros(len(df), bool))
    if held_aois:
        is_test &= in_held_aoi
    is_train = df["harvest_year"].isin(train_years).to_numpy() & ~in_held_aoi

    Xn = normalise(X, M, df, train_years, a.input_norm)
    z, c, s, lab = fit_target(df, train_years, a.detrend)

    # Validation: whole training years, for early stopping and error spread.
    rng = np.random.default_rng(a.seed + len(held_years) + hash(tuple(held_years)) % 997)
    ty = np.array(sorted(df.loc[is_train, "harvest_year"].unique()))
    n_val = max(2, int(round(a.val_frac * len(ty))))
    val_years = rng.choice(ty, n_val, replace=False)
    is_val = is_train & df["harvest_year"].isin(val_years).to_numpy()
    is_fit = is_train & ~is_val
    ok = np.isfinite(z)
    is_fit &= ok
    is_val &= ok

    w = np.ones(len(df))
    if a.balance:
        counts = df.loc[is_fit, "aoi"].value_counts()
        w = 1.0 / df["aoi"].map(counts).fillna(1).to_numpy()
    A_test = aoi_idx.copy()
    if held_aois:
        A_test[:] = len(a.aoi_list)            # unknown region
    preds_te, preds_va, info = [], [], []
    if a.arch != "gru":
        zv, zt, info = fit_tabular(a, Xn, z, w, is_fit, is_val, is_test,
                                   df["harvest_year"].to_numpy())
        preds_te, preds_va = [zt], [zv]
    for k in range(a.n_seeds if a.arch == "gru" else 0):
        net, vl, n_ep = train_one(Xn[is_fit], M[is_fit], aoi_idx[is_fit], z[is_fit],
                                  w[is_fit], Xn[is_val], M[is_val], aoi_idx[is_val],
                                  z[is_val], len(a.aoi_list), a, a.seed + k, device)
        preds_te.append(predict(net, Xn[is_test], M[is_test], A_test[is_test], device))
        A_val = aoi_idx[is_val].copy()
        if held_aois:
            A_val[:] = len(a.aoi_list)
        preds_va.append(predict(net, Xn[is_val], M[is_val], A_val, device))
        info.append({"val_mse": vl, "epochs": n_ep})
    zt = np.mean(preds_te, axis=0)
    zv = np.mean(preds_va, axis=0)
    # Error of the network relative to climatology's (z = 0) on held-out
    # training years: sqrt(SSE / SSE_clim). A ratio, so climatology gets
    # exactly s(u) and the Gaussian terciles give it exactly 1/3 each -- see
    # run_yield_experiment.dress_error for the fold artifact a plain RMS left.
    # Under loao it is measured with the unknown embedding too.
    sigma_z = float(np.sqrt(np.sum((z[is_val] - zv) ** 2) / np.sum(z[is_val] ** 2)))

    te = df.loc[is_test, ["aoi", "unit", "adm2_id", "harvest_year", "yield"]
                + (["member"] if "member" in df else [])].copy()
    te["z_true"], te["z_pred"] = z[is_test], zt
    te["y_clim"], te["s_unit"] = c[is_test], s[is_test]
    te["y_pred"] = te["y_clim"] + te["s_unit"] * te["z_pred"]
    return te, lab, sigma_z, info


def finish_fold(te: pd.DataFrame, lab: TercileLabeller, sigma_z: float) -> pd.DataFrame:
    """Collapse members, attach tercile probabilities and CRPS."""
    te = te.rename(columns={"yield": "y_true"})
    if "member" in te.columns:
        wide = te.pivot_table(index=KEY, columns="member", values="y_pred")
        first = te.drop_duplicates(KEY).set_index(KEY).loc[wide.index]
        out = first[["aoi", "adm2_id", "y_true", "y_clim", "s_unit", "z_true"]].copy()
        out["y_pred"] = wide.mean(axis=1)
        out["ens_sd"] = wide.std(axis=1, ddof=1)
        for m in wide.columns:
            out[f"pm_{m}"] = wide[m]
        out = out.reset_index()
    else:
        out = te
    units = out["unit"].to_numpy()
    clim = out["y_clim"].to_numpy(float)
    q1, q2 = lab.edges_for(units)
    rt = out["y_true"].to_numpy(float) - clim
    out["resid_true"] = rt
    out["resid_pred"] = out["y_pred"].to_numpy(float) - clim
    out["y_cat"] = lab.label(units, rt)
    out["crps_clim"] = crps_climatology(lab, units, rt)
    err_var = (sigma_z * lab.sd_for(units)) ** 2
    pm = [c for c in out.columns if c.startswith("pm_")]
    variants = []
    if pm:
        mem = out[pm].to_numpy(float) - clim[:, None]
        P = probs_from_ensemble(mem, q1, q2)
        for i, k in enumerate(TERCILE_CLASSES):
            out[f"raw_p_{k}"] = P[:, i]
        out["raw_crps"] = crps_ensemble(mem, rt)
        var_m = np.nan_to_num(np.nanvar(mem, axis=1, ddof=1))
        sig = np.sqrt(np.maximum(err_var - var_m, 0.1 * err_var))
        centre = mem
        variants.append("raw_")
    else:
        sig = np.sqrt(err_var)
        centre = out["resid_pred"].to_numpy(float)
    P = probs_from_gaussian_mixture(centre, sig, q1, q2)
    for i, k in enumerate(TERCILE_CLASSES):
        out[f"dressed_p_{k}"] = P[:, i]
        out[f"p_{k}"] = P[:, i]
    out["dressed_crps"] = crps_gaussian_mixture(centre, sig, rt)
    out["crps"] = out["dressed_crps"]
    variants.append("dressed_")
    out.attrs["variants"] = variants
    return out


def metrics(d: pd.DataFrame, variants) -> dict:
    m = score(d)
    m.update(score_probabilistic(d))
    for v in variants:
        m.update(score_probabilistic(d, v))
    m.update(spread_skill(d))
    m["r_z"] = _r(d["resid_true"], d["resid_pred"])
    return m


# ================================ main ================================

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("data")
    g.add_argument("--aois", required=True)
    g.add_argument("--source", default="era5")
    g.add_argument("--forecast-year", type=int, default=None)
    g.add_argument("--slice-policy", choices=list(SLICE_POLICIES),
                   default=DEFAULT_SLICE_POLICY)
    g.add_argument("--crop", default="corn")
    g.add_argument("--years", default="2003-2022", help="harvest years")
    g.add_argument("--channels", default="",
                   help="subset of dekad features, e.g. gdd,edd,pr,vpd (default all)")
    g.add_argument("--max-dekads", type=int, default=0,
                   help="use only the first N sequence steps (0 = all)")
    g.add_argument("--yield-shift", default="BR=-1",
                   help="per-AOI harvest-year label correction (default BR=-1)")
    g.add_argument("--share", default=DEFAULT_SHARE)
    g.add_argument("--era5-root"), g.add_argument("--dcpp-root")
    g.add_argument("--targets-root")

    g = p.add_argument_group("split")
    g.add_argument("--split", choices=["loyo", "loao", "loao-last"], default="loyo")
    g.add_argument("--last-n", type=int, default=1,
                   help="loao-last: forecast each AOI's last N harvest years, one "
                        "fold each, training on years before that harvest")
    g.add_argument("--year-blocks", type=int, default=4,
                   help="loao: years are also held out, in this many blocks")
    g.add_argument("--no-detrend", dest="detrend", action="store_false")

    g = p.add_argument_group("model")
    g.add_argument("--arch", choices=["gru", "ridge", "tabpfn"], default="gru")
    g.add_argument("--tabular-rows", type=int, default=60_000,
                   help="ridge: AOI-balanced rows drawn per fit")
    g.add_argument("--input-norm", choices=["anom", "raw", "both"], default="anom")
    g.add_argument("--hidden", type=int, default=32)
    g.add_argument("--emb-dim", type=int, default=4)
    g.add_argument("--emb-drop", type=float, default=0.2)
    g.add_argument("--dropout", type=float, default=0.2)
    g.add_argument("--lr", type=float, default=2e-3)
    g.add_argument("--wd", type=float, default=1e-3)
    g.add_argument("--batch", type=int, default=256)
    g.add_argument("--epochs", type=int, default=60)
    g.add_argument("--patience", type=int, default=8)
    g.add_argument("--samples-per-epoch", type=int, default=20000,
                   help="rows drawn (AOI-balanced, with replacement) per epoch")
    g.add_argument("--val-frac", type=float, default=0.15,
                   help="share of training YEARS held out for early stopping")
    g.add_argument("--n-seeds", type=int, default=3,
                   help="networks averaged per fold")
    g.add_argument("--no-balance", dest="balance", action="store_false")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--device", default="cpu", help="cpu | cuda | mps")

    g = p.add_argument_group("output")
    g.add_argument("--out-dir", default=None)
    g.add_argument("--tag", default=None)
    g.add_argument("--go", action="store_true")
    a = p.parse_args(argv)

    kind, member = parse_source(a.source)
    if a.forecast_year is None:
        a.forecast_year = 0 if kind == "era5" else 1
    a.aoi_list = [x.strip() for x in a.aois.split(",") if x.strip()]
    if a.split.startswith("loao") and len(a.aoi_list) < 2:
        raise SystemExit(f"--split {a.split} needs at least two AOIs")
    years = parse_years(a.years)
    yshift = {}
    for tok in filter(None, (x.strip() for x in a.yield_shift.split(","))):
        k, _, v = tok.partition("=")
        if k.strip() in a.aoi_list:
            yshift[k.strip()] = int(v)

    roots = Roots.resolve(a.share, a.era5_root, a.dcpp_root, a.targets_root)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = "_".join(filter(None, [
        "seq", a.source.replace(":", "-"),
        lead_tag(a.forecast_year, a.slice_policy).rstrip("_") or "fy0",
        a.split + (f"{a.last_n}" if a.split == "loao-last" and a.last_n > 1 else ""),
        a.arch, a.input_norm,
        "-".join(a.aoi_list) if len(a.aoi_list) <= 4 else f"{len(a.aoi_list)}aois",
        a.tag, stamp]))
    out_root = Path(a.out_dir) if a.out_dir else roots.share / "experiments"
    run_dir = out_root / run_id

    print("=" * 78)
    print("cross-region sequence experiment")
    print("=" * 78)
    print(f"  AOIs     : {', '.join(a.aoi_list)}")
    print(f"  source   : {a.source}  forecast year {a.forecast_year}"
          + (f"  {a.slice_policy}" if kind == "dcpp" else ""))
    print(f"  input    : dekads from sowing, {a.input_norm} normalisation"
          f"{', channels ' + a.channels if a.channels else ''}")
    print(f"  split    : {a.split}"
          + (f" (held-out AOI x {a.year_blocks} year blocks, unknown-region "
             f"embedding)" if a.split == "loao" else "")
          + (f" (each AOI's last {a.last_n} harvest year(s), trained on the other "
             f"AOIs' years before it)" if a.split == "loao-last" else ""))
    if a.arch == "gru":
        print(f"  model    : GRU {a.hidden} + AOI embedding {a.emb_dim} "
              f"(dropout {a.emb_drop}), {a.n_seeds} seed(s)/fold, "
              f"{'AOI-balanced' if a.balance else 'unbalanced'}")
    else:
        print(f"  model    : {a.arch} on flattened dekads, no AOI information, "
              f"{'AOI-balanced' if a.balance else 'unbalanced'} resampling")
    print(f"  years    : harvest {years[0]}-{years[-1]}")
    print(f"  out      : {run_dir}")
    if not a.go:
        print("\nPlan only. Re-run with --go.")
        return 0

    print("\nassembling:")
    df, feats, infos = build(roots, a.aoi_list, a.source, a.crop, a.forecast_year,
                             "dekads", years, (), slice_policy=a.slice_policy,
                             yield_shift=yshift)
    if a.channels:
        want = {c.strip() for c in a.channels.split(",")}
        feats = [f for f in feats if DEKAD_COL.match(f).group("base") in want]
    if a.max_dekads:
        feats = [f for f in feats if int(DEKAD_COL.match(f).group("k")) < a.max_dekads]
    df = df.reset_index(drop=True)
    X, M, chans, steps = to_tensor(df, feats)
    aoi_idx = df["aoi"].map({k: i for i, k in enumerate(a.aoi_list)}).to_numpy()
    print(f"  tensor: {X.shape[0]:,} sequences x {X.shape[1]} dekads x "
          f"{X.shape[2]} channels ({', '.join(chans)}); "
          f"median length {int(np.median(M.sum(1)))} dekads")

    run_dir.mkdir(parents=True, exist_ok=True)
    folds = make_folds(df, a.split, a.year_blocks, a.seed, a.last_n)
    print(f"\n{len(folds)} fold(s)")
    preds, fold_rows, variants = [], [], []
    t0 = time.time()
    for i, (held_aois, held_years, year_max) in enumerate(folds, 1):
        te, lab, sigma_z, info = run_fold(df, X, M, aoi_idx, held_aois, held_years,
                                          a, a.device, year_max)
        if te.empty:
            continue
        fp = finish_fold(te, lab, sigma_z)
        variants = fp.attrs["variants"]
        fp = fp.assign(fold=i, held_aoi=held_aois[0] if held_aois else "")
        preds.append(fp)
        m = metrics(fp, variants)
        fold_rows.append({"fold": i, "held_aoi": held_aois[0] if held_aois else "",
                          "held_years": ",".join(map(str, held_years)),
                          "sigma_z": sigma_z,
                          "epochs": float(np.mean([x["epochs"] for x in info])),
                          **m})
        print(f"  [{i}/{len(folds)}] {held_aois[0] if held_aois else 'all'} "
              f"{held_years[0]}{'..' + str(held_years[-1]) if len(held_years) > 1 else ''}"
              f": n={m['n']:>5}  r2_anom={m['r2_anom']:+.3f}  rpss={m['rpss']:+.3f}"
              f"  sigma_z={sigma_z:.2f}  ep={fold_rows[-1]['epochs']:.0f}"
              f"  ({(time.time() - t0) / 60:.1f} min)", flush=True)

    P = pd.concat(preds, ignore_index=True)
    overall = [{"aoi": "ALL", **metrics(P, variants)}]
    for aoi, d in P.groupby("aoi"):
        overall.append({"aoi": aoi, **metrics(d, variants)})
    O = pd.DataFrame(overall)
    P.to_csv(run_dir / "predictions.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(run_dir / "metrics_by_fold.csv", index=False)
    O.to_csv(run_dir / "metrics_overall.csv", index=False)
    rel = [reliability_table(P).assign(variant="best")]
    rel += [reliability_table(P, v).assign(variant=v.rstrip("_")) for v in variants]
    pd.concat(rel).to_csv(run_dir / "reliability.csv", index=False)
    meta = {"run_id": run_id, "created": stamp, "argv": sys.argv[1:],
            **{k: v for k, v in vars(a).items() if k != "aoi_list"},
            "aois": a.aoi_list, "channels": chans, "steps": steps,
            "n_sequences": int(len(df)), "sources": infos,
            "overall": O.to_dict("records")}
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str))

    cols = [c for c in ["aoi", "n", "n_units", "r2_anom", "r_anom", "skill",
                        "rpss", "bss_below", "auc_below", "crpss",
                        "raw_rpss", "dressed_rpss", "spread_skill"] if c in O]
    print("\n" + O[cols].to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    print(f"\nwrote {len(list(run_dir.glob('*')))} file(s) to {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
