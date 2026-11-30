#!/usr/bin/env python
"""
Multi-year-mean verification: does DCPP get the next W years right *on average*,
even where it cannot pick the individual bad year?

For each initialisation s (1 Nov of year s), the FY1..FYW arms forecast harvest
years s+1 .. s+W from the SAME start date (fy1 newest-run, fy2 fixed-init,
fy3 newest-run -- the suite's ARMS table; all read initialisation s for the main
season of H = s + F). Averaging over those leads gives one W-year-mean forecast
per (unit, s), which is how decadal skill is normally verified.

Two parts, both from finished products only (nothing is re-run):

  climate   {share}/comparisons/{AOI}/dcpp_era5_pairs_{tag}_*.csv.gz (ENSMEAN rows)
            W-year-mean DCPP feature vs W-year-mean ERA5 feature, per AOI x feature.
            r_raw  : each unit's mean over windows removed (keeps the trend --
                     the forced signal counts, as in standard decadal verification)
            r_detr : each unit's linear trend over s removed (initialised, non-trend
                     signal only)
            baseline: persistence = ERA5 mean of the W years up to and including s
                     (what you already know on the issue date).

  yield     {share}/experiments/{suite}/  predictions.csv of the {model}/{target}/{cov}
            arms (via the suite ledger). Anomalies are y - y_clim (training-only
            trend), as in r_anom.
            dcpp   : mean of fy1(s+1), fy2(s+2), fy3(s+3) predicted anomalies
            era5   : mean of the ERA5-model predicted anomalies over the same years
            persist: mean OBSERVED anomaly over s-W+1 .. s (known at issue)
            obs    : mean observed anomaly over s+1 .. s+W

All three predictors are scored on the SAME (unit, s) windows. CIs are a moving-
block bootstrap over initialisation years (block = W), because overlapping
windows share years: 16 windows of length 3 hold only ~5-6 independent ones.

    python python/multiyear_skill.py --share $S
    python python/multiyear_skill.py --share $S --window 3 --n-boot 2000

Writes {suite}/_suite/collected/multiyear/{multiyear_climate,multiyear_yield}.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_dcpp_era5 import _resolve_share  # noqa: E402
from feature_vs_yield_skill import _r_from, _span, local_run_dir, pairs_tag  # noqa: E402
from run_experiment_suite import ARMS  # noqa: E402
from yield_features import DEFAULT_SHARE  # noqa: E402

KEY = ["adm2_id", "s"]


# ================================ statistics ================================

def _suff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.array([len(a), a.sum(), b.sum(), (a * a).sum(), (b * b).sum(), (a * b).sum()])


def score(df: pd.DataFrame, pred: str, obs: str, n_boot: int, block: int,
          rng: np.random.Generator) -> dict:
    """Pooled r over (unit, s) rows, with a moving-block bootstrap over s."""
    d = df[[pred, obs, "s"]].dropna()
    if d.empty:
        return {"r": np.nan, "lo": np.nan, "hi": np.nan, "n_windows": 0}
    ss = np.array(sorted(d.s.unique()))
    per_s = np.stack([_suff(g[pred].to_numpy(float), g[obs].to_numpy(float))
                      for _, g in d.groupby("s")])            # (n_s, 6), ordered by s
    r = float(_r_from(per_s.sum(0)))
    n = len(ss)
    if n_boot and n > block:
        nb = int(np.ceil(n / block))
        starts = rng.integers(0, n - block + 1, size=(n_boot, nb))
        idx = (starts[..., None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
        reps = _r_from(per_s[idx].sum(1))
        lo, hi = np.nanpercentile(reps, [2.5, 97.5])
    else:
        lo = hi = np.nan
    return {"r": r, "lo": float(lo), "hi": float(hi), "n_windows": n}


def remove_unit_mean(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        out[c] = out[c] - out.groupby("adm2_id")[c].transform("mean")
    return out


def remove_unit_trend(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Each unit's least-squares line in s removed from each column."""
    out = df.copy()
    for _, g in out.groupby("adm2_id"):
        x = g.s.to_numpy(float)
        if len(x) < 3 or np.ptp(x) == 0:
            out.loc[g.index, cols] = np.nan
            continue
        X = np.c_[np.ones_like(x), x - x.mean()]
        for c in cols:
            y = g[c].to_numpy(float)
            beta = np.linalg.lstsq(X, y, rcond=None)[0]
            out.loc[g.index, c] = y - X @ beta
    return out


def windows(long: pd.DataFrame, val: str, offsets: list[int], name: str) -> pd.DataFrame:
    """Mean of `val` over harvest years s+o for o in offsets, complete windows only.

    `long` has adm2_id, harvest_year, val (+ optional extra key columns).
    Returns adm2_id, s, name.
    """
    parts = []
    for o in offsets:
        p = long[["adm2_id", "harvest_year", val]].copy()
        p["s"] = p["harvest_year"] - o
        parts.append(p[["adm2_id", "s", val]])
    w = pd.concat(parts, ignore_index=True)
    g = w.groupby(KEY)[val].agg(["mean", "count"]).reset_index()
    g = g[g["count"] == len(offsets)]
    return g.rename(columns={"mean": name})[KEY + [name]]


def lead_windows(by_lead: dict[int, pd.DataFrame], val: str, W: int, name: str) -> pd.DataFrame:
    """Mean over F=1..W of by_lead[F][val] at harvest year s+F (one initialisation)."""
    parts = []
    for F in range(1, W + 1):
        p = by_lead[F][["adm2_id", "harvest_year", val]].copy()
        p["s"] = p["harvest_year"] - F
        parts.append(p[["adm2_id", "s", val]])
    w = pd.concat(parts, ignore_index=True)
    g = w.groupby(KEY)[val].agg(["mean", "count"]).reset_index()
    g = g[g["count"] == W]
    return g.rename(columns={"mean": name})[KEY + [name]]


# ================================ inputs ================================

def lead_arms(W: int) -> dict[int, str]:
    arms = {ARMS[a]["fy"]: a for a in ARMS if ARMS[a]["fy"] > 0}
    missing = [F for F in range(1, W + 1) if F not in arms]
    if missing:
        raise SystemExit(f"--window {W} needs arms at leads {missing}; ARMS has {sorted(arms)}")
    return {F: arms[F] for F in range(1, W + 1)}


def load_pairs(comp_dir: Path, aoi: str, arm: str) -> pd.DataFrame:
    hits = sorted((comp_dir / aoi).glob(f"dcpp_era5_pairs_{pairs_tag(arm)}_*.csv.gz"))
    if not hits:
        raise FileNotFoundError(f"no {pairs_tag(arm)} pairs under {comp_dir / aoi}")
    p = max(hits, key=lambda h: _span(h)[1] - _span(h)[0])   # widest span
    d = pd.read_csv(p, dtype={"adm2_id": str})
    d = d[d.member == "ENSMEAN"]
    print(f"    {arm}: {p.name}  ({d.adm2_id.nunique()} units, "
          f"{d.harvest_year.min()}-{d.harvest_year.max()})")
    return d[["adm2_id", "harvest_year", "feature", "era5", "dcpp"]]


def load_preds(exp: Path, aoi: str, cfg: tuple[str, str, str], arm: str) -> pd.DataFrame | None:
    model, target, cov = cfg
    jp = exp / "_suite" / "jobs" / f"{aoi}__{cov}__{target}__{model}__{arm}.json"
    if not jp.exists():
        return None
    e = json.loads(jp.read_text())
    if e.get("status") != "ok":
        return None
    p = pd.read_csv(local_run_dir(e["run_dir"], exp) / "predictions.csv", dtype={"adm2_id": str})
    p["obs"] = p["y_true"] - p["y_clim"]
    p["pred"] = p["y_pred"] - p["y_clim"]
    return p[["adm2_id", "harvest_year", "obs", "pred"]]


# ================================ the two parts ================================

def climate_part(comp: Path, aoi: str, W: int, n_boot: int, rng) -> list[dict]:
    arms = lead_arms(W)
    by_lead = {F: load_pairs(comp, aoi, arm) for F, arm in arms.items()}
    era5_all = (pd.concat(by_lead.values())
                .drop_duplicates(["adm2_id", "harvest_year", "feature"]))
    rows = []
    for feat in sorted(set.intersection(*[set(d.feature) for d in by_lead.values()])):
        bl = {F: d[d.feature == feat] for F, d in by_lead.items()}
        e = era5_all[era5_all.feature == feat]
        df = (lead_windows(bl, "dcpp", W, "dcpp")
              .merge(windows(e, "era5", list(range(1, W + 1)), "era5"), on=KEY)
              .merge(windows(e, "era5", list(range(-W + 1, 1)), "persist"), on=KEY))
        if df.empty:
            continue
        for kind, f in (("raw", remove_unit_mean), ("detr", remove_unit_trend)):
            d2 = f(df, ["dcpp", "era5", "persist"])
            for pred in ("dcpp", "persist"):
                s = score(d2, pred, "era5", n_boot, W, rng)
                rows.append({"aoi": aoi, "feature": feat, "anomaly": kind, "predictor": pred,
                             **s, "n_units": int(df.adm2_id.nunique())})
    return rows


def yield_part(exp: Path, aoi: str, cfg, W: int, n_boot: int, rng) -> list[dict]:
    arms = lead_arms(W)
    preds = {F: load_preds(exp, aoi, cfg, arm) for F, arm in arms.items()}
    e5 = load_preds(exp, aoi, cfg, "era5")
    if e5 is None or any(v is None for v in preds.values()):
        print(f"    yield: skipped, needs era5 and fy1..fy{W} for {'/'.join(cfg)}")
        return []
    df = (lead_windows(preds, "pred", W, "dcpp")
          .merge(windows(e5, "pred", list(range(1, W + 1)), "era5"), on=KEY)
          .merge(windows(e5, "obs", list(range(1, W + 1)), "obs"), on=KEY)
          .merge(windows(e5, "obs", list(range(-W + 1, 1)), "persist"), on=KEY))
    rows = []
    for pred in ("era5", "dcpp", "persist"):
        s = score(df, pred, "obs", n_boot, W, rng)
        rows.append({"aoi": aoi, "predictor": pred, **s, "n_units": int(df.adm2_id.nunique())})
    return rows


# ================================== main ==================================

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--share", default=DEFAULT_SHARE)
    p.add_argument("--suite", default="agu2026")
    p.add_argument("--comparisons", help="default {share}/comparisons")
    p.add_argument("--aois", help="comma-separated; default: every AOI in the suite ledger")
    p.add_argument("--window", type=int, default=3, help="years averaged (needs arms fy1..fyW)")
    p.add_argument("--model", default="rf")
    p.add_argument("--target", default="anomaly")
    p.add_argument("--cov", default="clim")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip-climate", action="store_true")
    p.add_argument("--skip-yield", action="store_true")
    p.add_argument("--out", help="default {suite}/_suite/collected/multiyear")
    a = p.parse_args(argv)

    share = _resolve_share(a.share)
    exp = share / "experiments" / a.suite
    comp = Path(a.comparisons) if a.comparisons else share / "comparisons"
    out = Path(a.out) if a.out else exp / "_suite" / "collected" / "multiyear"
    out.mkdir(parents=True, exist_ok=True)
    aois = a.aois.split(",") if a.aois else \
        sorted({q.name.split("__")[0] for q in (exp / "_suite" / "jobs").glob("*.json")})
    rng = np.random.default_rng(a.seed)
    cfg = (a.model, a.target, a.cov)

    clim, yld = [], []
    for aoi in aois:
        print(f"[{aoi}]")
        if not a.skip_climate:
            try:
                clim += climate_part(comp, aoi, a.window, a.n_boot, rng)
            except FileNotFoundError as exc:
                print(f"    climate: skipped ({exc})")
        if not a.skip_yield:
            yld += yield_part(exp, aoi, cfg, a.window, a.n_boot, rng)

    if clim:
        c = pd.DataFrame(clim)
        c.to_csv(out / f"multiyear_climate_w{a.window}.csv", index=False)
        piv = c.pivot_table(index=["aoi", "feature"], columns=["anomaly", "predictor"], values="r")
        print("\nclimate: W-year-mean r vs ERA5\n" + piv.round(2).to_string())
    if yld:
        y = pd.DataFrame(yld)
        y.to_csv(out / f"multiyear_yield_w{a.window}_{'_'.join(cfg)}.csv", index=False)
        print("\nyield: W-year-mean r vs observed anomaly\n"
              + y.pivot(index="aoi", columns="predictor", values="r").round(2).to_string())
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())