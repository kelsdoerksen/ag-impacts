#!/usr/bin/env python
"""
Does DCPP's agreement with ERA5 on the climate features predict its yield skill?

Joins two finished products and writes neither from scratch:

    compare_dcpp_era5.py   {share}/comparisons/{AOI}/dcpp_era5_pairs_{tag}.csv.gz
                           ERA5 vs DCPP feature values per (unit, harvest year)
    run_experiment_suite   {share}/experiments/{suite}/   (--collect already run)
                           ERA5 and DCPP yield predictions per arm

For each AOI x lead it reports

    feature agreement   r_anom and r_anom_detr per feature (compare_dcpp_era5.metrics,
                        ensemble mean). Detrended is the one that matters: the
                        yield experiment detrends its target, so agreement that
                        is only a shared warming trend cannot become yield skill.
    weighted agreement  the six r_anom_detr values weighted by each feature's
                        importance in that AOI's ERA5 model -- agreement on the
                        weather the yield model actually uses.
    yield skill + CI    r_anom of the yield model per arm, with a YEAR-BLOCK
                        bootstrap 95% CI and a CI on (ERA5 - arm). Years, not
                        rows, are resampled: units in one year share its weather.
    expected            r_era5_yield x weighted agreement. If DCPP features were
                        ERA5 plus independent noise and the model roughly linear,
                        DCPP yield skill would be about this.

Each arm is paired with the comparison run that used the SAME slice policy
(the suite's ARMS table: fy1 newest-run, fy2 fixed-init, fy3 newest-run).

    python python/feature_vs_yield_skill.py --share $S
    python python/feature_vs_yield_skill.py --share $S --target z5 --cov ndvi
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_dcpp_era5 import _resolve_share, metrics  # noqa: E402
from run_experiment_suite import ARMS, MONTHS_TO_SOWING  # noqa: E402
from yield_features import DEFAULT_SHARE  # noqa: E402

DCPP_ARMS = [a for a in ARMS if ARMS[a]["fy"] > 0]


def pairs_tag(arm: str) -> str:
    a = ARMS[arm]
    return f"fy{a['fy']}{'n' if a['policy'] == 'newest-run' else ''}_season"


def local_run_dir(run_dir: str, exp_dir: Path) -> Path:
    """The ledger stores the path as seen by the machine that ran the job."""
    return exp_dir / Path(run_dir).name


# ============================== feature agreement ==============================

def feature_agreement(comp_dir: Path, aoi: str, arm: str, years: list[int]) -> pd.DataFrame:
    hits = sorted((comp_dir / aoi).glob(f"dcpp_era5_pairs_{pairs_tag(arm)}_*.csv.gz"))
    # Prefer the file whose span covers the scored years with the least excess.
    hits = [h for h in hits if _span(h)[0] <= min(years) and _span(h)[1] >= max(years)]
    if not hits:
        raise SystemExit(f"no {pairs_tag(arm)} pairs for {aoi} covering "
                         f"{min(years)}-{max(years)} under {comp_dir / aoi}")
    p = min(hits, key=lambda h: _span(h)[1] - _span(h)[0])
    d = pd.read_csv(p, dtype={"adm2_id": str})
    d = d[(d.member == "ENSMEAN") & d.harvest_year.isin(years)]
    rows = []
    for feat, g in d.groupby("feature"):
        m = metrics(g.reset_index(drop=True))
        rows.append({"aoi": aoi, "arm": arm, "feature": feat, "pairs_file": p.name,
                     **{k: m[k] for k in ("r_anom", "r_anom_detr", "r_time",
                                          "sd_ratio_anom", "n_units", "n_years")}})
    return pd.DataFrame(rows)


def _span(p: Path) -> tuple[int, int]:
    a, b = p.name.rsplit("_", 1)[1].split(".")[0].split("-")
    return int(a), int(b)


# ============================== yield skill + CI ==============================

def _suff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.array([len(a), a.sum(), b.sum(), (a * a).sum(), (b * b).sum(), (a * b).sum()])


def _r_from(s: np.ndarray) -> np.ndarray:
    """Pearson r from summed sufficient statistics; s has shape (..., 6)."""
    n, sa, sb, saa, sbb, sab = np.moveaxis(s, -1, 0)
    num = n * sab - sa * sb
    den = np.sqrt((n * saa - sa ** 2) * (n * sbb - sb ** 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def yield_skill(preds: dict[str, pd.DataFrame], n_boot: int, seed: int) -> pd.DataFrame:
    """r_anom per arm on the rows every arm shares, with year-block bootstrap CIs.

    Per-year sufficient statistics make each replicate a weighted sum, so 2,000
    replicates over BR's 90k rows cost the same as over HU's 360.
    """
    key = ["adm2_id", "harvest_year"]
    common = None
    for d in preds.values():
        k = pd.MultiIndex.from_frame(d[key])
        common = k if common is None else common.intersection(k)
    years = np.array(sorted(common.get_level_values("harvest_year").unique()))
    stats = {}
    for arm, d in preds.items():
        d = d[pd.MultiIndex.from_frame(d[key]).isin(common)]
        a = (d.y_true - d.y_clim).to_numpy(float)
        b = (d.y_pred - d.y_clim).to_numpy(float)
        yr = d.harvest_year.to_numpy()
        stats[arm] = np.stack([_suff(a[yr == y], b[yr == y]) for y in years])
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(years), np.full(len(years), 1 / len(years)), size=n_boot)
    boot = {arm: _r_from(w @ s) for arm, s in stats.items()}
    point = {arm: float(_r_from(s.sum(0))) for arm, s in stats.items()}
    rows = []
    for arm in preds:
        lo, hi = np.nanpercentile(boot[arm], [2.5, 97.5])
        row = {"arm": arm, "r_anom": point[arm], "ci_lo": lo, "ci_hi": hi,
               "n_rows": int(stats[arm][:, 0].sum()), "n_years": len(years)}
        if arm != "era5" and "era5" in preds:
            diff = boot["era5"] - boot[arm]
            row.update(drop=point["era5"] - point[arm],
                       drop_lo=np.nanpercentile(diff, 2.5),
                       drop_hi=np.nanpercentile(diff, 97.5),
                       p_drop_le_0=float(np.mean(diff <= 0)))
        rows.append(row)
    return pd.DataFrame(rows)


# ================================== figure ==================================

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def figure(J: pd.DataFrame, out: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    cmap = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])
    lim = 0.3
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    fig, axes = plt.subplots(1, len(DCPP_ARMS), figsize=(15, 5.2), sharex=True, sharey=True)
    xs = np.linspace(-0.2, 0.85, 200)
    ys = np.linspace(-0.4, 0.9, 200)
    X, Y = np.meshgrid(xs, ys)
    for ax, arm in zip(axes, DCPP_ARMS):
        d = J[J.arm == arm]
        ax.set_facecolor("white")
        ax.grid(color=GRID, lw=0.6, zorder=0)
        ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
        ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
        # Iso-lines of r_era5 x agreement: the skill a linear model would keep.
        # Only meaningful where both factors are positive.
        Z = np.where((X > 0) & (Y > 0), X * Y, np.nan)
        cs = ax.contour(X, Y, Z, levels=[0.05, 0.1, 0.2], colors=INK2,
                        linewidths=0.6, linestyles=":", zorder=1)
        ax.clabel(cs, fmt=lambda v: f"{v:.2f}", fontsize=8,
                  manual=[(0.06 / 0.85, 0.85), (0.12 / 0.85, 0.85), (0.24 / 0.85, 0.85)])
        ax.errorbar(d.r_era5_yield, d.agree_w_detr,
                    xerr=[d.r_era5_yield - d.era5_lo, d.era5_hi - d.r_era5_yield],
                    fmt="none", ecolor=AXIS, elinewidth=1, zorder=2)
        sc = ax.scatter(d.r_era5_yield, d.agree_w_detr, c=d.r_dcpp_yield.clip(-lim, lim),
                        cmap=cmap, norm=norm, s=110, edgecolors="white", linewidths=2,
                        zorder=3)
        ring = ax.scatter(d.r_era5_yield, d.agree_w_detr, s=150, facecolors="none",
                          edgecolors=INK2, linewidths=0.6, zorder=3)
        for _, r in d.iterrows():
            ax.annotate(r.aoi, (r.r_era5_yield, r.agree_w_detr), xytext=(7, 5),
                        textcoords="offset points", fontsize=9, color=INK, zorder=4)
        fy = ARMS[arm]["fy"]
        ax.set_title(f"FY{fy} ({ARMS[arm]['policy']})", color=INK, fontsize=12, loc="left")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.supxlabel("ERA5 yield skill, the ceiling  (r_anom, bars = 95% year-bootstrap CI)",
                  color=INK2, fontsize=11)
    fig.text(0.06, 0.005, "dotted lines: expected DCPP skill = ERA5 skill x agreement",
             color=INK2, fontsize=9)
    axes[0].set_ylabel("DCPP-ERA5 agreement, detrended,\nweighted by ERA5 feature importance")
    cb = fig.colorbar(sc, ax=axes, shrink=0.85, pad=0.015)
    cb.set_label("DCPP yield skill (r_anom)", color=INK2)
    cb.outline.set_visible(False)
    fig.suptitle(title, x=0.06, ha="left", fontsize=13, color=INK)
    for ext in ("png", "svg"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ================================== main ==================================

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--share", default=DEFAULT_SHARE)
    p.add_argument("--suite", default="agu2026")
    p.add_argument("--comparisons", help="default {share}/comparisons")
    p.add_argument("--target", default="anomaly")
    p.add_argument("--cov", default="clim")
    p.add_argument("--model", default="rf")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="default {suite}/_suite/collected")
    a = p.parse_args(argv)
    if a.target == "direction":
        raise SystemExit("direction is a classification target; r_anom is undefined for it")

    share = _resolve_share(a.share)
    exp = share / "experiments" / a.suite
    comp = Path(a.comparisons) if a.comparisons else share / "comparisons"
    out = Path(a.out) if a.out else exp / "_suite" / "collected"
    out.mkdir(parents=True, exist_ok=True)
    cfg = f"{a.model}_{a.target}_{a.cov}"

    ledger = exp / "_suite" / "jobs"
    aois = sorted({p.name.split("__")[0] for p in ledger.glob("*.json")})
    feats_all, skill_all, rows = [], [], []
    for aoi in aois:
        entries, preds = {}, {}
        for arm in ARMS:
            jp = ledger / f"{aoi}__{a.cov}__{a.target}__{a.model}__{arm}.json"
            if not jp.exists():
                continue
            e = json.loads(jp.read_text())
            if e.get("status") != "ok":
                continue
            rd = local_run_dir(e["run_dir"], exp)
            entries[arm] = rd
            preds[arm] = pd.read_csv(rd / "predictions.csv", dtype={"adm2_id": str})
        if "era5" not in preds or len(preds) < 2:
            print(f"  {aoi}: skipped, needs era5 and at least one DCPP arm ({cfg})")
            continue
        sk = yield_skill(preds, a.n_boot, a.seed)
        sk.insert(0, "aoi", aoi)
        skill_all.append(sk)
        years = sorted(int(y) for y in preds["era5"].harvest_year.unique())

        imp = pd.read_csv(entries["era5"] / "importances.csv").groupby("feature").importance.mean()
        e5 = sk.set_index("arm").loc["era5"]
        for arm in [x for x in DCPP_ARMS if x in preds]:
            fa = feature_agreement(comp, aoi, arm, years)
            feats_all.append(fa)
            fa = fa.set_index("feature")
            w = imp.reindex(fa.index).fillna(0)
            w = w / w.sum() if w.sum() > 0 else w
            s = sk.set_index("arm").loc[arm]
            fy = ARMS[arm]["fy"]
            rows.append({
                "aoi": aoi, "arm": arm, "lead": fy,
                "months_to_sowing": MONTHS_TO_SOWING.get(aoi, (np.nan,) * 3)[fy - 1],
                "r_era5_yield": e5.r_anom, "era5_lo": e5.ci_lo, "era5_hi": e5.ci_hi,
                "r_dcpp_yield": s.r_anom, "dcpp_lo": s.ci_lo, "dcpp_hi": s.ci_hi,
                "drop": s.drop, "drop_lo": s.drop_lo, "drop_hi": s.drop_hi,
                "agree_mean_raw": fa.r_anom.mean(), "agree_mean_detr": fa.r_anom_detr.mean(),
                "agree_w_raw": float((w * fa.r_anom).sum()),
                "agree_w_detr": float((w * fa.r_anom_detr).sum()),
                "top_feature": imp.idxmax(),
                "top_feature_agree_detr": fa.r_anom_detr.get(imp.idxmax(), np.nan),
                "n_years": int(s.n_years),
            })
            rows[-1]["expected"] = rows[-1]["r_era5_yield"] * rows[-1]["agree_w_detr"]
        print(f"  {aoi}: era5 {e5.r_anom:+.2f} [{e5.ci_lo:+.2f},{e5.ci_hi:+.2f}]  " +
              "  ".join(f"{r.arm} {r.r_anom:+.2f}" for r in sk.itertuples() if r.arm != "era5"))

    F = pd.concat(feats_all, ignore_index=True)
    K = pd.concat(skill_all, ignore_index=True)
    J = pd.DataFrame(rows)
    F.to_csv(out / "feature_agreement_detrended.csv", index=False)
    K.to_csv(out / f"yield_skill_bootstrap_{cfg}.csv", index=False)
    J.to_csv(out / f"feature_vs_yield_{cfg}.csv", index=False)
    figure(J, out / f"feature_vs_yield_{cfg}",
           f"DCPP yield skill vs ERA5 ceiling and feature agreement  "
           f"({a.model}, {a.target}, {a.cov})")

    sig = K[(K.arm != "era5") & (K.drop_lo > 0)]
    print(f"\nERA5 -> DCPP drop significant (95% CI excludes 0) in "
          f"{len(sig)} of {len(K[K.arm != 'era5'])} AOI x lead cases")
    for c in ("agree_mean_raw", "agree_w_detr", "expected"):
        print(f"  corr({c}, DCPP yield r_anom) = {np.corrcoef(J[c], J.r_dcpp_yield)[0, 1]:+.2f}")
    print(f"\nwrote feature_agreement_detrended.csv, yield_skill_bootstrap_{cfg}.csv, "
          f"feature_vs_yield_{cfg}.csv/.png/.svg to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
