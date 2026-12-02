#!/usr/bin/env python
"""
Figures and tables for the v2 experiments (AGU 2026).

Reads the v2 suite ledger and per-run predictions, plus the cross-region
sequence runs, and writes slide-ready PNGs and the tables behind them.

    python python/agu_v2_figures.py --share /Volumes/CRL_storage/personal_folders/kdoerksen

Every number is recomputed here from predictions on rows MATCHED across the
arms being compared (same units, same years), so a lead comparison is never
partly a comparison of years. Error bars are 90% intervals from a bootstrap
over HARVEST YEARS: units within a year share its weather, so years -- not
unit-years -- are the independent samples.

    fig1_skill_heatmap      r2_anom and RPSS, AOI x arm (ridge, anomaly_p)
    fig2_lead_decay         r2_anom by arm with 90% CI, one panel per AOI
    fig3_inputs_vs_outputs  ensemble-mean inputs (fyN) vs member outputs (fyNm)
    fig4_member_spread      raw member-count vs dressed RPSS, spread/skill
    fig5_tabpfn_vs_ridge    r2_anom, TabPFN against ridge, per AOI x arm
    fig6_mean3_vs_annual    3-year-mean vs annual r2_anom, ERA5 and FY1
    fig7_reliability        P(below normal) reliability, pooled over AOIs
    fig8_global_model       global model never trained on the AOI vs the
                            AOI's own leave-one-year-out ridge, same rows
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from probabilistic import TERCILE_CLASSES, onehot, rps  # noqa: E402

# ------------------------------------------------------------------ style
# Reference palette (dataviz skill), validated all-pairs for 3 slots.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
DIVERGING = LinearSegmentedColormap.from_list(
    "skill", ["#b81f20", "#ec4647", "#f6b3b3", "#efefef", "#9dc8f7", "#338ced", "#1757ac"])
ARM_LABEL = {"era5": "ERA5", "fy1": "FY1", "fy2": "FY2", "fy3": "FY3",
             "fy1m": "FY1 members", "fy2m": "FY2 members", "fy3m": "FY3 members"}
plt.rcParams.update({
    "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 100,
    "savefig.dpi": 300, "savefig.bbox": "tight", "legend.frameon": False,
    "figure.facecolor": "white", "axes.facecolor": "white"})

N_BOOT = 1000
RNG = np.random.default_rng(0)


# ------------------------------------------------------------------ data
def ledger(share: Path) -> pd.DataFrame:
    out = share / "experiments" / "v2"
    rows = []
    for f in glob.glob(str(out / "_suite" / "jobs" / "*.json")):
        e = json.load(open(f))
        if e.get("status") != "ok":
            continue
        rd = Path(e["run_dir"])
        if not rd.exists():
            rd = out / rd.name
        if (rd / "predictions.csv").exists():
            rows.append({**{k: e[k] for k in ("aoi", "arm", "cov", "target", "model")},
                         "run_dir": rd})
    return pd.DataFrame(rows)


def row_stats(pred: pd.DataFrame) -> pd.DataFrame:
    """Per-row pieces every metric is a sum of: SSE, SSE_clim, RPS, RPS_clim."""
    out = pred[["adm2_id", "harvest_year"]].copy()
    if "y_pred" in pred:
        out["sse"] = (pred["y_true"] - pred["y_pred"]) ** 2
        out["ssc"] = (pred["y_true"] - pred["y_clim"]) ** 2
    if "p_below" in pred and "y_cat" in pred:
        ok = pred["y_cat"].notna().to_numpy()
        O = onehot(pred["y_cat"].fillna("near"))
        for pre in ("", "raw_", "dressed_", "q_"):
            cols = [f"{pre}p_{c}" for c in TERCILE_CLASSES]
            if all(c in pred for c in cols):
                r = rps(pred[cols].to_numpy(float), O)
                out[f"{pre}rps"] = np.where(ok, r, np.nan)
        out["rpsc"] = np.where(ok, rps(np.full((len(pred), 3), 1 / 3), O), np.nan)
    return out


def load_group(L: pd.DataFrame, aoi, target, model, arms) -> dict:
    """{arm: row_stats} restricted to rows every listed arm has."""
    got = {}
    for arm in arms:
        r = L[(L.aoi == aoi) & (L.target == target) & (L.model == model) & (L.arm == arm)]
        if r.empty:
            continue
        p = pd.read_csv(r.iloc[0].run_dir / "predictions.csv", dtype={"adm2_id": str})
        got[arm] = row_stats(p)
    if not got:
        return {}
    key = ["adm2_id", "harvest_year"]
    common = None
    for d in got.values():
        k = pd.MultiIndex.from_frame(d[key])
        common = k if common is None else common.intersection(k)
    return {a: d[pd.MultiIndex.from_frame(d[key]).isin(common)] for a, d in got.items()}


def metric_ci(d: pd.DataFrame, what: str) -> tuple[float, float, float]:
    """Point estimate and 90% year-bootstrap CI for r2_anom or an RPSS."""
    if what == "r2_anom":
        num, den = "sse", "ssc"
    else:
        num, den = what.replace("rpss", "rps"), "rpsc"
    if num not in d or d[num].isna().all():
        return (np.nan, np.nan, np.nan)
    y = d.groupby("harvest_year")[[num, den]].sum()
    a, b = y[num].to_numpy(), y[den].to_numpy()
    point = 1 - a.sum() / b.sum() if b.sum() else np.nan
    idx = RNG.integers(0, len(y), (N_BOOT, len(y)))
    boot = 1 - a[idx].sum(1) / b[idx].sum(1)
    lo, hi = np.nanpercentile(boot, [5, 95])
    return float(point), float(lo), float(hi)


TARGET_ANOM = ("Target: detrended yield anomaly (each district's yield minus its own "
               "linear trend, fit on training years).")
SPLIT = "One ridge model per AOI, leave-one-year-out, harvest 2003-2022."
ZERO = "0 = forecasting the trend; > 0 = better than the trend."
SUBTITLE = {
    "fig0_two_links": "x: DCPP FY1 ensemble mean vs ERA5, interannual correlation of season "
                      "EDD, precipitation and VPD (mean).  y: ridge R² of the detrended yield "
                      "anomaly with ERA5 weather (the perfect-forecast ceiling).",
    "fig1_skill_heatmap": f"{TARGET_ANOM} {SPLIT} {ZERO}",
    "fig2_lead_decay": f"{TARGET_ANOM} {SPLIT} Bars: 90% CI, bootstrap over years.",
    "fig3_inputs_vs_outputs": f"{TARGET_ANOM} Ridge per AOI, leave-one-year-out. {ZERO}",
    "fig4_member_spread": "Probability of each tercile (below / near / above the district's "
                          "own trend), from 10 per-member ridge models. RPSS: 0 = climatology "
                          "(1/3 each).",
    "fig5_tabpfn_vs_ridge": f"{TARGET_ANOM} Same folds for both models.",
    "fig6_mean3_vs_annual": "Targets: detrended anomaly of one season's yield vs of the mean "
                            "yield over 3 consecutive seasons. Ridge, leave-one-year-out "
                            "(3-yr: overlapping windows dropped from training).",
    "fig7_reliability": "Below-normal = below the district's lower tercile about its own "
                        "trend. Ridge on the detrended anomaly, pooled over AOIs.",
    "fig8_global_model": "Target: detrended yield anomaly, as a z-score per district. "
                         "Global models: inputs are 10-day climate anomalies from sowing; "
                         "trained only on OTHER AOIs and on years before the forecast year.",
}


def subtitle(fig, name):
    if name in SUBTITLE:
        import textwrap
        w = max(60, int(fig.get_figwidth() * 11))
        fig.text(0.01, -0.01, textwrap.fill(SUBTITLE[name], w), ha="left", va="top",
                 fontsize=10, color=INK2, transform=fig.transFigure)


def save(fig, out: Path, name: str):
    subtitle(fig, name)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png")
    fig.savefig(out / f"{name}.svg")
    plt.close(fig)
    print(f"  wrote {name}.png/.svg")


def aoi_order(T: pd.DataFrame) -> list[str]:
    """AOIs by ERA5 r2_anom, best first: the order the eye should read in."""
    e = T[(T.arm == "era5")].set_index("aoi")["r2_anom"]
    return list(e.sort_values(ascending=False).index)


# ------------------------------------------------------------------ figures
def fig_heatmap(T, out):
    arms = [a for a in ["era5", "fy1", "fy2", "fy3", "fy1m", "fy2m", "fy3m"] if a in set(T.arm)]
    order = aoi_order(T)
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.45 * len(order) + 2.2),
                             gridspec_kw={"wspace": 0.25})
    for ax, (col, title) in zip(axes, [("r2_anom", "Interannual R² (vs per-unit trend)"),
                                       ("rpss", "RPSS, tercile probabilities")]):
        M = T.pivot_table(index="aoi", columns="arm", values=col).reindex(index=order, columns=arms)
        im = ax.imshow(M.to_numpy(float), cmap=DIVERGING, vmin=-0.5, vmax=0.5, aspect="auto")
        ax.set_xticks(range(len(arms)), [ARM_LABEL[a].replace(" members", "") for a in arms])
        ax.xaxis.tick_top()
        ax.tick_params(axis="x", length=0)
        if len(arms) > 4:
            for x0, lab in ((2, "ensemble mean"), (5, "per member")):
                ax.text(x0, len(order) - 0.35, lab, ha="center", va="top",
                        fontsize=10, color=INK2)
        ax.set_yticks(range(len(order)), order)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        for i in range(len(order)):
            for j in range(len(arms)):
                v = M.iat[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=10,
                            color="white" if abs(v) > 0.3 else INK)
        ax.set_title(title, loc="left", pad=28)
        ax.axvline(0.5, color="white", lw=3)
        if len(arms) > 4:
            ax.axvline(3.5, color="white", lw=3)
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
    cb.set_label("skill (0 = per-unit climatology)")
    fig.suptitle("Skill predicting detrended maize yield anomalies: observed weather (ERA5) "
                 "vs EC-Earth3 decadal hindcasts",
                 x=0.06, ha="left", y=1.02, fontsize=14)
    save(fig, out, "fig1_skill_heatmap")


def fig_lead_decay(C, out):
    arms = [a for a in ["era5", "fy1", "fy2", "fy3"] if a in set(C.arm)]
    order = aoi_order(C)
    n = len(order)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.3 * cols, 2.6 * rows), sharey=True)
    for ax, aoi in zip(np.ravel(axes), order):
        d = C[C.aoi == aoi].set_index("arm").reindex(arms)
        x = np.arange(len(arms))
        ax.axhline(0, color=INK2, lw=1)
        ax.errorbar(x, d.r2_anom, yerr=[d.r2_anom - d.lo, d.hi - d.r2_anom], fmt="o",
                    ms=8, color=BLUE, ecolor=BLUE, elinewidth=2, capsize=0)
        ax.set_xticks(x, [ARM_LABEL[a] for a in arms])
        ax.set_title(aoi, loc="left")
    for ax in np.ravel(axes)[n:]:
        ax.set_visible(False)
    for ax in np.ravel(axes)[::cols]:
        ax.set_ylabel("R² anomaly")
    fig.suptitle("Skill by lead, 90% CI over years (ridge)", x=0.02, ha="left", y=1.01)
    fig.tight_layout()
    save(fig, out, "fig2_lead_decay")


def fig_inputs_outputs(T, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    marks = {1: ("o", BLUE), 2: ("s", ORANGE), 3: ("^", AQUA)}
    for ax, col, lab in [(axes[0], "r2_anom", "R² anomaly"), (axes[1], "rpss", "RPSS")]:
        lim = [np.inf, -np.inf]
        for F, (m, c) in marks.items():
            a = T[T.arm == f"fy{F}"].set_index("aoi")[col]
            b = T[T.arm == f"fy{F}m"].set_index("aoi")[col]
            j = pd.concat([a, b], axis=1, keys=["ens", "mem"]).dropna()
            if j.empty:
                continue
            ax.scatter(j.ens, j.mem, marker=m, s=60, color=c, edgecolor="white",
                       linewidth=1.5, label=f"FY{F}", zorder=3)
            lim = [min(lim[0], j.min().min()), max(lim[1], j.max().max())]
        pad = 0.02 + 0.05 * (lim[1] - lim[0])
        lo, hi = lim[0] - pad, lim[1] + pad
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls="--", zorder=1)
        ax.set_xlim(lo, hi), ax.set_ylim(lo, hi)
        ax.set_xlabel(f"{lab}: model on ensemble-mean features")
        ax.set_ylabel(f"{lab}: mean of 10 per-member models")
        ax.set_title(lab, loc="left")
    axes[0].legend(loc="upper left")
    fig.suptitle("Average the inputs or average the outputs? (one point per AOI; "
                 "above the line = members better)", x=0.02, ha="left", y=1.02)
    fig.tight_layout()
    save(fig, out, "fig3_inputs_vs_outputs")


def fig_member_spread(T, out):
    d = T[T.arm == "fy1m"].set_index("aoi").reindex(aoi_order(T)).dropna(subset=["raw_rpss"])
    if d.empty:
        return
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 0.45 * len(d) + 1.8),
                                  gridspec_kw={"width_ratios": [2, 1]}, sharey=True)
    y = np.arange(len(d))
    ax.axvline(0, color=INK2, lw=1)
    ax.hlines(y, d.raw_rpss, d.dressed_rpss, color=GRID, lw=3, zorder=1)
    ax.scatter(d.raw_rpss, y, marker="o", s=60, color=ORANGE, label="raw: count 10 members", zorder=3)
    ax.scatter(d.dressed_rpss, y, marker="D", s=50, color=BLUE, label="dressed: + model error", zorder=3)
    ax.set_yticks(y, d.index)
    ax.invert_yaxis()
    ax.set_xlabel("RPSS (FY1, per-member ridge)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.06), ncol=2)
    ax.set_title("Tercile probabilities from the member spread", loc="left", pad=30)
    ax2.barh(y, d.spread_skill, color=BLUE, height=0.6)
    ax2.axvline(1, color=INK2, lw=1, ls="--")
    ax2.set_xlabel("spread / error  (1 = consistent)")
    ax2.set_title("Member spread vs actual error", loc="left", pad=30)
    for yy, v in zip(y, d.spread_skill):
        ax2.text(v + 0.02, yy, f"{v:.2f}", va="center", fontsize=10, color=INK2)
    fig.tight_layout()
    save(fig, out, "fig4_member_spread")


def fig_tabpfn_ridge(R, P, out):
    j = R.merge(P, on=["aoi", "arm"], suffixes=("_ridge", "_tabpfn")).dropna(
        subset=["r2_anom_ridge", "r2_anom_tabpfn"])
    if j.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 6))
    for name, sel, m, c in [("ERA5", j.arm == "era5", "o", BLUE),
                            ("DCPP (all leads, ens + members)", j.arm != "era5", "s", ORANGE)]:
        ax.scatter(j[sel].r2_anom_ridge, j[sel].r2_anom_tabpfn, marker=m, s=55, color=c,
                   edgecolor="white", linewidth=1.2, label=name, zorder=3)
    for _, r in j[j.arm == "era5"].iterrows():
        ax.annotate(r.aoi, (r.r2_anom_ridge, r.r2_anom_tabpfn), xytext=(5, 3),
                    textcoords="offset points", fontsize=10, color=INK2)
    lo = min(j.r2_anom_ridge.min(), j.r2_anom_tabpfn.min()) - 0.05
    hi = max(j.r2_anom_ridge.max(), j.r2_anom_tabpfn.max()) + 0.05
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls="--")
    ax.axhline(0, color=GRID), ax.axvline(0, color=GRID)
    ax.set_xlim(lo, hi), ax.set_ylim(lo, hi)
    ax.set_xlabel("ridge R² anomaly"), ax.set_ylabel("TabPFN R² anomaly")
    ax.set_title("TabPFN vs ridge (above the line = TabPFN better)", loc="left")
    ax.legend(loc="upper left")
    save(fig, out, "fig5_tabpfn_vs_ridge")


def fig_mean3(A, W, out):
    rows = []
    for arm in ("era5", "fy1"):
        a = A[A.arm == arm].set_index("aoi").r2_anom
        w = W[W.arm == arm].set_index("aoi").r2_anom
        rows.append(pd.DataFrame({"annual": a, "mean3": w, "arm": arm}).dropna())
    d = pd.concat(rows)
    if d.empty:
        return
    order = [x for x in aoi_order(A) if x in set(d.index)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.45 * len(order) + 1.8), sharey=True)
    for ax, arm in zip(axes, ("era5", "fy1")):
        s = d[d.arm == arm].reindex(order)
        y = np.arange(len(order))
        ax.axvline(0, color=INK2, lw=1)
        ax.hlines(y, s.annual, s.mean3, color=GRID, lw=3)
        ax.scatter(s.annual, y, marker="o", s=55, color=BLUE, label="single season", zorder=3)
        ax.scatter(s.mean3, y, marker="D", s=50, color=ORANGE, label="3-year mean", zorder=3)
        ax.set_yticks(y, order)
        ax.set_title(ARM_LABEL[arm], loc="left")
        ax.set_xlabel("R² anomaly")
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower left")
    fig.suptitle("Does averaging over 3 years recover decadal skill?", x=0.02, ha="left", y=1.02)
    fig.tight_layout()
    save(fig, out, "fig6_mean3_vs_annual")


def fig_reliability(L, out, aois):
    series = [("ERA5 (dressed)", "era5", "p_below", "o", BLUE),
              ("FY1 ens-mean (dressed)", "fy1", "p_below", "s", ORANGE),
              ("FY1 members, raw count", "fy1m", "raw_p_below", "^", AQUA)]
    fig, (ax, axh) = plt.subplots(2, 1, figsize=(6, 7), height_ratios=[3, 1], sharex=True)
    bins = np.linspace(0, 1, 11)
    for name, arm, col, m, c in series:
        ps, os_ = [], []
        for aoi in aois:
            r = L[(L.aoi == aoi) & (L.target == "anomaly_p") & (L.model == "ridge") & (L.arm == arm)]
            if r.empty:
                continue
            p = pd.read_csv(r.iloc[0].run_dir / "predictions.csv", usecols=lambda c_: c_ in (col, "y_cat"))
            if col not in p:
                continue
            p = p.dropna()
            ps.append(p[col].to_numpy()), os_.append((p.y_cat == "below").to_numpy())
        if not ps:
            continue
        p, o = np.concatenate(ps), np.concatenate(os_)
        k = np.clip(np.digitize(p, bins) - 1, 0, 9)
        xs, ys, ns = [], [], []
        for b in range(10):
            sel = k == b
            if sel.sum() >= 30:
                xs.append(p[sel].mean()), ys.append(o[sel].mean()), ns.append(sel.sum())
        ax.plot(xs, ys, marker=m, ms=8, lw=2, color=c, label=name)
        axh.hist(p, bins=bins, histtype="step", lw=2, color=c, density=True)
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--")
    ax.axhline(1 / 3, color=GRID, lw=1)
    ax.set_ylabel("observed frequency of below-normal")
    ax.set_title("Reliability: P(below-normal), pooled over AOIs", loc="left")
    ax.legend(loc="upper left")
    axh.set_xlabel("forecast probability of below-normal")
    axh.set_ylabel("density")
    fig.tight_layout()
    save(fig, out, "fig7_reliability")


def fig_global(share, L, out):
    """Global model (never trained on the AOI) vs the AOI's own LOYO ridge."""
    runs = sorted(d for d in glob.glob(str(share / "experiments" / "seq_era5_*loao-last*"))
                  if (Path(d) / "metrics_overall.csv").exists())     # finished only
    if not runs:
        return None
    rows = []
    for rd in runs:
        meta = json.load(open(Path(rd) / "run_meta.json"))
        arch = meta.get("arch", "gru")
        g = pd.read_csv(Path(rd) / "predictions.csv", dtype={"adm2_id": str})
        for aoi, ga in g.groupby("aoi"):
            r = L[(L.aoi == aoi) & (L.target == "anomaly_p") & (L.model == "ridge") & (L.arm == "era5")]
            if r.empty:
                continue
            own = pd.read_csv(r.iloc[0].run_dir / "predictions.csv", dtype={"adm2_id": str})
            m = ga.merge(own, on=["adm2_id", "harvest_year"], suffixes=("_g", "_o"))
            if len(m) < 5:
                continue
            for who, yp, yc, yt in (("global", "y_pred_g", "y_clim_g", "y_true_g"),
                                    ("own", "y_pred_o", "y_clim_o", "y_true_o")):
                d = pd.DataFrame({"harvest_year": m.harvest_year,
                                  "sse": (m[yt] - m[yp]) ** 2, "ssc": (m[yt] - m[yc]) ** 2})
                pt, lo, hi = metric_ci(d, "r2_anom")
                rows.append({"aoi": aoi, "arch": arch if who == "global" else "own-AOI ridge",
                             "who": who, "r2_anom": pt, "lo": lo, "hi": hi, "n": len(m),
                             "years": ",".join(map(str, sorted(m.harvest_year.unique())))})
    G = pd.DataFrame(rows).drop_duplicates(["aoi", "arch"])
    if G.empty:
        return None
    archs = [a for a in ["gru", "ridge", "tabpfn"] if a in set(G.arch)]
    series = [("own-AOI ridge", "own-AOI ridge (trained on this AOI, LOYO)", "D", ORANGE)] + \
        [(a, f"global {a.upper() if a != 'tabpfn' else 'TabPFN'} (AOI never seen)", mk, c)
         for a, mk, c in zip(archs, ["o", "s", "^"], [BLUE, AQUA, INK2])][:2]
    order = (G[G.who == "own"].set_index("aoi").r2_anom.sort_values(ascending=False).index)
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(order) + 1.8))
    y = np.arange(len(order))
    off = np.linspace(-0.22, 0.22, len(series))
    ax.axvline(0, color=INK2, lw=1)
    for (key, lab, mk, c), o in zip(series, off):
        s = G[G.arch == key].set_index("aoi").reindex(order)
        ax.errorbar(s.r2_anom, y + o, xerr=[s.r2_anom - s.lo, s.hi - s.r2_anom], fmt=mk,
                    ms=7, color=c, elinewidth=1.5, label=lab)
    ax.set_yticks(y, order)
    ax.invert_yaxis()
    ax.set_xlabel("R² anomaly on each AOI's last 3 years with full coverage")
    ax.set_xlim(max(ax.get_xlim()[0], -0.6), ax.get_xlim()[1])
    ax.set_title("Transfer: a model that never saw the AOI vs one trained on it",
                 loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.1), fontsize=10, ncol=1)
    save(fig, out, "fig8_global_model")
    return G


def fig_two_links(share, R, out):
    """Forecast fidelity (DCPP vs ERA5 weather) against yield sensitivity (ERA5 R²)."""
    rows = []
    for aoi in sorted(set(R.aoi)):
        f = sorted(glob.glob(str(share / "comparisons" / aoi / "dcpp_era5_corr_fy1n_season_*.csv")))
        if not f:
            continue
        d = pd.read_csv(f[-1])
        d = d[d.member.astype(str) == "ENSMEAN"].set_index("feature")
        drivers = [x for x in ("edd", "pr", "vpd") if x in d.index]
        e = R[(R.aoi == aoi) & (R.arm == "era5")]
        if e.empty or not drivers:
            continue
        rows.append({"aoi": aoi, "fidelity": float(d.loc[drivers, "r_anom"].mean()),
                     "era5_r2": float(e.r2_anom.iloc[0]),
                     "fy1_r2": float(R[(R.aoi == aoi) & (R.arm == "fy1")].r2_anom.iloc[0])
                     if not R[(R.aoi == aoi) & (R.arm == "fy1")].empty else np.nan})
    T = pd.DataFrame(rows)
    if T.empty:
        return None
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.axhline(0, color=INK2, lw=1), ax.axvline(0, color=INK2, lw=1)
    ax.scatter(T.fidelity, T.era5_r2, s=90, color=BLUE, edgecolor="white", lw=1.5, zorder=3)
    # Nudge labels of near-coincident points apart (SN and ML sit together).
    placed = []
    for _, r in T.sort_values("fidelity").iterrows():
        dy = 4
        for (fx, fy) in placed:
            if abs(fx - r.fidelity) < 0.04 and abs(fy - r.era5_r2) < 0.03:
                dy -= 18
        placed.append((r.fidelity, r.era5_r2))
        ax.annotate(r.aoi, (r.fidelity, r.era5_r2), xytext=(7, dy),
                    textcoords="offset points", fontsize=12, color=INK)
    x0, x1 = min(-0.1, T.fidelity.min() - 0.05), max(0.6, T.fidelity.max() + 0.05)
    y1 = max(0.65, T.era5_r2.max() + 0.05)
    ax.set_xlim(x0, x1), ax.set_ylim(-0.05, y1)
    ax.fill_between([0.3, x1], 0.15, y1, color=BLUE, alpha=0.06, lw=0)
    ax.text(x1 - 0.01, y1 - 0.02, "where a DCPP yield\nforecast could work\n(empty)",
            ha="right", va="top", fontsize=11, color=INK2)
    ax.set_xlabel("does DCPP reproduce the season's weather?\n(DCPP vs ERA5 correlation)")
    ax.set_ylabel("does the weather drive yield?\n(ERA5 yield R² anomaly)")
    ax.set_title("A decadal yield forecast needs both links", loc="left")
    save(fig, out, "fig0_two_links")
    return T


# ------------------------------------------------------------------ main
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--share", default="/Volumes/CRL_storage/personal_folders/kdoerksen")
    p.add_argument("--out", default=None, help="default {share}/experiments/v2/figures_agu")
    a = p.parse_args(argv)
    share = Path(a.share)
    out = Path(a.out) if a.out else share / "experiments" / "v2" / "figures_agu"
    L = ledger(share)
    print(f"{len(L)} finished runs in the ledger")
    aois = sorted(set(L.aoi))
    arms = ["era5", "fy1", "fy2", "fy3", "fy1m", "fy2m", "fy3m"]

    tables = {}
    for target, model in [("anomaly_p", "ridge"), ("anomaly_p", "tabpfn"),
                          ("tercile", "logreg"), ("tercile", "tabpfn"),
                          ("mean3", "ridge"), ("mean3", "tabpfn")]:
        recs = []
        for aoi in aois:
            g = load_group(L, aoi, target, model, arms)
            for arm, d in g.items():
                rec = {"aoi": aoi, "arm": arm, "n": len(d),
                       "n_years": d.harvest_year.nunique()}
                for met in ("r2_anom", "rpss", "raw_rpss", "dressed_rpss", "q_rpss"):
                    pt, lo, hi = metric_ci(d, met)
                    rec[met] = pt
                    if met in ("r2_anom", "rpss"):
                        rec[f"{met}_lo"], rec[f"{met}_hi"] = lo, hi
                recs.append(rec)
        T = pd.DataFrame(recs)
        if T.empty:
            continue
        # spread_skill comes straight from the collector (needs per-row sd)
        coll = share / "experiments" / "v2" / "_suite" / "collected" / "overall.csv"
        if coll.exists():
            C = pd.read_csv(coll)
            C = C[(C.target == target) & (C.model == model)][["aoi", "arm", "spread_skill"]]
            T = T.merge(C, on=["aoi", "arm"], how="left")
        tables[(target, model)] = T
        print(f"  {target}/{model}: {len(T)} AOI x arm cells")

    out.mkdir(parents=True, exist_ok=True)
    allt = pd.concat([t.assign(target=k[0], model=k[1]) for k, t in tables.items()])
    allt.to_csv(out / "table_metrics_matched.csv", index=False)

    R = tables.get(("anomaly_p", "ridge"))
    if R is not None:
        T0 = fig_two_links(share, R, out)
        if T0 is not None:
            T0.to_csv(out / "table_two_links.csv", index=False)
        fig_heatmap(R, out)
        fig_lead_decay(R.rename(columns={"r2_anom_lo": "lo", "r2_anom_hi": "hi"}), out)
        fig_inputs_outputs(R, out)
        fig_member_spread(R, out)
        fig_reliability(L, out, aois)
    if R is not None and ("anomaly_p", "tabpfn") in tables:
        fig_tabpfn_ridge(R, tables[("anomaly_p", "tabpfn")], out)
    if R is not None and ("mean3", "ridge") in tables:
        fig_mean3(R, tables[("mean3", "ridge")], out)
    G = fig_global(share, L, out)
    if G is not None:
        G.to_csv(out / "table_global_model.csv", index=False)
    print(f"\nfigures and tables in {out}")


if __name__ == "__main__":
    main()
