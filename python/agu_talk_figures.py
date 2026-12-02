#!/usr/bin/env python
"""
AGU talk figures: limitations and opportunities of DCPP for maize yield,
Brazil and Senegal, best and worst targets, ERA5 -> FY1 -> FY2 -> FY3.

    python python/agu_talk_figures.py

Reads maps_by_target/overview_targets.csv (written by agu_target_maps.py), so
every number is the AOI-level skill on rows matched across arms, and copies the
matching district maps into the talk folder.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BASE = Path("/Users/kdoerkse/Documents/UCT/AgImpacts/AGU")
MAPS = BASE / "maps_by_target"
OUT = BASE / "talk_figures"

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.size": 14, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.labelcolor": INK, "savefig.dpi": 220,
                     "savefig.bbox": "tight", "figure.facecolor": "white"})

AOIS = {"BR": "Brazil", "SN": "Senegal"}
ARMS = ["era5", "fy1", "fy2", "fy3"]
XLAB = ["ERA5\n(observed)", "DCPP\nFY1", "DCPP\nFY2", "DCPP\nFY3"]
# Highlighted: best for DCPP, best ceiling, worst sensible. Absolute yield is
# off any shared scale and is annotated instead of plotted.
HIGHLIGHT = {"direction": ("Direction (up/flat/down vs t-3)", BLUE, "o"),
             "anomaly":   ("Yield anomaly (detrended)", AQUA, "s"),
             "z5":        ("Z-score vs recent 5 yrs", ORANGE, "^")}
METRIC = {"direction": "Heidke", "tercile": "RPSS"}
OTHER_LABEL = {"anomaly_p": "anomaly (v2)", "tercile": "terciles", "mean3": "3-yr mean",
               "delta5": "% change vs t-5"}


def lead_figure(R: pd.DataFrame):
    fig, axes = plt.subplots(1, len(AOIS), figsize=(7.2 * len(AOIS), 5.6), sharey=True)
    for ax, (aoi, name) in zip(np.atleast_1d(axes), AOIS.items()):
        d = R[R.aoi == aoi].pivot_table(index="target", columns="arm", values="value")
        d = d.reindex(columns=ARMS)
        x = np.arange(len(ARMS))
        ax.axhline(0, color=INK2, lw=1.2)
        ax.axvspan(-0.4, 0.4, color="#f2f2f2", zorder=0)
        for t in d.index:                                   # context: other targets
            if t in HIGHLIGHT or t == "yield":
                continue
            ax.plot(x, d.loc[t].clip(-0.4, 0.25), color="#c8c8c8", lw=1.5, zorder=1)
        for t, (lab, c, mk) in HIGHLIGHT.items():
            if t not in d.index:
                continue
            v = d.loc[t].to_numpy(float)
            ax.plot(x, np.clip(v, -0.4, 0.25), marker=mk, ms=9, lw=2.5, color=c,
                    label=lab, zorder=3)
            if t == "direction":            # label only the headline line
                for xi, vi in zip(x, v):
                    ax.annotate(f"{vi:+.2f}", (xi, np.clip(vi, -0.4, 0.25)),
                                xytext=(0, 11), textcoords="offset points",
                                ha="center", fontsize=12, color=c, fontweight="bold")
        if "yield" in d.index:
            yv = d.loc["yield"]
            ax.text(0.98, 0.97, f"worst: absolute yield, {yv['era5']:+.1f} (ERA5) "
                    f"to {yv['fy3']:+.1f} (FY3), off scale", transform=ax.transAxes,
                    ha="right", va="top", fontsize=11, color="#b81f20")
        ax.set_xticks(x, XLAB)
        ax.set_xlim(-0.6, len(ARMS) - 0.3)
        ax.set_ylim(-0.42, 0.27)
        ax.set_title(name, loc="left", fontsize=17)
        ax.grid(axis="y", color=GRID)
    axes[0].set_ylabel("skill vs the trend / chance\n(R² anomaly; Heidke for direction)")
    h, l = axes[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color="#c8c8c8", lw=1.5))
    l.append("other targets (terciles, 3-yr mean, % change)")
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.07),
               fontsize=12)
    fig.suptitle("Pushing the horizon out: skill from observed weather to a 1-3 year "
                 "decadal forecast", x=0.02, ha="left", y=1.14, fontsize=18)
    fig.text(0.02, -0.10, "One model per country, leave-one-year-out, harvest 2003-2022; "
             "each line scores the same districts and years at every lead.\n0 = no better "
             "than each district's own trend (or chance, for direction). Shaded column: "
             "the best case with observed weather.", fontsize=11, color=INK2)
    fig.savefig(OUT / "talk_lead_decay_BR_SN.png")
    fig.savefig(OUT / "talk_lead_decay_BR_SN.svg")
    plt.close(fig)


def retention_table(R: pd.DataFrame) -> pd.DataFrame:
    P = R[R.aoi.isin(AOIS)].pivot_table(index=["aoi", "target"], columns="arm",
                                         values="value").reindex(columns=ARMS)
    for a in ("fy1", "fy2", "fy3"):
        P[f"{a}_minus_era5"] = P[a] - P["era5"]
    return P.round(3)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R = pd.read_csv(MAPS / "overview_targets.csv")
    lead_figure(R)
    T = retention_table(R)
    T.to_csv(OUT / "talk_skill_by_lead_BR_SN.csv")
    print(T.to_string())
    for t in ("direction", "anomaly", "yield", "z5"):
        for aoi in AOIS:
            src = MAPS / t / f"{aoi}.png"
            if src.exists():
                shutil.copy(src, OUT / f"talk_map_{t}_{aoi}.png")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
