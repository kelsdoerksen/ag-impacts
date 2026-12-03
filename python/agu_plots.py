#!/usr/bin/env python
"""
Slide-ready district maps of yield skill, ERA5 vs DCPP FY1/FY2/FY3, one PNG per AOI.

Reads per-district metrics on the rows
every arm shares -- and the cy-bench polygons, through the same loader the HTML
reports use (report_dcpp_era5.load_polygons / view_extent), so projections and
extents match report_yield_experiment.py.

    {share}/experiments/{suite}/_suite/collected/by_unit.csv.gz
    {polygons}/{AOI}/{AOI}.shp

    python python/district_skill_maps.py --share $S --polygons $P
    python python/district_skill_maps.py --share $S --polygons $P --aois ZM,ET --metric r_anom

Per district, r_anom is a correlation over that district's own ~13-20 years, so
it is NOISY: with n = 18 the one-sided 5% critical value is about 0.40, and under
no skill at all ~5% of districts clear it by chance. Each panel therefore reports
the share of districts above r_crit next to that 5% null rate, and outlines those
districts, so a map of noise does not read as a map of skill.

Writes {out}/district_{metric}_{AOI}.png and district_{metric}_summary.csv
(default out: {suite}/_suite/collected/district_maps).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_dcpp_era5 import _resolve_share  # noqa: E402
from report_dcpp_era5 import load_polygons, view_extent  # noqa: E402
from run_experiment_suite import MONTHS_TO_SOWING  # noqa: E402
from yield_features import DEFAULT_SHARE  # noqa: E402

TROPICAL = ["BR", "BF", "ET", "MG", "ML", "SN", "ZM"]
ARM_LABEL = {"era5": "ERA5 (observed)", "fy1": "DCPP FY1", "fy2": "DCPP FY2", "fy3": "DCPP FY3"}
NAME = {"AR": "Argentina", "BF": "Burkina Faso", "BR": "Brazil", "ET": "Ethiopia", "FR": "France",
        "HU": "Hungary", "MG": "Madagascar", "ML": "Mali", "RO": "Romania", "SN": "Senegal",
        "US": "United States", "ZM": "Zambia"}


def r_crit(n: float, z: float = 1.645) -> float:
    """One-sided critical r at alpha = 0.05 for n points (t-approximation)."""
    if not np.isfinite(n) or n < 4:
        return np.nan
    from scipy.stats import t
    tc = t.ppf(0.95, n - 2)
    return float(tc / np.sqrt(n - 2 + tc ** 2))


def load_by_unit(path: Path, cfg: tuple[str, str, str]) -> pd.DataFrame:
    model, target, cov = cfg
    u = pd.read_csv(path, dtype={"adm2_id": str})
    u = u[(u.model == model) & (u.target == target) & (u["cov"] == cov)]
    if "ref_lag" in u.columns:                 # regression targets carry NaN here
        u = u[u.ref_lag.isna()]
    if u.empty:
        raise SystemExit(f"no rows for {model}/{target}/{cov} in {path}")
    return u


def plot_aoi(aoi: str, u: pd.DataFrame, polys, arms: list[str], metric: str,
             vlim: float, out: Path, font: str | None, red_bad: bool = False,
             title_extra: str = "") -> list[dict]:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    if font:
        plt.rcParams["font.family"] = font
    # default: blue = negative, orange = positive; --red-bad: red = negative,
    # blue = positive, matching agu_target_maps.py
    colours = (["#b81f20", "#f19a9a", "#eeeeec", "#9dc8f7", "#1757ac"] if red_bad
               else ["#1f5fae", "#8fb4e0", "#eeeeec", "#f2a37a", "#b8460c"])
    cmap = LinearSegmentedColormap.from_list("div", colours)
    norm = TwoSlopeNorm(vmin=-vlim, vcenter=0, vmax=vlim)

    shown = set(u.adm2_id)
    drawn = polys[polys.adm_id.isin(shown)]
    (x0, y0, x1, y1), outside = view_extent(drawn, True, 6.0)
    aspect = (y1 - y0) / max(x1 - x0, 1e-9)
    w_panel = 4.2
    h_panel = float(np.clip(w_panel * aspect, 2.6, 5.6))
    fig, axs = plt.subplots(1, len(arms), figsize=(w_panel * len(arms), h_panel + 1.3), dpi=200)
    axs = np.atleast_1d(axs)
    rows = []
    for ax, arm in zip(axs, arms):
        g = u[u.arm == arm][["adm2_id", metric, "n"]]
        m = drawn.merge(g, left_on="adm_id", right_on="adm2_id", how="left")
        drawn.plot(ax=ax, color="#e4e4e1", edgecolor="white", linewidth=0.15)
        m[m[metric].notna()].plot(ax=ax, column=metric, cmap=cmap, norm=norm,
                                  edgecolor="white", linewidth=0.15)
        crit = g.n.map(r_crit)
        sig = g[g[metric] > crit].adm2_id
        if len(sig):
            m[m.adm_id.isin(sig)].plot(ax=ax, facecolor="none", edgecolor="#111", linewidth=0.6)
        vals = g[metric].dropna()
        frac_pos = float((vals > 0).mean()) if len(vals) else np.nan
        frac_sig = float(len(sig) / len(vals)) if len(vals) else np.nan
        title = ARM_LABEL.get(arm, arm)
        if arm != "era5":
            fy = int(arm[-1])
            mts = MONTHS_TO_SOWING.get(aoi, (np.nan,) * 3)[fy - 1]
            title += f"  ({mts:+.0f} mo)"
        ax.set_title(title, fontsize=12, loc="left")
        ax.text(0.0, -0.04,
                f"median {vals.median():+.2f}  ·  {100 * frac_pos:.0f}% > 0\n"
                f"{100 * frac_sig:.0f}% significant (≈5% by chance)",
                transform=ax.transAxes, va="top", fontsize=9.5, color="#333")
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_axis_off(); ax.set_aspect("equal")
        rows.append({"aoi": aoi, "arm": arm, "n_districts": int(len(vals)),
                     "median": float(vals.median()), "frac_pos": frac_pos,
                     "frac_sig": frac_sig, "median_years": float(g.n.median())})
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cax = fig.add_axes([0.35, 0.06, 0.3, 0.025])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", extend="both")
    cb.outline.set_visible(False); cb.ax.tick_params(length=0, labelsize=9)
    cb.set_label(f"{metric} per district (outlined: one-sided p < 0.05)", fontsize=10)
    fig.suptitle(f"{NAME.get(aoi, aoi)} — {len(drawn)} districts"
                 + (f", {outside} outside view" if outside else "") + title_extra, x=0.01, ha="left", fontsize=14)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.2, wspace=0.04)
    fig.savefig(out, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--share", default=DEFAULT_SHARE)
    p.add_argument("--suite", default="agu2026")
    p.add_argument("--by-unit", help="default {suite}/_suite/collected/by_unit.csv.gz")
    p.add_argument("--polygons", required=True, help="cy-bench polygons dir ({AOI}/{AOI}.shp)")
    p.add_argument("--aois", default=",".join(TROPICAL))
    p.add_argument("--arms", default="era5,fy1,fy2,fy3")
    p.add_argument("--metric", default="r_anom")
    p.add_argument("--vlim", type=float, default=0.6, help="colour limit, symmetric")
    p.add_argument("--model", default="rf")
    p.add_argument("--target", default="anomaly")
    p.add_argument("--cov", default="clim")
    p.add_argument("--font", default="DM Sans", help="'' for matplotlib's default")
    p.add_argument("--out")
    p.add_argument("--red-bad", action="store_true",
                   help="red = negative, blue = positive (default blue -> orange)")
    a = p.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    share = _resolve_share(a.share)
    exp = share / "experiments" / a.suite
    bu = Path(a.by_unit) if a.by_unit else exp / "_suite" / "collected" / "by_unit.csv.gz"
    out = Path(a.out) if a.out else exp / "_suite" / "collected" / "district_maps"
    out.mkdir(parents=True, exist_ok=True)
    u = load_by_unit(bu, (a.model, a.target, a.cov))
    arms = [x for x in a.arms.split(",") if x in set(u.arm)]

    rows = []
    for aoi in a.aois.split(","):
        ua = u[u.aoi == aoi]
        if ua.empty:
            print(f"  {aoi}: no districts in {bu.name}")
            continue
        polys, err = load_polygons(Path(a.polygons), aoi, keep=set(ua.adm2_id))
        if polys is None:
            print(f"  {aoi}: {err}")
            continue
        if not polys.adm_id.isin(set(ua.adm2_id)).any():
            print(f"  {aoi}: no adm2_id matched {aoi}.shp -- check the id spelling")
            continue
        f = out / f"district_{a.metric}_{aoi}.png"
        rows += plot_aoi(aoi, ua, polys, arms, a.metric, a.vlim, f, a.font or None, a.red_bad)
        print(f"  {aoi}: wrote {f.name}")
    if rows:
        s = pd.DataFrame(rows)
        s.to_csv(out / f"district_{a.metric}_summary.csv", index=False)
        print("\n" + s.pivot(index="aoi", columns="arm", values="frac_sig").round(2).to_string())
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())