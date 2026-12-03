#!/usr/bin/env python
"""
District skill maps for every target, ERA5 vs DCPP FY1/FY2/FY3, plus an
overview to choose a target from.

    python python/agu_target_maps.py --share /Volumes/CRL_storage/personal_folders/kdoerksen

Reads the per-district metrics both suite collectors already computed on rows
MATCHED across arms (experiments/{agu2026,v2}/_suite/collected/by_unit.csv.gz),
so within one figure every panel scores the same districts and years.

No weighting: every district counts the same. Colours are BINNED rather than a
continuous ramp: nearly every DCPP value sits near zero, and on a continuous
diverging scale those all read as the same pale grey. Bins make "no skill",
"some skill" and "worse than the trend" separable at a glance.

Writes {out}/{target}/{AOI}.png and {out}/overview_targets.png.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_dcpp_era5 import local_equal_area, view_extent  # noqa: E402

INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 13, "text.color": INK, "figure.facecolor": "white",
                     "savefig.dpi": 200})

# Binned diverging scale: three reds below zero, a neutral band, three blues.
EDGES = [-np.inf, -0.2, -0.05, 0.05, 0.2, 0.4, np.inf]
COLORS = ["#b81f20", "#f19a9a", "#e3e3e3", "#9dc8f7", "#338ced", "#0f4a96"]
BIN_LABELS = ["worse than reference\n(< -0.2)", "slightly worse\n(-0.2 to -0.05)",
              "no skill\n(-0.05 to 0.05)", "some skill\n(0.05 to 0.2)",
              "good\n(0.2 to 0.4)", "strong\n(> 0.4)"]
# --warm-good: blue = worse, red = skill, matching the earlier talk figures
# (claude_agu_result_figures, blue -> orange diverging).
COLORS_WARM_GOOD = ["#1f5fae", "#9dc8f7", "#e3e3e3", "#f6b3b3", "#ec4647", "#a51618"]
CMAP = ListedColormap(COLORS)
NORM = BoundaryNorm([-10, -0.2, -0.05, 0.05, 0.2, 0.4, 10], CMAP.N)

# target -> (suite, model, metric, extra filter, label, metric label)
TARGETS = {
    "yield":     ("agu2026", "ridge", "r2_anom", {}, "Absolute yield", "R² anomaly"),
    "anomaly":   ("agu2026", "ridge", "r2_anom", {}, "Yield anomaly (detrended)", "R² anomaly"),
    "delta5":    ("agu2026", "ridge", "r2_anom", {}, "% change vs 5 years earlier", "R² anomaly"),
    "z5":        ("agu2026", "ridge", "r2_anom", {}, "Z-score vs recent 5 years", "R² anomaly"),
    "direction": ("agu2026", "rf", "hss", {"ref_lag": 3}, "Direction vs 3 years earlier (up/flat/down)", "Heidke skill"),
    "anomaly_p": ("v2", "ridge", "r2_anom", {}, "Yield anomaly + tercile probabilities", "R² anomaly"),
    # logreg (year-grouped CV) rather than TabPFN: with no signal logreg
    # collapses to 1/3 each like ridge does, while TabPFN stays confident and
    # posts DCPP RPSS down to -0.33 -- a property of the model, not the target.
    "tercile":   ("v2", "logreg", "rpss", {}, "Below / near / above normal (terciles)", "RPSS"),
    "mean3":     ("v2", "ridge", "r2_anom", {}, "3-year mean yield anomaly", "R² anomaly"),
}
TARGET_NOTE = {
    "yield": "Model predicts kg/ha directly; scored against each district's trend.",
    "anomaly": "Model predicts the yield minus each district's trend.",
    "delta5": "Model predicts the % change from the yield 5 years earlier; scored in kg/ha.",
    "z5": "Model predicts the yield relative to the mean and sd of years t-7..t-3; scored in kg/ha.",
    "direction": "Classifier: up / flat / down vs the yield 3 years earlier. 0 = chance.",
    "anomaly_p": "Same target as 'anomaly' (v2 suite); its probabilities give the tercile RPSS.",
    "tercile": "Classifier: below / near / above each district's own trend. 0 = climatology (1/3 each).",
    "mean3": "Mean yield over 3 consecutive seasons, all three from one DCPP initialisation.",
}
ARMS = ["era5", "fy1", "fy2", "fy3"]
ARM_LABEL = {"era5": "ERA5 (observed weather)", "fy1": "DCPP FY1", "fy2": "DCPP FY2",
             "fy3": "DCPP FY3"}


def raw_polys(share: Path, aoi: str, ids, cache: Path):
    """cy-bench district polygons at FULL resolution, repaired, cached.

    Not simplified: simplifying each polygon on its own pulls neighbouring
    borders apart (jagged edges, slivers, gaps), which is what made the first
    version of these maps look broken.
    """
    import geopandas as gpd
    f = cache / f"raw_{aoi}.gpkg"
    if f.exists():
        g = gpd.read_file(f)
    else:
        g = gpd.read_file(share / "cy-bench" / "polygons" / aoi / f"{aoi}.shp")
        if g.crs is None:                       # Brazil ships without a .prj
            g = g.set_crs("EPSG:4326")
        idc = "adm_id" if "adm_id" in g.columns else g.columns[0]
        g = g.rename(columns={idc: "adm_id"})[["adm_id", "geometry"]].to_crs("EPSG:4326")
        g["geometry"] = [polygonal(x) for x in g.geometry.make_valid()]
        g = g[~g.geometry.is_empty]
        g.to_file(f, driver="GPKG")
    g["adm_id"] = g["adm_id"].astype(str)
    return g          # ALL districts: those without data are drawn as "no data"


def polygonal(geom):
    """make_valid can return a GeometryCollection holding stray lines and
    points next to the polygon; keep only the polygonal part."""
    from shapely.geometry import GeometryCollection, MultiPolygon, Polygon
    if isinstance(geom, (Polygon, MultiPolygon)):
        return geom
    if isinstance(geom, GeometryCollection):
        parts = []
        for x in geom.geoms:
            if isinstance(x, Polygon):
                parts.append(x)
            elif isinstance(x, MultiPolygon):
                parts.extend(x.geoms)
        return MultiPolygon(parts) if parts else GeometryCollection()
    return GeometryCollection()


def country_outline(poly_proj):
    """Outer boundary only: a 200 m buffer closes slivers between districts so
    no interior ticks survive the dissolve."""
    try:
        geom = poly_proj.geometry.buffer(200).union_all().buffer(-200)
        import geopandas as gpd
        return gpd.GeoSeries([geom], crs=poly_proj.crs)
    except Exception:
        return None


def load(share: Path):
    out = {}
    for suite in ("agu2026", "v2"):
        base = share / "experiments" / suite / "_suite" / "collected"
        u = pd.read_csv(base / "by_unit.csv.gz", dtype={"adm2_id": str})
        o = pd.read_csv(base / "overall.csv")
        out[suite] = (u, o)
    return out


def select(df, target, model, extra):
    d = df[(df.target == target) & (df.model == model)]
    if "cov" in d:
        d = d[d["cov"] == "clim"]
    for k, v in extra.items():
        d = d[d[k] == v]
    return d


def legend_handles():
    return [Patch(facecolor=c, edgecolor="none", label=l) for c, l in zip(COLORS, BIN_LABELS)]


def aoi_map(poly, unit_vals, overall_vals, target, aoi, out: Path):
    suite, model, metric, extra, label, mlabel = TARGETS[target]
    arms = [a for a in ARMS if a in unit_vals]
    scored = set().union(*[set(v.dropna().index) for v in unit_vals.values()])
    # Frame and projection from the scored districts (keeps FR/US overseas
    # units out of the frame); the outline from the whole country.
    sc = poly[poly.adm_id.isin(scored)]
    crs = local_equal_area((sc if not sc.empty else poly).total_bounds)
    poly = poly.to_crs(crs)
    box, n_out = view_extent(poly[poly.adm_id.isin(scored)] if not sc.empty else poly)
    px, py = 0.03 * (box[2] - box[0]), 0.03 * (box[3] - box[1])
    box = (box[0] - px, box[1] - py, box[2] + px, box[3] + py)
    outline = country_outline(poly)
    asp = (box[3] - box[1]) / max(box[2] - box[0], 1e-9)
    pw = 4.6
    ph = float(np.clip(pw * asp, 3.0, 6.5))
    H = ph + 2.8                                   # map + 1.3 in top + 1.5 in bottom
    fig, axes = plt.subplots(1, len(arms), figsize=(pw * len(arms), H))
    for ax, a in zip(np.atleast_1d(axes), arms):
        p = poly.assign(v=poly.adm_id.map(unit_vals[a]))
        has = p[p.v.notna()]
        none = p[p.v.isna()]
        if not none.empty:
            none.plot(ax=ax, color="#ffffff", edgecolor="#dcdcdc", lw=0.15)
        # Thin white district borders: crisp divisions without competing with
        # the fill colours. Thinner where districts are many and small.
        lw = 0.35 if len(p) < 150 else 0.12
        has.plot(ax=ax, column="v", cmap=CMAP, norm=NORM, edgecolor="white", lw=lw)
        if outline is not None:
            outline.boundary.plot(ax=ax, color="#444444", lw=0.8)
        ax.set_xlim(box[0], box[2]), ax.set_ylim(box[1], box[3])
        ax.set_axis_off()
        ov = overall_vals.get(a, np.nan)
        ax.set_title(f"{ARM_LABEL[a]}\n{aoi} {mlabel} {ov:+.2f}" if np.isfinite(ov)
                     else ARM_LABEL[a], loc="left", fontsize=15)
    fig.legend(handles=legend_handles(), loc="upper center", ncol=6, frameon=False,
               bbox_to_anchor=(0.5, 1.35 / H), fontsize=12,
               title=f"district {mlabel}  (0 = no better than "
                    f"{'chance' if metric == 'hss' else 'climatology' if metric == 'rpss' else 'the trend'})",
               title_fontsize=12)
    fig.suptitle(f"{aoi}: {label}", x=0.01, ha="left", va="top", y=1 - 0.12 / H,
                 fontsize=17)
    model_name = {"ridge": "ridge", "rf": "random forest", "tabpfn": "TabPFN",
                  "logreg": "logistic regression"}[model]
    fig.text(0.01, 1 - 0.50 / H, f"{TARGET_NOTE[target]} Model: {model_name}, one per country, "
             f"leave-one-year-out. Same districts and years in every panel. "
             f"White: no yield data.", fontsize=11, color=INK2, ha="left",
             transform=fig.transFigure, va="top")
    fig.subplots_adjust(bottom=1.45 / H, top=1 - 1.45 / H, wspace=0.03, left=0.01, right=0.99)
    (out / target).mkdir(parents=True, exist_ok=True)
    fig.savefig(out / target / f"{aoi}.png")
    plt.close(fig)


def overview(rows: pd.DataFrame, out: Path):
    """AOI x target heatmap of the AOI-level skill, ERA5 and FY1, binned."""
    targets = [t for t in TARGETS if t in set(rows.target)]
    aois = (rows[(rows.target == "anomaly") & (rows.arm == "era5")]
            .sort_values("value", ascending=False).aoi.tolist())
    aois += [a for a in sorted(set(rows.aoi)) if a not in aois]
    fig, axes = plt.subplots(1, 2, figsize=(2 + 1.25 * len(targets) * 2, 0.55 * len(aois) + 3),
                             sharey=True)
    for ax, arm in zip(axes, ("era5", "fy1")):
        M = rows[rows.arm == arm].pivot_table(index="aoi", columns="target", values="value")
        M = M.reindex(index=aois, columns=targets)
        ax.imshow(M.to_numpy(float), cmap=CMAP, norm=NORM, aspect="auto")
        ax.grid(False)
        for i in range(len(aois)):
            for j in range(len(targets)):
                v = M.iat[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=11,
                            color="white" if (v > 0.2 or v < -0.2) else INK)
        ax.set_xticks(range(len(targets)),
                      [f"{t}\n({TARGETS[t][5]})" for t in targets], rotation=0, fontsize=10)
        ax.set_yticks(range(len(aois)), aois)
        ax.set_title(ARM_LABEL[arm], loc="left", fontsize=15)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.legend(handles=legend_handles(), loc="lower center", ncol=6, frameon=False,
               bbox_to_anchor=(0.5, -0.06), fontsize=11)
    fig.suptitle("Skill by target: observed weather (ERA5) vs DCPP FY1, per country",
                 x=0.02, ha="left", y=1.02, fontsize=17)
    fig.tight_layout()
    fig.savefig(out / "overview_targets.png")
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--share", default="/Volumes/CRL_storage/personal_folders/kdoerksen")
    p.add_argument("--out", default="/Users/kdoerkse/Documents/UCT/AgImpacts/AGU/maps_by_target")
    p.add_argument("--targets", default=",".join(TARGETS))
    p.add_argument("--aois", default="")
    p.add_argument("--warm-good", action="store_true",
                   help="red = skill, blue = worse (default is the reverse). "
                        "Use a separate --out: a subset run rewrites overview_targets.csv")
    a = p.parse_args(argv)
    if a.warm_good:
        global COLORS, CMAP
        COLORS = COLORS_WARM_GOOD
        CMAP = ListedColormap(COLORS)
    share, out = Path(a.share), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "_map_cache"
    cache.mkdir(exist_ok=True)
    data = load(share)
    want = [t for t in a.targets.split(",") if t]
    only = {x for x in a.aois.split(",") if x}
    rows = []
    polys = {}
    for target in want:
        suite, model, metric, extra, label, mlabel = TARGETS[target]
        u, o = data[suite]
        U, O = select(u, target, model, extra), select(o, target, model, extra)
        for aoi in sorted(set(U.aoi)):
            if only and aoi not in only:
                continue
            Ua, Oa = U[U.aoi == aoi], O[O.aoi == aoi]
            vals = {arm: Ua[Ua.arm == arm].set_index("adm2_id")[metric]
                    for arm in ARMS if (Ua.arm == arm).any()}
            ov = {arm: float(Oa[Oa.arm == arm][metric].iloc[0])
                  for arm in ARMS if (Oa.arm == arm).any()}
            rows += [{"target": target, "aoi": aoi, "arm": k, "value": v} for k, v in ov.items()]
            if len(vals) < 2:
                continue
            if aoi not in polys:
                ids = set(u[u.aoi == aoi].adm2_id) | set(data["v2"][0].query("aoi == @aoi").adm2_id)
                polys[aoi] = raw_polys(share, aoi, ids, cache)
            aoi_map(polys[aoi], vals, ov, target, aoi, out)
            print(f"  {target}/{aoi}.png")
    R = pd.DataFrame(rows)
    R.to_csv(out / "overview_targets.csv", index=False)
    overview(R, out)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
