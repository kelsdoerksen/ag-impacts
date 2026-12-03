#!/usr/bin/env python
"""
AGU talk: the best-performing model per AOI, ERA5 vs DCPP FY1-FY3, as maps.

    python python/agu_best_maps.py [--aois BR,SN]

Two questions, one map each per AOI:

  size       does the prediction move with the detrended yield anomaly?
             per-district correlation r_anom (agu_plots style, outlined p < 0.05)
  direction  up / flat / down vs the yield k years earlier
             per-district Heidke skill (agu_target_maps style, binned)

Selection rule, fixed in advance and applied identically to every AOI: among all
models (and, for direction, reference lags 3 and 5) take the one with the
highest MEAN AOI-level DCPP skill over FY1, FY2 and FY3. That is the quantity
the talk is about; the ERA5 panel is then whatever that model gets with observed
weather. Picking the max of ~8-10 candidates on 13-20 years flatters the winner,
so every candidate is written to the CSV next to the maps.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agu_plots  # noqa: E402
import agu_target_maps as atm  # noqa: E402
from report_dcpp_era5 import load_polygons  # noqa: E402

SHARE = Path("/Volumes/CRL_storage/personal_folders/kdoerksen")
OUT = Path("/Users/kdoerkse/Documents/UCT/AgImpacts/AGU/talk_figures")
NAME = {"BR": "Brazil", "SN": "Senegal"}
MODEL = {"ridge": "ridge", "rf": "random forest", "gbm": "gradient boosting",
         "xgb": "XGBoost", "tabpfn": "TabPFN", "logreg": "logistic regression"}
DCPP = ["fy1", "fy2", "fy3"]


def load(share: Path):
    d = {}
    for s in ("agu2026", "v2"):
        base = share / "experiments" / s / "_suite" / "collected"
        o = pd.read_csv(base / "overall.csv")
        u = pd.read_csv(base / "by_unit.csv.gz", dtype={"adm2_id": str})
        d[s] = (o[o["cov"] == "clim"].assign(suite=s), u[u["cov"] == "clim"].assign(suite=s))
    return d


def candidates(data, aoi: str, lag: int | None = None) -> pd.DataFrame:
    rows = []
    specs = [("size", "agu2026", "anomaly", "r_anom"), ("size", "v2", "anomaly_p", "r_anom"),
             ("direction", "agu2026", "direction", "hss")]
    for kind, suite, target, metric in specs:
        o = data[suite][0]
        o = o[(o.aoi == aoi) & (o.target == target)]
        if kind == "direction" and lag:
            o = o[o.ref_lag == lag]
        keys = ["model", "ref_lag"] if kind == "direction" else ["model"]
        for k, g in o.groupby(keys):
            k = k if isinstance(k, tuple) else (k,)
            v = g.set_index("arm")[metric]
            if not set(["era5"] + DCPP) <= set(v.index):
                continue
            rows.append({"aoi": aoi, "kind": kind, "suite": suite, "target": target,
                         "model": k[0], "ref_lag": k[1] if len(k) > 1 else None,
                         "metric": metric, **{a: v[a] for a in ["era5"] + DCPP},
                         "dcpp_mean": v[DCPP].mean(), "n_years": int(g.n_years.iloc[0])})
    c = pd.DataFrame(rows)
    c["chosen"] = c.groupby("kind").dcpp_mean.transform("max").eq(c.dcpp_mean)
    return c


def size_map(data, best, out: Path, share: Path):
    u = data[best.suite][1]
    u = u[(u.aoi == best.aoi) & (u.target == best.target) & (u.model == best.model)]
    polys, err = load_polygons(share / "cy-bench" / "polygons", best.aoi, keep=set(u.adm2_id))
    if polys is None:
        raise SystemExit(err)
    f = out / f"talk_best_size_{best.aoi}.png"
    import matplotlib.pyplot as plt  # noqa: F401  (agu_plots imports lazily)
    agu_plots.plot_aoi(best.aoi, u, polys, ["era5"] + DCPP, "r_anom", 0.6, f, None,
                       red_bad=True,
                       title_extra=f"  ·  yield anomaly, {MODEL[best.model]} "
                                   f"(best of {best.n_cand} models)")
    return f


def direction_map(data, best, out: Path, share: Path, cache: Path):
    lag = int(best.ref_lag)
    atm.TARGETS["direction"] = ("agu2026", best.model, "hss", {"ref_lag": lag},
                                f"Direction vs {lag} years earlier (up / flat / down)",
                                "Heidke skill")
    atm.TARGET_NOTE["direction"] = (f"Classifier: up / flat / down vs the yield {lag} years "
                                    f"earlier; best of {best.n_cand} models. "
                                    f"0 = chance.")
    o, u = data["agu2026"]
    U = atm.select(u, "direction", best.model, {"ref_lag": lag})
    O = atm.select(o, "direction", best.model, {"ref_lag": lag})
    U, O = U[U.aoi == best.aoi], O[O.aoi == best.aoi]
    vals = {a: U[U.arm == a].set_index("adm2_id")["hss"] for a in atm.ARMS}
    ov = {a: float(O[O.arm == a].hss.iloc[0]) for a in atm.ARMS}
    ids = set(data["agu2026"][1].query("aoi == @best.aoi").adm2_id)
    poly = atm.raw_polys(share, best.aoi, ids, cache)
    atm.FRAME_ALL = True
    tmp = out / "_direction_tmp"
    atm.aoi_map(poly, vals, ov, "direction", best.aoi, tmp)
    f = out / f"talk_best_direction_{best.aoi}.png"
    (tmp / "direction" / f"{best.aoi}.png").replace(f)
    for p in [tmp / "direction", tmp]:
        p.rmdir()
    return f


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--share", default=str(SHARE))
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--aois", default="BR,SN")
    p.add_argument("--direction-lag", default="BR:5,SN:3",
                   help="reference year for direction: one number for every AOI, or "
                        "per AOI as BR:5,SN:3 (the talk's choice); 0 = pick the best lag too")
    a = p.parse_args(argv)
    share, out = Path(a.share), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = OUT.parent / "maps_by_target" / "_map_cache"   # shared polygon cache
    data = load(share)
    allc = []
    for aoi in a.aois.split(","):
        lags = dict(x.split(":") for x in a.direction_lag.split(",")) if ":" in a.direction_lag \
            else {}
        lag = int(lags.get(aoi, a.direction_lag if not lags else 3))
        c = candidates(data, aoi, lag or None)
        allc.append(c)
        for kind in ("size", "direction"):
            ck = c[c.kind == kind]
            best = ck[ck.chosen].iloc[0].copy()
            best["n_cand"] = len(ck)
            f = (size_map(data, best, out, share) if kind == "size"
                 else direction_map(data, best, out, share, cache))
            print(f"  {aoi} {kind}: {best.model}"
                  + (f" lag {int(best.ref_lag)}" if kind == "direction" else "")
                  + f"  ERA5 {best.era5:+.3f}  FY1-3 "
                  + " ".join(f"{best[x]:+.3f}" for x in DCPP) + f"  -> {f.name}")
    C = pd.concat(allc).sort_values(["aoi", "kind", "dcpp_mean"], ascending=[True, True, False])
    C.round(3).to_csv(out / "talk_best_candidates_BR_SN.csv", index=False)
    print(f"\nwrote {out}/talk_best_candidates_BR_SN.csv")


if __name__ == "__main__":
    main()
