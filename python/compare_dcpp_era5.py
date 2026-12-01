#!/usr/bin/env python3
"""Compare EC-Earth3 DCPP hindcast features against ERA5 features, per AOI.

Builds cropland-weighted admin-2 features for both sources through
`era5_features.py`, joins them on (adm2_id, harvest_year),
and reports how well each DCPP ensemble
member -- and the ensemble mean -- reproduces the ERA5 value for the same
region and season.

    stage 1 (already done)   daily per-pixel cubes + cropland weight tables
    stage 2+3 (this script)  era5_features.py -> features_admin2/*.parquet
    comparison (this script) join on (adm2_id, harvest_year) -> csv + json

The cropland GeoTIFF is NOT read here. It is consumed once at stage 1, where
`R/pixel-store.R` turns it into `grid/weights_{AOI}.parquet`
(`combined_weight = cropland_frac * coverage_frac`). Stages 2 and 3 read that
weight table, so the weighting is already baked into every value below. Each
source has its own table because the grids differ (ERA5 0.25 deg vs EC-Earth3
~0.7031 deg), which is why the two trees are siblings rather than shared.

Four correlations are reported per (AOI, feature, member):

  r_pooled    all (unit, year) pairs at once. INFLATED: units differ in mean
              climate, so a model that gets only the spatial pattern right
              scores well without any interannual skill. Reported for
              completeness, not as the skill number.
  r_anom      same pairs after removing each unit's own mean from both sides.
              This is the interannual signal -- the honest headline.
  r_anom_detr same, after removing each unit's own LINEAR TREND (not just its
              mean) from both sides. A shared warming trend makes r_anom high
              for temperature features without any year-to-year skill, and the
              yield experiment detrends its target, so only this part of the
              agreement can carry over to yield skill.
  r_time      per unit across years, then averaged over units. Same quantity as
              r_anom but unit-by-unit, so its spread shows whether skill is
              uniform or carried by a few units.
  r_space     per year across units, then averaged over years. Spatial pattern
              skill within a season.

Usage:
    python python/compare_dcpp_era5.py --aois ZM --harvest-years 2002-2022
    python python/compare_dcpp_era5.py --aois ZM,ET,BF --go
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from era5_features import (  # noqa: E402
    DEFAULT_FEATURES,
    DEFAULT_SLICE_POLICY,
    SLICE_POLICIES,
    lead_tag,
    parse_years,
    season_source_years,
)

FEATURES_SCRIPT = HERE / "era5_features.py"

# Defaults match the CRL machine's mount
DEFAULT_SHARE = "/mnt/CRL_storage/personal_folders/kdoerksen"
MODEL = "EC-Earth3" # default, will run with other models in the future as well

# Columns stage 3 writes as metadata; everything else in the parquet is a value.
# `n_blocks` is written by aggregate_blocks(); without it here it would be
# picked up as if it were a feature value.
META = {
    "adm2_id", "adm2", "adm1", "harvest_year", "hindcast_start",
    "forecast_year", "target_year", "season_start", "season_end", "n_blocks",
    "season_days", "dekads_before",
}

# aggregate_blocks() names its columns "{feature}_m01" .. "_mNN";
# aggregate_dekads() "{feature}_d00" .. "_dNN".
BLOCK_COL = re.compile(r"^(?P<base>.+)_[md]\d{2}$")

# Setting minimums of points to pool over
MIN_N_POOLED = 10
MIN_N_PER_GROUP = 4

# ============================== filepaths =============================

def _resolve_share(path: str) -> Path:
    """Accept either capitalisation of the CRL_storage mount."""
    p = Path(path)
    if p.exists():
        return p
    for cand in (Path(str(p).replace("/CRL_storage/", "/crl_storage/")),
                 Path(str(p).replace("/crl_storage/", "/CRL_storage/"))):
        if cand.exists():
            print(f"note: {p} not found, using {cand}")
            return cand
    raise SystemExit(
        f"share not found: {p}\n"
        f"Pass --share (or --era5-root/--dcpp-root/--root individually).\n"
        f"Mounted filesystems:\n  "
        + "\n  ".join(sorted(str(x) for x in Path("/mnt").glob("*")) or ["(nothing under /mnt)"])
    )


def era5_dir(era5_root: Path, aoi: str) -> Path:
    """run_cybench_era5.py writes each AOI to {out}/{AOI}."""
    return era5_root / aoi


def dcpp_dir(dcpp_root: Path, aoi: str, member: str) -> Path:
    """run-dcpp.sh writes {out}/{AOI}_processed_data/{MODEL}_{member}."""
    return dcpp_root / f"{aoi}_processed_data" / f"{MODEL}_{member}"


def discover_members(dcpp_root: Path, aoi: str) -> list[str]:
    """Members that actually have a stage-1 tree for this AOI."""
    base = dcpp_root / f"{aoi}_processed_data"
    if not base.is_dir():
        return []
    out = []
    for d in sorted(base.glob(f"{MODEL}_*")):
        if (d / "pixel_daily").is_dir() or (d / "grid").is_dir():
            out.append(d.name[len(MODEL) + 1:])
    return out


def discover_leads(dcpp_root: Path, aoi: str, members: list[str]) -> list[int]:
    """Lead times that actually have stage-1 output for this AOI.

    Stage 1 writes pixel_{tag}_{AOI}_fy{n}_s{year}.nc, so the leads present are
    readable off the filenames. Checked across every member and unioned: a lead
    processed for only some members is still worth comparing, and the per-member
    loop reports the gaps.

    Falls back to pixel_features/ when a tree has been cleaned of stage-1 cubes
    but keeps stage-2 output, which is a state a --stage=features rerun leaves.
    """
    leads: set[int] = set()
    for mem in members:
        base = dcpp_dir(dcpp_root, aoi, mem)
        for sub, pat in (("pixel_daily", f"pixel_*_{aoi}_fy*_s*.nc"),
                         ("pixel_features", f"features_{aoi}_fy*_s*.nc")):
            hits = list((base / sub).glob(pat)) if (base / sub).is_dir() else []
            for f in hits:
                m = re.search(r"_fy(\d+)_s\d+", f.name)
                if m:
                    leads.add(int(m.group(1)))
            if hits:
                break
    return sorted(leads)


def season_parquet(out_dir: Path, aoi: str, crop: str, forecast_year: int,
                   harvest_year: int, reduce: str, fixed_season: bool,
                   slice_policy: str = DEFAULT_SLICE_POLICY) -> Path:
    """Mirror of the filename stage_aggregate() builds in era5_features.py.

    Kept as one function so a change there is a single edit here, and verified
    by _load_side() which lists the directory when a file is missing. The lead
    token comes from era5_features.lead_tag() rather than being spelled again,
    because it now carries the slice policy as well as the lead.
    """
    fy_tag = lead_tag(forecast_year, slice_policy)
    tag = "fixed" if fixed_season else crop
    kind = reduce if reduce in ("blocks", "dekads") else "season"
    name = f"features_{aoi}_{tag}_{fy_tag}{kind}_{harvest_year}.parquet"
    return out_dir / "features_admin2" / name


# ================================ build variables =================================


# A DCPP hindcast file for initialisation s(Y) at lead F spans exactly
# 1 Nov (Y+F-1) to 31 Oct (Y+F) -- the same 365-day window at every lead. A
# season window that reaches outside it cannot be built from that file, and
# reaching into the neighbouring initialisation would splice a different
# forecast's weather into one feature row. So this is a property of the crop
# calendar, not something a rerun fixes.
DCPP_NOV1, DCPP_OCT31 = 305, 304


def calendar_fit(root: Path, crop: str, cy_country: str, season: str | None,
                 fy: int, slice_policy: str = DEFAULT_SLICE_POLICY) -> tuple[str, str]:
    """(verdict, detail) for this AOI's calendar at lead `fy` and this policy.

    Under fixed-init, stage 3 assembles a season from consecutive lead slices
    of ONE initialisation, so a season running past 31 Oct is fine -- it picks
    up lead fy+1. The one thing no lead can fix is a season that starts before
    its own initialisation: at fy=1 that needs lead 0, which does not exist, so
    those AOIs have no valid FY1 and must be run at a longer lead.

    Under newest-run that pre-initialisation window IS available -- as lead 1
    of the previous run -- so the same calendars that are impossible at FY1
    become fully coverable, which is the whole reason the policy exists.

    verdict is "ok", "needs-next-slice", or "impossible".
    """
    newest = slice_policy == "newest-run"
    if season:
        sos, eos = (float(x) for x in season.split(":"))
        if sos > eos and sos < DCPP_NOV1 and fy == 1 and not newest:
            return "impossible", (
                f"--season {season} starts at DOY {sos:.0f}, before 1 Nov, so at "
                f"FY1 it would need a lead-0 slice. Run this AOI at FY2 or later, "
                f"or at FY1 with --slice-policy newest-run.")
        return ("needs-next-slice" if eos > DCPP_OCT31 else "ok"), ""
    path = (root / "cy-bench" / "cybench-data" / crop / cy_country
            / f"crop_calendar_{crop}_{cy_country}.csv")
    if not path.exists():
        return "impossible", f"no crop calendar at {path}"
    c = pd.read_csv(path)
    if not {"sos", "eos"} <= set(c.columns):
        return "impossible", f"{path.name} lacks sos/eos"
    cross = c.sos > c.eos
    early = cross & (c.sos < DCPP_NOV1)       # starts before 1 Nov
    late = c.eos > DCPP_OCT31                 # ends after 31 Oct
    # Only refuse when a MAJORITY cannot be covered; stage 3 NaNs a minority of
    # outlier units and reports the count, which must not cost the whole AOI.
    if fy == 1 and early.mean() > 0.5 and not newest:
        return "impossible", (
            f"{int(early.sum())} of {len(c)} unit(s) sow before 1 Nov "
            f"(median sos DOY {c.loc[early, 'sos'].median():.0f}), so at FY1 the "
            f"season starts before the initialisation. No lead-0 slice exists. "
            f"Run this AOI at FY2+, at FY1 with --slice-policy newest-run, or "
            f"clamp with --season "
            f"{max(c.sos.quantile(0.10), DCPP_NOV1):.0f}:"
            f"{min(c.eos.quantile(0.90), DCPP_OCT31):.0f}.")
    need = []
    if fy == 1 and early.any():
        need.append(
            f"{int(early.sum())}/{len(c)} unit(s) sow before 1 Nov -> "
            + ("lead 1 of the previous initialisation, s{H-2}" if newest
               else "not coverable at FY1, will be NaN"))
    if late.any():
        need.append(f"{int(late.sum())} unit(s) harvest after 31 Oct -> lead {fy + 1}")
    if fy > 1 and early.any():
        need.append(f"{int(early.sum())} unit(s) sow before 1 Nov -> lead {fy - 1}")
    return ("needs-next-slice" if need else "ok"), "; ".join(need)


def years_spec(years: list[int]) -> str:
    """Compress a year list to the compact form era5_features.parse_years reads.

    [2002,2003,2004,2007] -> "2002-2004,2007". Gaps are preserved rather than
    spanned, which is the whole point: asking for a year with no cube on disk
    aborts the entire invocation and loses every other year with it.
    """
    out, i = [], 0
    while i < len(years):
        j = i
        while j + 1 < len(years) and years[j + 1] == years[j] + 1:
            j += 1
        out.append(str(years[i]) if j == i else f"{years[i]}-{years[j]}")
        i = j + 1
    return ",".join(out)


def available_years(out_dir: Path, aoi: str, source: str, fy: int,
                    wanted: list[int], stage: str) -> list[int]:
    """Source years that actually have stage-1 (or stage-2) output on disk.

    Mirrors era5_features.Layout.cube()/features() naming. A year absent from
    the archive is dropped here so it is never requested; era5_features then
    derives which harvest years remain fully covered and says how many it had
    to drop. Without this, one gap in the middle of a 21-year range is a hard
    SystemExit and the other 20 years are lost too.
    """
    cube_d, feat_d = out_dir / "pixel_daily", out_dir / "pixel_features"

    def cube(y):
        n = (f"era5_pixel_{aoi}_{y}.nc" if fy == 0
             else f"pixel_{source}_{aoi}_fy{fy}_s{y}.nc")
        return (cube_d / n).exists()

    def feat(y):
        n = f"features_{aoi}_{y}.nc" if fy == 0 else f"features_{aoi}_fy{fy}_s{y}.nc"
        return (feat_d / n).exists()

    if stage == "aggregate":          # stage 3 reads features, not cubes
        return [y for y in wanted if feat(y)]
    # stage 2 can be satisfied by either: a cube to compute from, or a feature
    # file an earlier run already wrote.
    return [y for y in wanted if cube(y) or feat(y)]


def build_cmd(a, aoi: str, source: str, out_dir: Path, forecast_year: int,
              source_years: list[int]) -> list[str]:
    cmd = [
        a.python, str(FEATURES_SCRIPT),
        f"--aoi={aoi}",
        f"--source={source}",
        f"--forecast-year={forecast_year}",
        f"--years={years_spec(source_years)}",
        f"--stage={a.stage}",
        f"--reduce={a.reduce}",
        f"--weight={a.weight}",
        f"--features={a.features}",
        f"--crop={a.crop}",
        f"--out={out_dir}",
        f"--root={a.root}",
    ]
    # cy-bench country code: defaults to the AOI tag, except CONUS which is US.
    cmd.append(f"--cy-country={a.cy_country or ('US' if aoi == 'CONUS' else aoi)}")
    # Only for a hindcast: era5_features.py refuses the flag at forecast year 0,
    # and the ERA5 side of every comparison is built at 0.
    if forecast_year and a.slice_policy != DEFAULT_SLICE_POLICY:
        cmd.append(f"--slice-policy={a.slice_policy}")
    if a.season:
        cmd.append(f"--season={a.season}")
    if a.reduce == "dekads":
        if a.dekads_before is not None:
            cmd.append(f"--dekads-before={a.dekads_before}")
        if a.max_dekads is not None:
            cmd.append(f"--max-dekads={a.max_dekads}")
    if a.reduce == "blocks":
        cmd.append(f"--block-days={a.block_days}")
        if a.n_blocks:
            cmd.append(f"--n-blocks={a.n_blocks}")
    for p in a.param or []:
        cmd.append(f"--param={p}")
    if a.overwrite:
        cmd.append("--overwrite")
    return cmd


def run_build(cmd: list[str], log: Path) -> bool:
    """Run one era5_features.py invocation"""
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", buffering=1) as fh:
        fh.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        fh.write(" ".join(cmd) + "\n")
        fh.flush()
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        print(f"    FAILED (rc={rc}) -- see {log}")
    return rc == 0


# ================================ load & join =================================


def value_columns(df: pd.DataFrame) -> list[str]:
    """Every column that is not metadata."""
    return [c for c in df.columns if c not in META]


def match_columns(df: pd.DataFrame, feats: list[str], reduce: str) -> list[str]:
    """Value columns in `df` that belong to the requested features.

    --reduce season gives one column per feature ("gdd"); --reduce blocks gives
    one per feature per season block ("gdd_m01" ... "gdd_m06"). Matching the
    bare feature name against a blocks file finds nothing, which is why this is
    resolved from the data rather than from the --features string.
    """
    vals = value_columns(df)
    if reduce not in ("blocks", "dekads"):
        return [c for c in vals if c in feats]
    out = []
    for c in vals:
        m = BLOCK_COL.match(c)
        if m and m.group("base") in feats:
            out.append(c)
    return out


def _load_side(out_dir: Path, aoi: str, crop: str, fy: int, years: list[int],
               reduce: str, fixed: bool, label: str,
               slice_policy: str = DEFAULT_SLICE_POLICY) -> pd.DataFrame:
    frames, missing = [], []
    for hy in years:
        p = season_parquet(out_dir, aoi, crop, fy, hy, reduce, fixed, slice_policy)
        if p.exists():
            frames.append(pd.read_parquet(p))
        else:
            missing.append(hy)
    if missing:
        have = sorted(x.name for x in (out_dir / "features_admin2").glob("*.parquet")) \
            if (out_dir / "features_admin2").is_dir() else []
        print(f"    {label}: missing {len(missing)} year(s): "
              f"{missing[0]}..{missing[-1]}" if len(missing) > 1
              else f"    {label}: missing {missing}")
        if not frames:
            print(f"      nothing loaded from {out_dir / 'features_admin2'}")
            if have:
                print(f"      directory holds: {', '.join(have[:6])}"
                      + (f" ... (+{len(have) - 6})" if len(have) > 6 else ""))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def pair_long(era5: pd.DataFrame, dcpp: pd.DataFrame, feats: list[str],
              member: str) -> pd.DataFrame:
    """Inner-join one member to ERA5 to (unit, year, feature) rows.
    """
    keys = ["adm2_id", "harvest_year"]
    e = era5[keys + feats].rename(columns={f: f"{f}__era5" for f in feats})
    d = dcpp[keys + feats].rename(columns={f: f"{f}__dcpp" for f in feats})
    j = e.merge(d, on=keys, how="inner")
    rows = []
    for f in feats:
        sub = j[keys + [f"{f}__era5", f"{f}__dcpp"]].copy()
        sub.columns = keys + ["era5", "dcpp"]
        sub["feature"] = f
        rows.append(sub)
    out = pd.concat(rows, ignore_index=True)
    out["member"] = member
    return out.dropna(subset=["era5", "dcpp"])


# ================================ statistics ==================================


def _r(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson r, NaN when either side is constant"""
    if len(x) < 2:
        return np.nan
    sx, sy = np.std(x), np.std(y)
    if sx == 0 or sy == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def _grouped_r(df: pd.DataFrame, by: str, xcol: str = "era5",
               ycol: str = "dcpp") -> tuple[float, float, int]:
    """Mean and sd of within-group r, plus the number of usable groups."""
    rs = []
    for _, g in df.groupby(by):
        if len(g) >= MIN_N_PER_GROUP:
            r = _r(g[xcol].to_numpy(dtype=float), g[ycol].to_numpy(dtype=float))
            if np.isfinite(r):
                rs.append(r)
    if not rs:
        return np.nan, np.nan, 0
    return float(np.mean(rs)), float(np.std(rs)), len(rs)


def add_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """Subtract each unit's own temporal mean from each side separately.

    Each source is centred on ITS OWN climatology, not on a shared one, so a
    constant offset between the two (DCPP's warm bias, say) cannot leak into
    any anomaly correlation. The bias is reported separately instead.
    """
    g = df.groupby("adm2_id")
    return df.assign(e_anom=df["era5"] - g["era5"].transform("mean"),
                     d_anom=df["dcpp"] - g["dcpp"].transform("mean"))


def detrended_anomalies(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Residuals from each unit's own OLS line in harvest_year, each side separately.

    Fitted per source for the same reason add_anomalies centres per source: a
    difference in trend between ERA5 and DCPP is a bias to report, not a
    shared signal to correlate. Units with fewer than MIN_N_PER_GROUP years
    have no meaningful trend and are left out (NaN).
    """
    e = np.full(len(df), np.nan)
    d = np.full(len(df), np.nan)
    pos = {k: i for i, k in enumerate(df.index)}
    for _, g in df.groupby("adm2_id"):
        if len(g) < MIN_N_PER_GROUP:
            continue
        t = g["harvest_year"].to_numpy(float)
        if np.ptp(t) == 0:
            continue
        idx = [pos[k] for k in g.index]
        for src, out in (("era5", e), ("dcpp", d)):
            v = g[src].to_numpy(float)
            out[idx] = v - np.polyval(np.polyfit(t, v, 1), t)
    return e, d


def yearly_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """One row per harvest year: the cross-unit (spatial) skill for that year.

    r_acc is the anomaly correlation coefficient in the forecast-verification
    sense: within a single year, correlate the two anomaly FIELDS across admin
    units. r_space is the same correlation on raw values, which is dominated by
    the shared climatological pattern and therefore nearly always high.
    """
    d = add_anomalies(df)
    rows = []
    for yr, g in d.groupby("harvest_year"):
        n = len(g)
        ok = n >= MIN_N_PER_GROUP
        e, p = g["era5"].to_numpy(float), g["dcpp"].to_numpy(float)
        rows.append({
            "harvest_year": int(yr),
            "n_units": int(n),
            "r_acc": _r(g["e_anom"].to_numpy(float), g["d_anom"].to_numpy(float)) if ok else np.nan,
            "r_space": _r(e, p) if ok else np.nan,
            "bias": float(np.mean(p - e)),
            "rmse": float(np.sqrt(np.mean((p - e) ** 2))),
            "era5_mean": float(np.mean(e)),
            "dcpp_mean": float(np.mean(p)),
            "era5_sd": float(np.std(e)),
            "dcpp_sd": float(np.std(p)),
        })
    return pd.DataFrame(rows)


def metrics(df: pd.DataFrame) -> dict:
    """All four correlations plus the error terms needed to interpret them."""
    e = df["era5"].to_numpy(dtype=float)
    d = df["dcpp"].to_numpy(dtype=float)
    out = {
        "n_pairs": int(len(df)),
        "n_units": int(df["adm2_id"].nunique()),
        "n_years": int(df["harvest_year"].nunique()),
        "era5_mean": float(np.mean(e)) if len(e) else np.nan,
        "dcpp_mean": float(np.mean(d)) if len(d) else np.nan,
        "era5_sd": float(np.std(e)) if len(e) else np.nan,
        "dcpp_sd": float(np.std(d)) if len(d) else np.nan,
    }
    if len(df) < MIN_N_POOLED:
        out.update(r_pooled=np.nan, r_anom=np.nan, r_anom_detr=np.nan,
                   bias=np.nan, mae=np.nan,
                   rmse=np.nan, sd_ratio_anom=np.nan, sd_ratio_raw=np.nan,
                   r_time=np.nan, r_time_sd=np.nan, n_units_scored=0,
                   r_space=np.nan, r_space_sd=np.nan, n_years_scored=0,
                   r_acc=np.nan, r_acc_sd=np.nan, n_years_acc=0)
        return out

    out["r_pooled"] = _r(e, d)
    # Anomalies: remove each unit's own mean from BOTH sides. What is left is
    # the interannual variation, which is what a decadal hindcast is judged on.
    anom = add_anomalies(df)
    ea = anom["e_anom"].to_numpy(dtype=float)
    da = anom["d_anom"].to_numpy(dtype=float)
    out["r_anom"] = _r(ea, da)
    et, dt = detrended_anomalies(df)
    ok = np.isfinite(et) & np.isfinite(dt)
    out["r_anom_detr"] = _r(et[ok], dt[ok]) if ok.sum() >= MIN_N_POOLED else np.nan
    out["bias"] = float(np.mean(d - e))
    out["mae"] = float(np.mean(np.abs(d - e)))
    out["rmse"] = float(np.sqrt(np.mean((d - e) ** 2)))
    # Dispersion on ANOMALIES. The raw ratio is dominated by between-unit
    # climatology -- on a panel where units differ in mean climate it sits at
    # ~1.0 however badly the hindcast's interannual amplitude is scaled, which
    # is the same reason r_pooled is uninformative. sd_ratio_anom is the one
    # that answers "is the hindcast underdispersed".
    out["sd_ratio_anom"] = (float(np.std(da) / np.std(ea))
                            if np.std(ea) > 0 else np.nan)
    out["sd_ratio_raw"] = (float(np.std(d) / np.std(e)) if np.std(e) > 0 else np.nan)
    # Within one unit, removing that unit's mean subtracts a constant, which
    # leaves correlation unchanged -- so r_time is already an anomaly
    # correlation and needs no separate raw/anomaly pair.
    rt, rts, nu = _grouped_r(df, "adm2_id")
    out.update(r_time=rt, r_time_sd=rts, n_units_scored=nu)
    # Within one YEAR the unit means differ across units, so raw and anomaly
    # versions are genuinely different quantities. Both are reported.
    rs, rss, ny = _grouped_r(df, "harvest_year")
    out.update(r_space=rs, r_space_sd=rss, n_years_scored=ny)
    ra, ras, nya = _grouped_r(anom, "harvest_year", "e_anom", "d_anom")
    out.update(r_acc=ra, r_acc_sd=ras, n_years_acc=nya)
    return out


def unit_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """One row per admin unit: that unit's own temporal skill across years.

    These are exactly the per-unit correlations that r_time averages over. The
    average hides where the skill sits, which is what a map is for. Note that
    within a single unit the raw and anomaly correlations are identical --
    removing that unit's mean subtracts a constant -- so one column suffices.
    """
    d = add_anomalies(df)
    rows = []
    for uid, g in d.groupby("adm2_id"):
        n = len(g)
        ok = n >= MIN_N_PER_GROUP
        e, p = g["era5"].to_numpy(float), g["dcpp"].to_numpy(float)
        ea, da = g["e_anom"].to_numpy(float), g["d_anom"].to_numpy(float)
        sd_e = float(np.std(ea))
        rows.append({
            "adm2_id": uid,
            "n_years": int(n),
            "r_time": _r(e, p) if ok else np.nan,
            "bias": float(np.mean(p - e)),
            "rmse": float(np.sqrt(np.mean((p - e) ** 2))),
            "sd_ratio_anom": (float(np.std(da) / sd_e) if ok and sd_e > 0 else np.nan),
            "era5_mean": float(np.mean(e)),
            "dcpp_mean": float(np.mean(p)),
        })
    return pd.DataFrame(rows)


def ensemble_mean(pairs: pd.DataFrame) -> pd.DataFrame:
    """Average the members, then compare. ERA5 is identical across members, so
    it is taken as the first value rather than averaged."""
    g = pairs.groupby(["adm2_id", "harvest_year", "feature"], as_index=False)
    out = g.agg(era5=("era5", "first"),
                dcpp=("dcpp", "mean"),
                n_members=("member", "nunique"))
    out["member"] = "ENSMEAN"
    return out


LEAD_COLUMNS = ["aoi", "member", "feature", "forecast_year", "slice_policy",
                "r_anom", "r_anom_detr", "r_time",
                "r_acc", "r_space", "r_pooled", "bias", "rmse", "sd_ratio_anom",
                "n_pairs", "n_units", "n_years"]


def order_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Headline metrics first, everything else after, nothing dropped."""
    return df[[c for c in LEAD_COLUMNS if c in df.columns]
              + [c for c in df.columns if c not in LEAD_COLUMNS]]


METRIC_NOTES = {
    "r_anom": "unit means removed from both sides; interannual skill (headline)",
    "r_anom_detr": "unit linear trends removed from both sides; interannual skill without shared trend",
    "r_time": "mean of per-unit temporal r; r_time_sd is its spread across units",
    "r_acc": "anomaly correlation coefficient: per-year cross-unit r on anomalies, averaged over years",
    "r_space": "per-year cross-unit r on RAW values, averaged; climatology-dominated",
    "r_pooled": "raw pooled r; inflated by between-unit climatology",
    "sd_ratio_anom": "sd(DCPP anom)/sd(ERA5 anom); <1 = underdispersed interannual amplitude",
    "sd_ratio_raw": "same on raw values; climatology-dominated, kept only for reference",
    "bias": "mean(DCPP - ERA5) in the feature's own units",
}


def write_aoi_outputs(aoi_out: Path, tag: str, rows: list[dict],
                      yearly: pd.DataFrame, byunit: pd.DataFrame,
                      pairs: pd.DataFrame, meta: dict,
                      failures: list) -> list[Path]:
    """One AOI's five tables, side by side with that AOI's logs."""
    aoi_out.mkdir(parents=True, exist_ok=True)
    summary = order_columns(pd.DataFrame(rows)).sort_values(["feature", "member"])
    csv_p = aoi_out / f"dcpp_era5_corr_{tag}.csv"
    json_p = aoi_out / f"dcpp_era5_corr_{tag}.json"
    year_p = aoi_out / f"dcpp_era5_year_{tag}.csv"
    unit_p = aoi_out / f"dcpp_era5_unit_{tag}.csv"
    pairs_p = aoi_out / f"dcpp_era5_pairs_{tag}.csv.gz"
    summary.to_csv(csv_p, index=False)
    if not yearly.empty:
        yearly.sort_values(["feature", "member", "harvest_year"]).to_csv(year_p, index=False)
    if not byunit.empty:
        byunit.sort_values(["feature", "member", "adm2_id"]).to_csv(unit_p, index=False)
    pairs.to_csv(pairs_p, index=False)
    with open(json_p, "w") as fh:
        json.dump({"run": meta, "metric_notes": METRIC_NOTES,
                   "failures": [{"aoi": x[0], "source": x[1], "why": x[2]}
                                for x in failures],
                   "results": json.loads(summary.to_json(orient="records"))},
                  fh, indent=2)
    out = [csv_p, json_p]
    if not yearly.empty:
        out.append(year_p)
    if not byunit.empty:
        out.append(unit_p)
    return out + [pairs_p]


# =================================== main =====================================


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Correlate DCPP hindcast features against ERA5, per AOI.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--aois", required=True, help="comma-separated AOI tags, e.g. ZM,ET")
    p.add_argument("--members", help="comma-separated DCPP members; default: discover")
    p.add_argument("--forecast-years", default=None,
                   help="comma-separated DCPP lead times, e.g. 1,2. "
                        "Default: every lead found in the DCPP tree.")
    p.add_argument("--forecast-year", type=int, default=None,
                   help="deprecated single-lead alias for --forecast-years")
    p.add_argument("--harvest-years", default="2002-2022",
                   help="HARVEST years to compare (source years are derived)")
    p.add_argument("--slice-policy", choices=list(SLICE_POLICIES),
                   default=DEFAULT_SLICE_POLICY,
                   help="how stage 3 assembles a season from the annual slices. "
                        "fixed-init: one initialisation, varying lead. newest-run: "
                        "each 12-month window from the newest run no newer than "
                        "s = H - FY, so a season sowing before 1 Nov is covered by "
                        "lead 1 of the previous initialisation instead of being NaN. "
                        "Applies to the DCPP side only; stage-3 files and the output "
                        "tables are tagged fy{FY}n_ so the policies never collide.")
    p.add_argument("--share", default=DEFAULT_SHARE,
                   help="base of the lab share; --era5-root/--dcpp-root/--root override")
    p.add_argument("--era5-root", help="default {share}/era5")
    p.add_argument("--dcpp-root", help="default {share}/dcpp")
    p.add_argument("--root", help="DATA root holding cy-bench (default {share})")
    p.add_argument("--out-dir", help="where to write csv/json (default {share}/comparisons)")
    p.add_argument("--features", default=",".join(DEFAULT_FEATURES))
    # No "daily": aggregate_daily() emits one row per unit per DAY, keyed on
    # date with no harvest_year column, so it cannot be joined per region-year.
    p.add_argument("--reduce", choices=["season", "blocks", "dekads"], default="season")
    p.add_argument("--dekads-before", type=int, default=None,
                   help="--reduce dekads: pre-sowing dekads (era5_features default 3)")
    p.add_argument("--max-dekads", type=int, default=None,
                   help="--reduce dekads: dekads from sowing (era5_features default 24)")
    p.add_argument("--weight", default="cropland", choices=["cropland", "area", "none"])
    p.add_argument("--crop", default="maize")
    p.add_argument("--cy-country", help="cy-bench country code (default: the AOI tag)")
    p.add_argument("--season", metavar="SOS:EOS", help="fixed window, bypass the calendar")
    p.add_argument("--block-days", type=int, default=30)
    p.add_argument("--n-blocks", type=int, default=None)
    p.add_argument("--param", action="append", metavar="FEAT.arg=value")
    p.add_argument("--stage", choices=["features", "aggregate", "both"], default="both")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--skip-build", action="store_true",
                   help="only read existing parquets and correlate")
    p.add_argument("--build-only", action="store_true",
                   help="run the era5_features.py builds and stop: no join, no "
                        "correlations. For --reduce dekads on large AOIs, where "
                        "the long pairs table is ~27x the season one (BR: "
                        "~127M rows, several GB in memory)")
    p.add_argument("--overwrite", action="store_true", help="rebuild stage 2/3 outputs")
    p.add_argument("--tag", default=None, help="suffix for the output filenames")
    p.add_argument("--go", action="store_true", help="without this, print the plan and exit")
    a = p.parse_args(argv)
    if a.build_only and a.skip_build:
        p.error("--build-only and --skip-build are opposites; pass one")

    share = _resolve_share(a.share)
    era5_root = Path(a.era5_root) if a.era5_root else share / "era5"
    dcpp_root = Path(a.dcpp_root) if a.dcpp_root else share / "dcpp"
    a.root = str(a.root or share)
    out_dir = Path(a.out_dir) if a.out_dir else share / "comparisons"

    aois = [x.strip() for x in a.aois.split(",") if x.strip()]
    feats = [x.strip() for x in a.features.split(",") if x.strip()]
    fixed = bool(a.season)

    # era5_features.parse_years handles "2002-2022", "2002,2005", and mixtures.
    # int("2002,2005") used to raise a bare ValueError here.
    harvest_years = parse_years(a.harvest_years)
    if not harvest_years:
        raise SystemExit(f"--harvest-years parsed to nothing: {a.harvest_years!r}")
    if a.forecast_year is not None:          # deprecated alias wins if given
        a.forecast_years = str(a.forecast_year)
    fy_list = parse_years(a.forecast_years) if a.forecast_years else None
    if fy_list is not None:
        if not fy_list:
            raise SystemExit(f"--forecast-years parsed to nothing: {a.forecast_years!r}")
        if min(fy_list) < 1:
            raise SystemExit(
                f"lead times must be >= 1 for a hindcast (got {sorted(fy_list)}).\n"
                "At 0 the DCPP outputs would take the observed naming convention "
                "and collide with the ERA5 tree's filenames.")

    # Source years each side needs. era5_features.py takes SOURCE years and
    # derives the harvest years itself, so these only have to be a superset.
    era5_src = sorted({y for h in harvest_years for y in season_source_years(h, 0)})
    def src_for(fy):
        return sorted({y for h in harvest_years
                       for y in season_source_years(h, fy, a.slice_policy)})

    print("=" * 78)
    print("DCPP vs ERA5 -- cropland-weighted admin-2 features")
    print("=" * 78)
    print(f"  ERA5 tree   : {era5_root}/{{AOI}}")
    print(f"  DCPP tree   : {dcpp_root}/{{AOI}}_processed_data/{MODEL}_{{member}}")
    print(f"  data root   : {a.root}  (cy-bench crop calendar)")
    print(f"  out         : {out_dir}")
    print(f"  harvest yrs : {harvest_years[0]}-{harvest_years[-1]} ({len(harvest_years)})")
    print(f"  ERA5 source : {era5_src[0]}-{era5_src[-1]}")
    print(f"  DCPP leads  : "
          + (", ".join(f"FY{f}" for f in fy_list) if fy_list is not None
             else "discovered per AOI from the DCPP tree"))
    print(f"  slice policy: {a.slice_policy}"
          + ("   (stage 3 reads lead 1 of s{H-FY-1} for the pre-season window; "
             "outputs tagged fy{FY}n_)" if a.slice_policy == "newest-run" else
             "   (one initialisation per season)"))
    print(f"  features    : {','.join(feats)}   reduce={a.reduce} weight={a.weight}")
    print()

    plan, failures = [], []
    for aoi in aois:
        cc = a.cy_country or ("US" if aoi == "CONUS" else aoi)
        mems = ([x.strip() for x in a.members.split(",")] if a.members
                else discover_members(dcpp_root, aoi))
        if not mems:
            print(f"  {aoi}: no DCPP members found under "
                  f"{dcpp_root / (aoi + '_processed_data')} -- skipping")
            continue
        e_dir = era5_dir(era5_root, aoi)
        if not e_dir.is_dir():
            print(f"  {aoi}: no ERA5 tree at {e_dir} -- skipping")
            continue
        fys_all = fy_list if fy_list is not None else discover_leads(dcpp_root, aoi, mems)
        fys, notes = [], []
        for fy in fys_all:
            verdict, detail = calendar_fit(Path(a.root), a.crop, cc, a.season, fy,
                                           a.slice_policy)
            if verdict == "impossible":
                print(f"  {aoi} FY{fy}: SKIPPED -- {detail}")
                failures.append((aoi, f"calendar FY{fy}", detail))
                continue
            if verdict == "needs-next-slice":
                # `detail` names the run each extra slice comes from, which is
                # the same initialisation under fixed-init but the PREVIOUS one
                # for the pre-season window under newest-run at FY1. So the
                # prefix must not claim either.
                notes.append(f"FY{fy} season spans more than one 12-month "
                             f"slice: {detail}")
            fys.append(fy)
        if not fys:
            print(f"  {aoi}: no fy*_s* files under "
                  f"{dcpp_dir(dcpp_root, aoi, mems[0])} -- skipping "
                  f"(run run-dcpp.sh, or pass --forecast-years)")
        else:
            plan.append((aoi, mems, fys))
            print(f"  {aoi}: {len(mems)} member(s): {', '.join(mems)}"
                  f"   leads: {', '.join(f'FY{f}' for f in fys)}"
                  + ("" if fy_list is not None else "  (discovered)"))
        # After the AOI's own line, and tagged with it: printed first, they
        # read as belonging to the AOI ABOVE (BR's notes appeared under SN).
        for n in notes:
            print(f"      {aoi} note: {n}")
    if not plan:
        raise SystemExit("nothing to do")

    n_builds = sum(1 + len(m) * len(f) for _, m, f in plan)
    print(f"\n  {len(plan)} AOI(s), {n_builds} era5_features.py invocation(s)")
    # Echo the exact commands: this is the thing worth reviewing before a long
    # run, and reconstructing it from the flags above is error-prone.
    aoi0, mems0, fys0 = plan[0]
    print("\n  commands (first AOI shown; one per source):")
    print("    " + " ".join(build_cmd(a, aoi0, "ERA5", era5_dir(era5_root, aoi0), 0, era5_src)))
    print("    " + " ".join(build_cmd(a, aoi0, f"{MODEL}_{mems0[0]}",
                                      dcpp_dir(dcpp_root, aoi0, mems0[0]),
                                      fys0[0], src_for(fys0[0]))))
    if not a.go:
        print("\n  dry run -- add --go to execute")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows, written = [], []
    for aoi, mems, fys in plan:
        print(f"\n--- {aoi} ---")
        e_dir = era5_dir(era5_root, aoi)
        # One directory per AOI, holding that AOI's tables and its build logs.
        # report_dcpp_era5.py reads the same layout back by AOI name.
        aoi_out = out_dir / aoi
        (aoi_out / "logs").mkdir(parents=True, exist_ok=True)

        # ERA5 is lead-independent: built and loaded ONCE per AOI, then reused
        # for every lead. Rebuilding it per lead would spawn a process per lead
        # that does nothing but print "exists, skipping".
        if not a.skip_build:
            have_e = available_years(e_dir, aoi, "ERA5", 0, era5_src, a.stage)
            gaps = sorted(set(era5_src) - set(have_e))
            if gaps:
                print(f"    ERA5: {len(gaps)} source year(s) absent from the "
                      f"archive, skipped: {years_spec(gaps)}")
            if not have_e:
                print(f"    ERA5: no source years present under {e_dir} -- skipping AOI")
                failures.append((aoi, "ERA5", "no source years on disk"))
                continue
            print(f"  building ERA5 features ({years_spec(have_e)}) ...")
            cmd = build_cmd(a, aoi, "ERA5", e_dir, 0, have_e)
            if not run_build(cmd, aoi_out / "logs" / f"{aoi}_ERA5.log"):
                failures.append((aoi, "ERA5", "build"))
                continue

        if a.build_only:
            for fy in fys:
                a.forecast_year = fy
                dcpp_src = src_for(fy)
                for mem in mems:
                    source = f"{MODEL}_{mem}"
                    d_dir = dcpp_dir(dcpp_root, aoi, mem)
                    have_d = available_years(d_dir, aoi, source, fy, dcpp_src, a.stage)
                    if not have_d:
                        print(f"      {source} FY{fy}: no initialisations present -- skipping")
                        failures.append((aoi, f"{source} FY{fy}", "no source years on disk"))
                        continue
                    print(f"      building {source} FY{fy} ({years_spec(have_d)}) ...", flush=True)
                    cmd = build_cmd(a, aoi, source, d_dir, fy, have_d)
                    if not run_build(cmd, aoi_out / "logs" /
                                     f"{aoi}_{source}_{lead_tag(fy, a.slice_policy).rstrip('_')}.log"):
                        failures.append((aoi, f"{source} FY{fy}", "build"))
            continue

        era5 = _load_side(e_dir, aoi, a.crop, 0, harvest_years, a.reduce, fixed,
                          f"{aoi}/ERA5")
        if era5.empty:
            failures.append((aoi, "ERA5", "no output"))
            continue
        have = match_columns(era5, feats, a.reduce)
        base = {BLOCK_COL.match(c).group("base") if BLOCK_COL.match(c) else c
                for c in have}
        if base != set(feats):
            print(f"    note: ERA5 lacks {sorted(set(feats) - base)} "
                  f"-- rerun with --overwrite to widen stage 2")
        if not have:
            failures.append((aoi, "ERA5", "no requested features"))
            continue
        print(f"    ERA5: {len(era5)} rows, {era5.adm2_id.nunique()} units, "
              f"{era5.harvest_year.nunique()} years")

        for fy in fys:
            a.forecast_year = fy          # build_cmd reads this
            dcpp_src = src_for(fy)
            tag = a.tag or (f"{lead_tag(fy, a.slice_policy)}{a.reduce}_"
                            f"{harvest_years[0]}-{harvest_years[-1]}")
            print(f"  -- FY{fy}  (initialisations s{dcpp_src[0]}-{dcpp_src[-1]}) --")

            aoi_pairs = []
            for mem in mems:
                source = f"{MODEL}_{mem}"
                d_dir = dcpp_dir(dcpp_root, aoi, mem)
                label = f"{source} FY{fy}"
                if not a.skip_build:
                    have_d = available_years(d_dir, aoi, source, fy, dcpp_src, a.stage)
                    gaps = sorted(set(dcpp_src) - set(have_d))
                    if gaps:
                        print(f"      {label}: {len(gaps)} initialisation(s) absent, "
                              f"skipped: s{years_spec(gaps)}")
                    if not have_d:
                        print(f"      {label}: no initialisations present -- skipping")
                        failures.append((aoi, label, "no source years on disk"))
                        continue
                    cmd = build_cmd(a, aoi, source, d_dir, fy, have_d)
                    if not run_build(cmd, aoi_out / "logs" /
                                     f"{aoi}_{source}_{lead_tag(fy, a.slice_policy).rstrip('_')}.log"):
                        failures.append((aoi, label, "build"))
                        continue
                dcpp = _load_side(d_dir, aoi, a.crop, fy, harvest_years,
                                  a.reduce, fixed, f"{aoi}/{source}/FY{fy}",
                                  a.slice_policy)
                if dcpp.empty:
                    failures.append((aoi, label, "no output"))
                    continue
                usable = [c for c in have if c in value_columns(dcpp)]
                if not usable:
                    failures.append((aoi, label, "no shared features"))
                    continue
                pr = pair_long(era5, dcpp, usable, mem)
                if pr.empty:
                    failures.append((aoi, label, "empty join"))
                    continue
                dropped = era5.adm2_id.nunique() - pr.adm2_id.nunique()
                print(f"      {source}: {len(pr)} paired values, "
                      f"{pr.adm2_id.nunique()} units"
                      + (f" ({dropped} ERA5 unit(s) absent from DCPP)"
                         if dropped > 0 else ""))
                aoi_pairs.append(pr)

            if not aoi_pairs:
                continue
            pairs = pd.concat(aoi_pairs, ignore_index=True)
            pairs.insert(0, "aoi", aoi)
            ens = ensemble_mean(pairs.drop(columns="aoi"))
            ens.insert(0, "aoi", aoi)
            # Pairs are written per (AOI, lead) below, so nothing accumulates
            # across AOIs: a 10-member x 21-year x 1900-unit AOI is millions
            # of rows on its own.
            both = pd.concat([pairs, ens], ignore_index=True)

            rows, yrows, urows = [], [], []
            for member, mdf in both.groupby("member"):
                for feat, fdf in mdf.groupby("feature"):
                    key = {"aoi": aoi, "member": member, "feature": feat,
                           "forecast_year": fy}
                    rec = dict(key, slice_policy=a.slice_policy, reduce=a.reduce,
                               weight=a.weight, crop=a.crop)
                    if member == "ENSMEAN":
                        rec["n_members"] = int(fdf["n_members"].max())
                    rec.update(metrics(fdf))
                    rows.append(rec)
                    ym = yearly_metrics(fdf)
                    for k, v in reversed(list(key.items())):
                        ym.insert(0, k, v)
                    # The policy is in the filename too, but the report filters on
                    # this column; without it these tables vanished under newest-run.
                    ym.insert(len(key), "slice_policy", a.slice_policy)
                    yrows.append(ym)
                    um = unit_metrics(fdf)
                    for k, v in reversed(list(key.items())):
                        um.insert(0, k, v)
                    # The policy is in the filename too, but the report filters on
                    # this column; without it these tables vanished under newest-run.
                    um.insert(len(key), "slice_policy", a.slice_policy)
                    urows.append(um)
            all_rows.extend(rows)
            yearly = pd.concat(yrows, ignore_index=True) if yrows else pd.DataFrame()
            byunit = pd.concat(urows, ignore_index=True) if urows else pd.DataFrame()

            meta = dict(
                created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), argv=sys.argv,
                model=MODEL, aoi=aoi, members=mems, forecast_year=fy,
                slice_policy=a.slice_policy,
                harvest_years=[harvest_years[0], harvest_years[-1]],
                era5_source_years=[era5_src[0], era5_src[-1]],
                dcpp_source_years=[dcpp_src[0], dcpp_src[-1]],
                features_requested=feats, compared_columns=sorted(set(have)),
                # Explicit, because gaps in either archive silently shrink this
                # and "n_years" alone does not say WHICH years were compared.
                compared_harvest_years=sorted(int(y) for y in pairs.harvest_year.unique()),
                reduce=a.reduce, weight=a.weight, crop=a.crop,
                era5_dir=str(e_dir), dcpp_root=str(dcpp_root), data_root=a.root,
            )
            paths = write_aoi_outputs(aoi_out, tag, rows, yearly, byunit, both, meta,
                                      [f for f in failures if f[0] == aoi])
            written.extend(paths)
            for q in paths:
                print(f"      -> {q.name}")

    if a.build_only:
        print(f"\nbuild-only: {len(failures)} failure(s)"
              + "".join(f"\n  {x}" for x in failures)
              + f"\nlogs in {out_dir}/{{AOI}}/logs; no comparison run")
        return 1 if failures else 0
    if not all_rows:
        raise SystemExit("no comparable data produced -- see the logs in "
                         f"{out_dir / 'logs'}")

    summary = pd.DataFrame(all_rows)
    summary = order_columns(summary).sort_values(["aoi", "feature", "member"])

    print("\n" + "=" * 78)
    print(f"wrote {len(written)} file(s) under {out_dir}/<AOI>/")
    print(f"report with: python python/report_dcpp_era5.py --dir {out_dir} "
          f"--aois {','.join(aoi for aoi, _, _ in plan)}")
    if failures:
        print(f"\n{len(failures)} failure(s):")
        for a_, s, w in failures:
            print(f"  {a_:6} {s:24} {w}")
    show = ["aoi", "member", "feature", "r_anom", "r_time", "r_space",
            "r_pooled", "bias", "sd_ratio_anom", "n_pairs"]
    print("\nr_anom is the headline; r_pooled is climatology-inflated by design:")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(summary[[c for c in show if c in summary.columns]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
