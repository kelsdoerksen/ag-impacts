#!/usr/bin/env python
"""
The cross-AOI experiment suite: every AOI x climate arm x covariate set x
target x model, run through run_yield_experiment.py, resumable, with a
collector that rescores ERA5 and every DCPP lead on the SAME rows.

    arms       era5 (observed, the ceiling) | fy1 (newest-run) | fy2 | fy3
    covariates clim (climate only) | ndvi (+ previous-season NDVI and fPAR)
    targets    yield | anomaly | delta5 (% change vs t-5) | z5 (z vs t-7..t-3)
               | direction (vs t-3 and t-5)
    models     rf gbm xgb ridge enet; direction: rf gbm xgb logreg
    split      leave-one-year-out, harvest years 2003-2022, --detrend

Four modes, in the order you use them:

    # 1. the grid, the arithmetic, and what is already done      (seconds)
    python python/run_experiment_suite.py --share $S

    # 2. assemble every AOI x arm x covariate design matrix once, without
    #    fitting anything. Catches a missing stage-3 store before a multi-day
    #    run rather than 600 jobs into it.                          (minutes)
    python python/run_experiment_suite.py --share $S --preflight

    # 3. run it. Resumable: a finished job is never re-run, a failed one is
    #    logged and stepped over, and retried on the next invocation.
    python python/run_experiment_suite.py --share $S --go

    # 4. tidy tables for plotting: overall, by year, by unit (maps)
    python python/run_experiment_suite.py --share $S --collect

WHY THE SETTINGS ARE WHAT THEY ARE

* Harvest years 2003-2022, not 2000-2022. DCPP initialisations cover
  s2000-s2022. FY1 under newest-run reads fy1_s{H-2}, so H >= 2002; FY3 reads
  s{H-3}, so H >= 2003. Every arm is scored on the same 20 years, or the lead
  comparison is partly a comparison of years.
* The reference for delta / z5 / direction is FIXED across leads (t-5, t-3,
  t-3 & t-5) rather than max(1, F): with the default, the target itself gets
  harder as the lead grows, and "harder question" would read as "worse
  forecast". t-3 is the shortest reference valid at FY3.
* NDVI/fPAR at lag 1 in every arm. That postdates the FY2/FY3 issue date (the
  runner notes it), but it holds the covariates identical across arms, so the
  climate source stays the only thing that differs. The clim arm is the
  issue-date-honest one.
* --yield-shift BR=-1 (docs/brazil-harvest-year-offset.md).

THE HEADLINE METRIC is r2_anom = 1 - SSE/SSE_clim: the share of each unit's
interannual variance about its own training-only trend that the model explains
(= 1 - (1 - skill)^2). Not `r2`, which is ~0.85 for any model because it
counts the between-district map. Direction runs report hss / bacc instead.

PARALLELISM. rf, xgb, enet and logreg already use every core; sklearn gbm is
single-threaded. So run two tmux sessions rather than one wide pool:

    --models gbm --jobs 8 --threads 1                 # many single-core fits
    --models rf,xgb,ridge,enet,logreg --jobs 1        # one wide fit at a time

Both write the same ledger ({out}/_suite/jobs/*.json); give them disjoint
--models and they never collide.

GRID v2 (--grid v2): ENSEMBLES, PROBABILITIES, WINDOWS, TABPFN

    arms       era5 | fy1 fy2 fy3 (ensemble-mean INPUTS, as above)
               | fy1m fy2m fy3m   (dcpp:members, one model per member, the
                                   forecast = mean of member OUTPUTS)
    targets    anomaly_p  anomaly + tercile probabilities (--prob)
               tercile    below / near / above classifier, probabilistic
               mean3      anomaly of the 3-year mean H..H+2 (--window 3),
                          era5 / fy1 / fy1m only: leads 1-3 are on disk,
                          a fy2 window would need leads 2-4.
    models     ridge, tabpfn (regression); logreg, tabpfn (tercile).
               xgb is opt-in (--models): with members and dressing it is
               ~50 fits per fold.

    The comparison the member arms exist for is fyNm vs fyN on matched rows:
    average-the-inputs vs average-the-outputs, scored by r2_anom AND rpss.
    TabPFN needs `pip install "tabpfn>=6.4,<7"` in the same env; it is pinned
    to the open v2 weights in models.TabPFNModel.

    python python/run_experiment_suite.py --grid v2 --share $S            # plan
    python python/run_experiment_suite.py --grid v2 --share $S --preflight
    python python/run_experiment_suite.py --grid v2 --share $S --go
    python python/run_experiment_suite.py --grid v2 --share $S --collect
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUNNER = HERE / "run_yield_experiment.py"
sys.path.insert(0, str(HERE))

# ================================ the grid ================================

AOIS = ["US", "FR", "HU", "RO", "SN", "ML", "BF", "ET", "ZM", "AR", "BR", "MG"]
YEARS = "2003-2022"

# source / lead / slice policy per arm. fy1 is arm D (docs/dcpp-forecast-arms.md):
# same 1 Nov (H-1) issue date as plain FY1, whole season at lead 1, AR and ET
# buildable. newest-run is a no-op from F=2 but changes the store tag (fy3n_),
# so fy3's policy must match how its stage-3 store was built -- preflight says.
ARMS = {
    "era5": {"source": "era5", "fy": 0, "policy": None},
    "fy1": {"source": "dcpp:ens", "fy": 1, "policy": "newest-run"},
    "fy2": {"source": "dcpp:ens", "fy": 2, "policy": "fixed-init"},
    "fy3": {"source": "dcpp:ens", "fy": 3, "policy": "newest-run"},
    # Per-member ensembles: same stores, members kept apart (grid v2).
    "fy1m": {"source": "dcpp:members", "fy": 1, "policy": "newest-run",
             "member_train": "separate"},
    "fy2m": {"source": "dcpp:members", "fy": 2, "policy": "fixed-init",
             "member_train": "separate"},
    "fy3m": {"source": "dcpp:members", "fy": 3, "policy": "newest-run",
             "member_train": "separate"},
}

# Months from the 1 Nov initialisation to median sowing, per lead
# (docs/dcpp-forecast-arms.md). Plot skill against THIS, not against "FY":
# FY1 alone spans 0.6-7.9 months across AOIs. Negative = initialised after
# sowing (AR, ET at FY1).
MONTHS_TO_SOWING = {
    "AR": (-1.0, 11.0, 23.0), "BF": (7.2, 19.2, 31.2), "BR": (1.9, 13.9, 25.9),
    "ET": (-3.7, 8.3, 20.4), "FR": (5.4, 17.4, 29.4), "HU": (5.7, 17.7, 29.7),
    "MG": (0.8, 12.8, 24.9), "ML": (7.2, 19.2, 31.2), "RO": (5.9, 17.9, 29.9),
    "SN": (7.9, 19.9, 31.9), "US": (5.7, 17.7, 29.7), "ZM": (0.6, 12.6, 24.6),
}

COVSETS = {
    "clim": [],
    "ndvi": ["--add", "ndvi,fpar", "--phenology-lag", "1"],
}

TARGETS = {
    "yield":     ["--target", "yield"],
    "anomaly":   ["--target", "anomaly"],
    "delta5":    ["--target", "delta", "--target-lags", "5", "--pct"],
    "z5":        ["--target", "zscore", "--z-window", "5", "--target-lags", "3"],
    "direction": ["--target", "direction", "--target-lags", "3,5"],
    # grid v2
    "anomaly_p": ["--target", "anomaly", "--prob"],
    "tercile":   ["--target", "tercile"],
    "mean3":     ["--target", "anomaly", "--window", "3", "--prob"],
}
REG_MODELS = ["rf", "gbm", "xgb", "ridge", "enet", "mlp", "tabpfn"]
# ridge / enet are least-squares only; logreg is the linear classifier.
DIR_MODELS = ["rf", "gbm", "xgb", "mlp", "logreg", "tabpfn"]
CLASSIFY_TARGETS = {"direction", "tercile"}

# Each grid's defaults; every one can still be overridden on the command line.
GRIDS = {
    "agu2026": {"arms": ["era5", "fy1", "fy2", "fy3"],
                "covs": ["clim", "ndvi"],
                "targets": ["yield", "anomaly", "delta5", "z5", "direction"],
                "models": ["rf", "gbm", "xgb", "ridge", "enet", "logreg"]},
    "v2": {"arms": ["era5", "fy1", "fy1m", "fy2", "fy2m", "fy3", "fy3m"],
           "covs": ["clim"],
           "targets": ["anomaly_p", "tercile", "mean3"],
           "models": ["ridge", "logreg", "tabpfn"]},
}
# mean3 reads leads F..F+2 of one initialisation; only leads 1-3 are built.
WINDOW_ARMS = {"era5", "fy1", "fy1m"}

YIELD_SHIFT = {"BR": -1}

# AOIs whose FY3 season reaches lead 4, which was not built as of 2026-11-04.
NEEDS_LEAD4 = {"AR", "BF", "ET", "FR", "ML", "RO", "SN", "US"}


@dataclass(frozen=True)
class Job:
    aoi: str
    arm: str
    cov: str
    target: str
    model: str

    @property
    def key(self) -> str:
        return f"{self.aoi}__{self.cov}__{self.target}__{self.model}__{self.arm}"


def arm_args(arm: str) -> list[str]:
    a = ARMS[arm]
    out = ["--source", a["source"], "--forecast-year", str(a["fy"])]
    if a["policy"]:
        out += ["--slice-policy", a["policy"]]
    if a.get("member_train"):
        out += ["--member-train", a["member_train"]]
    return out


def job_argv(j: Job, a) -> list[str]:
    py = a.tabpfn_python if j.model == "tabpfn" else a.python
    argv = [py, str(RUNNER), "--aois", j.aoi, *arm_args(j.arm),
            *TARGETS[j.target], "--model", j.model, *COVSETS[j.cov],
            "--detrend", "--loo", "--years", a.years,
            "--share", str(a.share), "--out-dir", str(a.out),
            "--tag", f"{a.suite}-{j.cov}", "--seed", str(a.seed), "--go"]
    if j.aoi in YIELD_SHIFT:
        argv += ["--yield-shift", f"{j.aoi}={YIELD_SHIFT[j.aoi]}"]
    for m_, extra in a.runner_args.items():
        if m_ == j.model or m_ == "*":
            argv += extra
    for flag in ("era5_root", "dcpp_root", "targets_root"):
        if getattr(a, flag):
            argv += [f"--{flag.replace('_', '-')}", getattr(a, flag)]
    return argv


def build_jobs(a) -> list[Job]:
    jobs = []
    # Arms innermost: the four arms of one combination finish together, so a
    # partly-run suite already holds complete ERA5-vs-DCPP comparisons.
    for aoi in a.aois:
        for cov in a.covs:
            for tgt in a.targets:
                models = DIR_MODELS if tgt in CLASSIFY_TARGETS else REG_MODELS
                for m in [m for m in models if m in a.models]:
                    for arm in a.arms:
                        if tgt == "mean3" and arm not in WINDOW_ARMS:
                            continue
                        if tgt == "direction" and arm.endswith("m"):
                            continue
                        jobs.append(Job(aoi, arm, cov, tgt, m))
    return jobs


# ================================ the ledger ================================

def ledger_dir(a) -> Path:
    return Path(a.out) / "_suite"


def read_entry(a, j: Job) -> dict | None:
    p = ledger_dir(a) / "jobs" / f"{j.key}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError:
        return None


# A run only counts as done if its run_meta.json carries these stamps. Lets a
# fix to a model invalidate its earlier runs without touching the ledger:
# logreg chose C by ROW folds until 2026-12-02 (models.GroupedLogRegCV).
REQUIRED_META = {"logreg": ("logreg_cv", "grouped-years")}


def is_done(a, j: Job) -> bool:
    e = read_entry(a, j)
    if not (e and e.get("status") == "ok"
            and (Path(e["run_dir"]) / "metrics_overall.csv").exists()):
        return False
    need = REQUIRED_META.get(j.model)
    if need:
        try:
            meta = json.loads((Path(e["run_dir"]) / "run_meta.json").read_text())
        except (OSError, json.JSONDecodeError):
            return False
        return meta.get(need[0]) == need[1]
    return True


WROTE = re.compile(r"wrote \d+ file\(s\) to (.+?)\s*$")


def run_job(a, j: Job) -> dict:
    led = ledger_dir(a)
    log = led / "logs" / f"{j.key}.log"
    argv = job_argv(j, a)
    env = dict(os.environ)
    if a.threads:
        for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                  "LOKY_MAX_CPU_COUNT"):
            env[v] = str(a.threads)
    t0 = time.time()
    with open(log, "w") as fh:
        fh.write("$ " + " ".join(argv) + "\n\n")
        fh.flush()
        rc = subprocess.run(argv, stdout=fh, stderr=subprocess.STDOUT,
                            env=env, cwd=HERE.parent).returncode
    secs = time.time() - t0
    lines = log.read_text(errors="replace").splitlines()
    run_dir = next((m.group(1) for ln in reversed(lines)
                    if (m := WROTE.search(ln))), None)
    ok = rc == 0 and run_dir and (Path(run_dir) / "metrics_overall.csv").exists()
    entry = {"key": j.key, **j.__dict__, "status": "ok" if ok else "failed",
             "returncode": rc, "run_dir": run_dir, "seconds": round(secs, 1),
             "log": str(log), "argv": argv[1:],
             "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    if not ok:
        entry["error_tail"] = lines[-12:]
    (led / "jobs" / f"{j.key}.json").write_text(json.dumps(entry, indent=2))
    return entry


def headline(entry: dict) -> str:
    try:
        m = pd.read_csv(Path(entry["run_dir"]) / "metrics_overall.csv")
    except Exception:
        return ""
    r = m.iloc[0]
    if "hss" in m.columns and "skill" not in m.columns and "rpss" not in m.columns:
        return "  ".join(f"{s}: hss={x.hss:+.3f}" for s, x in
                         m.set_index("scope").iterrows())
    if "skill" not in m.columns:                           # tercile
        return f"rpss={r['rpss']:+.3f}  bss_below={r['bss_below']:+.3f}"
    out = f"r2_anom={1 - (1 - r['skill']) ** 2:+.3f}  r_anom={r['r_anom']:+.3f}"
    if "rpss" in m.columns:
        out += f"  rpss={r['rpss']:+.3f}"
    return out


# ================================ plan ================================

def harvest_note(arm: str) -> str:
    a = ARMS[arm]
    if a["fy"] == 0:
        return "ERA5 season of H"
    if a.get("member_train"):
        return f"as fy{a['fy']}, members kept apart ({a['member_train']})"
    F = a["fy"]
    if a["policy"] == "newest-run" and F == 1:
        return "fy1_s{H-2} + fy1_s{H-1} + fy2_s{H-1}  (needs H >= 2002)"
    return f"leads {F - 1 or 1}..{F + 1} of s{{H-{F}}}  (needs H >= {2000 + F})"


def plan(a, jobs: list[Job]) -> None:
    done = sum(is_done(a, j) for j in jobs)
    failed = sum(1 for j in jobs if (e := read_entry(a, j)) and e["status"] == "failed")
    print("=" * 78)
    print(f"experiment suite '{a.suite}'")
    print("=" * 78)
    print(f"  AOIs       : {', '.join(a.aois)}")
    print(f"  arms       : {', '.join(a.arms)}")
    print(f"  covariates : {', '.join(a.covs)}")
    print(f"  targets    : {', '.join(a.targets)}")
    print(f"  models     : regression {', '.join(m for m in REG_MODELS if m in a.models)}"
          f"; classify {', '.join(m for m in DIR_MODELS if m in a.models)}")
    if "tabpfn" in a.models:
        r = subprocess.run([a.tabpfn_python, "-c", "import tabpfn; print(tabpfn.__version__)"],
                           capture_output=True, text=True)
        print(f"  tabpfn     : " + (f"{r.stdout.strip()} in {a.tabpfn_python}" if r.returncode == 0
               else f'NOT IMPORTABLE in {a.tabpfn_python} -- pip install "tabpfn>=6.4,<7"'))
    print(f"  years      : harvest {a.years}, leave-one-year-out, detrended baseline")
    print(f"  out        : {a.out}")
    print("\n  arm    source     slices for harvest year H")
    for arm in a.arms:
        x = ARMS[arm]
        tag = x["source"] + (f" fy{x['fy']}" if x["fy"] else "")
        print(f"  {arm:<6} {tag:<10} {harvest_note(arm)}"
              + (f"  [{x['policy']}]" if x["policy"] else ""))
    if any(ARMS[x]["fy"] for x in a.arms):
        print("\n  months from initialisation to median sowing (plot against this):")
        print("  " + "  ".join(f"{k}" + "".join(f" {v:5.1f}" for v in MONTHS_TO_SOWING[k])
                               for k in a.aois[:4]))
        for i in range(4, len(a.aois), 4):
            print("  " + "  ".join(f"{k}" + "".join(f" {v:5.1f}" for v in MONTHS_TO_SOWING[k])
                                   for k in a.aois[i:i + 4]))
    if "fy3" in a.arms:
        l4 = sorted(NEEDS_LEAD4 & set(a.aois))
        if l4:
            print(f"\n  ! fy3 for {', '.join(l4)} needs lead 4 (s2000-s2019), "
                  f"missing as of 2026-11-04.\n    Run --preflight; those jobs "
                  f"fail and are stepped over if it is still absent.")
    per = pd.Series([j.aoi for j in jobs]).value_counts().reindex(a.aois)
    print(f"\n  {len(jobs)} job(s): " + ", ".join(f"{k} {v}" for k, v in per.items()))
    print(f"  done {done}, failed {failed}, to run {len(jobs) - done}")
    if jobs:
        print("\n  first job:\n    " + " ".join(job_argv(jobs[0], a)[1:]))


# ================================ preflight ================================

def preflight(a) -> None:
    from yield_features import Roots, build
    from run_yield_experiment import parse_years
    roots = Roots.resolve(a.share, a.era5_root, a.dcpp_root, a.targets_root)
    years = parse_years(a.years)
    rows, keys = [], {}
    for aoi in a.aois:
        for cov in a.covs:
            covs = ["ndvi", "fpar"] if cov == "ndvi" else []
            for arm in a.arms:
                x = ARMS[arm]
                t0 = time.time()
                rec = {"aoi": aoi, "cov": cov, "arm": arm}
                try:
                    df, feats, _ = build(
                        roots, [aoi], x["source"], "corn", x["fy"], "season",
                        years, covs, 1, 3, None, (), False,
                        x["policy"] or "fixed-init",
                        {aoi: YIELD_SHIFT[aoi]} if aoi in YIELD_SHIFT else None)
                    if "mean3" in a.targets and arm in WINDOW_ARMS:
                        dw, _, _ = build(
                            roots, [aoi], x["source"], "corn", x["fy"], "season",
                            years, covs, 1, 3, None, (), False,
                            x["policy"] or "fixed-init",
                            {aoi: YIELD_SHIFT[aoi]} if aoi in YIELD_SHIFT else None,
                            window=3)
                        rec["mean3_rows"] = len(dw)
                    k = set(zip(df.adm2_id.astype(str), df.harvest_year))
                    keys[(aoi, cov, arm)] = k
                    yrs = sorted(df.harvest_year.unique())
                    missing = sorted(set(years) - set(yrs))
                    rec.update(status="ok", rows=len(df), units=df.adm2_id.nunique(),
                               years=f"{yrs[0]}-{yrs[-1]}", n_years=len(yrs),
                               missing_years=",".join(map(str, missing)),
                               n_features=len(feats))
                except (Exception, SystemExit) as exc:   # report, keep going
                    msg = str(exc).strip().splitlines()
                    found = next((ln.strip() for ln in msg if "found there" in ln), "")
                    rec.update(status="MISSING", error=msg[0][:160], found=found[:200])
                rec["seconds"] = round(time.time() - t0, 1)
                rows.append(rec)
                if rec["status"] == "ok":
                    print(f"  {aoi:<3} {cov:<5} {arm:<5} ok   {rec['rows']:>7,} rows "
                          f"{rec['units']:>5} units  {rec['years']} ({rec['n_years']} yrs)"
                          f"  {rec['n_features']} feats"
                          + (f"  missing {rec['missing_years']}" if missing else ""))
                else:
                    print(f"  {aoi:<3} {cov:<5} {arm:<5} MISSING  {rec['error']}")
                    if rec.get("found"):
                        print(f"                     {rec['found']}")
            have = [keys[(aoi, cov, arm)] for arm in a.arms if (aoi, cov, arm) in keys]
            if len(have) > 1:
                common = set.intersection(*have)
                print(f"  {aoi:<3} {cov:<5} matched across "
                      f"{len(have)} arm(s): {len(common):,} unit-years")
                rows.append({"aoi": aoi, "cov": cov, "arm": "MATCHED",
                             "status": "ok", "rows": len(common)})
    out = ledger_dir(a) / "preflight.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    bad = [r for r in rows if r["status"] != "ok"]
    print(f"\n{len(bad)} missing design matrix(es); wrote {out}")


# ================================ collect ================================

def _r(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def reg_metrics(d: pd.DataFrame) -> dict:
    y, p, c = (d[k].to_numpy(float) for k in ("y_true", "y_pred", "y_clim"))
    sse, sse_c = float(((y - p) ** 2).sum()), float(((y - c) ** 2).sum())
    out = {"n": len(d),
           "r2_anom": 1 - sse / sse_c if sse_c else float("nan"),
           "r_anom": _r(y - c, p - c),
           "skill": 1 - np.sqrt(sse / sse_c) if sse_c else float("nan"),
           "rmse_pct": 100 * np.sqrt(sse / len(d)) / y.mean() if y.mean() else float("nan"),
           "rmse_clim_pct": 100 * np.sqrt(sse_c / len(d)) / y.mean() if y.mean() else float("nan"),
           "sd_ratio_anom": (float(np.std(p - c) / np.std(y - c))
                             if np.std(y - c) else float("nan"))}
    if "t_true" in d.columns:
        t, tp, tc = (d[k].to_numpy(float) for k in ("t_true", "t_pred", "t_clim"))
        ss_tc = float(((t - tc) ** 2).sum())
        out["t_skill"] = (1 - np.sqrt(((t - tp) ** 2).sum() / ss_tc)) if ss_tc else float("nan")
        out["t_r"] = _r(t, tp)
    return out


def dir_metrics(d: pd.DataFrame) -> dict:
    from run_yield_experiment import DIRECTION_CLASSES, heidke
    from sklearn.metrics import balanced_accuracy_score
    y, p = d["y_true"].astype(str).to_numpy(), d["y_pred"].astype(str).to_numpy()
    out = {"n": len(d), "acc": float((y == p).mean()),
           "hss": heidke(y, p, DIRECTION_CLASSES),
           "bacc": float(balanced_accuracy_score(y, p)) if len(set(y)) > 1 else float("nan")}
    if "major" in d.columns:
        out["acc_major"] = float((y == d["major"].astype(str).to_numpy()).mean())
    return out


PROB_KEYS = ("rpss", "bss_below", "bss_above", "auc_below", "auc_below_pred", "crpss",
             "raw_rpss", "dressed_rpss", "q_rpss", "spread_skill")


def prob_metrics(d: pd.DataFrame) -> dict:
    from probabilistic import score_probabilistic, spread_skill
    if "p_below" not in d.columns or "y_cat" not in d.columns:
        return {}
    d = d[d["y_cat"].notna()]
    out = score_probabilistic(d)
    for v in ("raw_", "dressed_", "q_"):
        if f"{v}p_below" in d.columns:
            out.update(score_probabilistic(d, v))
    out.update(spread_skill(d))
    out = {k: v for k, v in out.items() if k.endswith(PROB_KEYS) or k in PROB_KEYS
           or k.endswith("_crps") or k in ("hss", "acc")}
    return {"n": int(len(d)), **out}


def collect(a) -> None:
    led = ledger_dir(a)
    entries = [json.loads(p.read_text()) for p in sorted((led / "jobs").glob("*.json"))]
    # The ledger records run_dir as the machine that ran it saw it (the lab
    # PC's /mnt/CRL_storage). Collecting from another mount of the same share
    # (a Mac's /Volumes/CRL_storage) finds the run under --out by its name.
    for e in entries:
        if e.get("run_dir") and not Path(e["run_dir"]).exists():
            alt = Path(a.out) / Path(e["run_dir"]).name
            if alt.exists():
                e["run_dir"] = str(alt)
    entries = [e for e in entries if e.get("status") == "ok"
               and (Path(e["run_dir"]) / "predictions.csv").exists()]
    if not entries:
        raise SystemExit(f"no finished jobs under {led / 'jobs'}")
    E = pd.DataFrame(entries)
    E = E[E.aoi.isin(a.aois) & E.arm.isin(a.arms) & E["cov"].isin(a.covs)
          & E.target.isin(a.targets) & E.model.isin(a.models)]
    overall, by_year, by_unit = [], [], []
    groups = E.groupby(["aoi", "cov", "target", "model"], sort=False)
    print(f"collecting {len(E)} run(s) in {groups.ngroups} comparison group(s)")
    for (aoi, cov, tgt, model), g in groups:
        is_dir = tgt == "direction"
        preds = {}
        for _, e in g.iterrows():
            d = pd.read_csv(Path(e.run_dir) / "predictions.csv",
                            dtype={"adm2_id": str})
            if is_dir:
                f = pd.read_csv(Path(e.run_dir) / "metrics_by_fold.csv")
                f = f[f.test_year.astype(str) != "ALL"][["scope", "test_year", "major"]]
                f["test_year"] = f.test_year.astype(int)
                d = d.merge(f, on=["scope", "test_year"], how="left")
                d["lag"] = d["scope"].str.extract(r"t-(\d+)$")[0].astype(int)
            else:
                d["lag"] = 0
            preds[e.arm] = d
        key = ["lag", "adm2_id", "harvest_year"]
        common = None
        for d in preds.values():
            k = pd.MultiIndex.from_frame(d[key])
            common = k if common is None else common.intersection(k)
        arms_matched = ",".join(x for x in ARMS if x in preds)
        if is_dir:
            fn = dir_metrics
        elif tgt == "tercile":
            fn = prob_metrics
        else:
            fn = lambda d: {**reg_metrics(d), **prob_metrics(d)}  # noqa: E731
        for arm, d in preds.items():
            n_own = len(d)
            d = d[pd.MultiIndex.from_frame(d[key]).isin(common)]
            fy = ARMS[arm]["fy"]
            tag = {"aoi": aoi, "cov": cov, "target": tgt, "model": model,
                   "arm": arm, "lead": fy,
                   "months_to_sowing": (MONTHS_TO_SOWING.get(aoi, (np.nan,) * 3)[fy - 1]
                                        if fy else np.nan),
                   "arms_matched": arms_matched}
            for lag, dl in d.groupby("lag"):
                t = {**tag, "ref_lag": int(lag) if is_dir else np.nan}
                overall.append({**t, **fn(dl), "n_own_rows": n_own,
                                "n_units": dl.adm2_id.nunique(),
                                "n_years": dl.harvest_year.nunique()})
                for yr, dy in dl.groupby("harvest_year"):
                    by_year.append({**t, "harvest_year": int(yr), **fn(dy)})
                for u, du in dl.groupby("adm2_id"):
                    if len(du) >= 5:
                        by_unit.append({**t, "adm2_id": u,
                                        **(reg_metrics(du) if not is_dir and tgt != "tercile"
                                           else fn(du)),
                                        "mean_yield": float(du["yield"].mean()
                                                            if is_dir else du["y_true"].mean())})
        print(f"  {aoi} {cov} {tgt} {model}: {len(common):,} matched rows "
              f"across {arms_matched}")

    O = pd.DataFrame(overall)
    # The research question: the fraction of ERA5's skill each lead keeps.
    grp = ["aoi", "cov", "target", "model", "ref_lag"]
    ref = O[O.arm == "era5"].copy()
    ref_cols = [c for c in ("r2_anom", "r_anom", "hss", "rpss") if c in O.columns]
    ref = ref[grp + ref_cols].rename(columns={c: f"{c}_era5" for c in ref_cols})
    O = O.merge(ref, on=grp, how="left") if not ref.empty else O
    if "r_anom_era5" in O.columns:
        O["r_anom_frac_era5"] = O["r_anom"] / O["r_anom_era5"]
    cdir = led / "collected"
    cdir.mkdir(parents=True, exist_ok=True)
    O.to_csv(cdir / "overall.csv", index=False)
    pd.DataFrame(by_year).to_csv(cdir / "by_year.csv", index=False)
    pd.DataFrame(by_unit).to_csv(cdir / "by_unit.csv.gz", index=False)
    print(f"\nwrote overall.csv ({len(O)}), by_year.csv ({len(by_year)}), "
          f"by_unit.csv.gz ({len(by_unit)}) to {cdir}")
    reg = O[~O.target.isin(CLASSIFY_TARGETS) & O["r2_anom"].notna()] \
        if "r2_anom" in O.columns else O.iloc[:0]
    if not reg.empty:
        piv = reg.pivot_table(index=["aoi", "cov"], columns="arm",
                              values="r2_anom", aggfunc="max")
        piv = piv[[x for x in ARMS if x in piv.columns]]
        print("\nbest r2_anom over targets x models, matched rows "
              "(an optimistic summary -- pick one target/model to report):")
        print(piv.to_string(float_format=lambda v: f"{v:+.3f}"))
    if "rpss" in O.columns and O["rpss"].notna().any():
        piv = O.pivot_table(index=["aoi", "target"], columns="arm",
                            values="rpss", aggfunc="max")
        piv = piv[[x for x in ARMS if x in piv.columns]]
        print("\nbest rpss (tercile probabilities vs climatology) over models:")
        print(piv.to_string(float_format=lambda v: f"{v:+.3f}"))


# ================================ main ================================

def _csv(v: str, allowed: list[str], what: str) -> list[str]:
    out = [x.strip() for x in v.split(",") if x.strip()]
    bad = [x for x in out if x not in allowed]
    if bad:
        raise SystemExit(f"unknown {what} {bad}; choose from {allowed}")
    return out


def main(argv=None) -> int:
    from compare_dcpp_era5 import DEFAULT_SHARE
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--grid", choices=list(GRIDS), default="agu2026",
                   help="which default arms/covs/targets/models to use")
    p.add_argument("--suite", default=None,
                   help="name; sets the output folder (default: the grid name)")
    p.add_argument("--tabpfn-python", default=None,
                   help="interpreter for tabpfn jobs (default: --python)")
    p.add_argument("--share", default=DEFAULT_SHARE)
    p.add_argument("--out", default=None, help="default {share}/experiments/{suite}")
    p.add_argument("--era5-root"), p.add_argument("--dcpp-root")
    p.add_argument("--targets-root")
    p.add_argument("--aois", default=",".join(AOIS))
    p.add_argument("--arms", default=None)
    p.add_argument("--arm-policy", default="",
                   help="override a DCPP arm's slice policy, e.g. fy3=fixed-init")
    p.add_argument("--covs", default=None)
    p.add_argument("--targets", default=None)
    p.add_argument("--models", default=None)
    p.add_argument("--years", default=YEARS, help="harvest years")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--jobs", type=int, default=1, help="concurrent runs")
    p.add_argument("--threads", type=int, default=0,
                   help="cap BLAS/OpenMP/joblib threads per run (0 = no cap)")
    p.add_argument("--skip-failed", action="store_true",
                   help="do not retry jobs that failed on an earlier invocation")
    p.add_argument("--max-jobs", type=int, default=0, help="stop after this many")
    p.add_argument("--runner-args", action="append", default=[], metavar="MODEL=ARGS",
                   help="extra run_yield_experiment.py arguments for one model's jobs, "
                        "e.g. --runner-args 'mlp=--mlp-alpha 1' --runner-args "
                        "'*=--dress-folds 2'. Not part of the job key: keep them the same "
                        "across invocations of one suite")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--go", action="store_true")
    mode.add_argument("--collect", action="store_true")
    a = p.parse_args(argv)

    grid = GRIDS[a.grid]
    a.suite = a.suite or a.grid
    a.tabpfn_python = a.tabpfn_python or a.python
    a.arms = a.arms or ",".join(grid["arms"])
    a.covs = a.covs or ",".join(grid["covs"])
    a.targets = a.targets or ",".join(grid["targets"])
    a.models = a.models or ",".join(grid["models"])
    ra = {}
    for tok in a.runner_args:
        m_, _, rest = tok.partition("=")
        if not rest:
            raise SystemExit(f"--runner-args wants MODEL=ARGS, got {tok!r}")
        ra.setdefault(m_.strip(), []).extend(rest.split())
    a.runner_args = ra
    a.aois = _csv(a.aois, list(MONTHS_TO_SOWING), "AOI")
    a.arms = _csv(a.arms, list(ARMS), "arm")
    a.covs = _csv(a.covs, list(COVSETS), "covariate set")
    a.targets = _csv(a.targets, list(TARGETS), "target")
    a.models = _csv(a.models, list(dict.fromkeys(REG_MODELS + DIR_MODELS)), "model")
    for tok in filter(None, (x.strip() for x in a.arm_policy.split(","))):
        arm, _, pol = tok.partition("=")
        if arm not in ARMS or not ARMS[arm]["fy"] or pol not in ("fixed-init", "newest-run"):
            raise SystemExit(f"--arm-policy wants fyN=fixed-init|newest-run, got {tok!r}")
        ARMS[arm]["policy"] = pol
    a.out = Path(a.out) if a.out else Path(a.share) / "experiments" / a.suite
    for sub in ("jobs", "logs"):
        (a.out / "_suite" / sub).mkdir(parents=True, exist_ok=True)

    if a.preflight:
        preflight(a)
        return 0
    if a.collect:
        collect(a)
        return 0

    jobs = build_jobs(a)
    plan(a, jobs)
    if not a.go:
        print("\nPlan only. --preflight to check the stores, --go to run.")
        return 0

    todo = [j for j in jobs if not is_done(a, j)]
    if a.skip_failed:
        todo = [j for j in todo if not ((e := read_entry(a, j)) and e["status"] == "failed")]
    if a.max_jobs:
        todo = todo[:a.max_jobs]
    print(f"\nrunning {len(todo)} job(s), {a.jobs} at a time; logs in "
          f"{ledger_dir(a) / 'logs'}\n")
    t0, n_ok, n_bad = time.time(), 0, 0
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        futs = {ex.submit(run_job, a, j): j for j in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            j = futs[fut]
            try:
                e = fut.result()
            except Exception as exc:          # the driver itself, not the run
                e = {"status": "failed", "seconds": 0, "error_tail": [repr(exc)]}
            if e["status"] == "ok":
                n_ok += 1
                print(f"[{i}/{len(todo)}] ok     {j.key}  {e['seconds']:.0f}s  {headline(e)}",
                      flush=True)
            else:
                n_bad += 1
                tail = next((ln for ln in reversed(e.get("error_tail", [])) if ln.strip()), "")
                print(f"[{i}/{len(todo)}] FAILED {j.key}  {tail[:110]}", flush=True)
    print(f"\n{n_ok} ok, {n_bad} failed in {(time.time() - t0) / 3600:.1f} h. "
          f"Failed jobs keep their log; re-run to retry, --collect to tabulate.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
