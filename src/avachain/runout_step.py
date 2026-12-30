"""runout_step.py — run com1DFA runout on a cycle's published release sets.

    python src/avachain/runout_step.py --toml slopes/Professor_PTC/slope_config.toml \
           [--snapshot-date YYYY-MM-DD] [--dry-run]

The last step of run_<slope>.sh and run_daily_<slope>.sh (Ron, 2026-11-04:
chained inline after `scenarios`). It reads the set `scenarios` just published
at <scenarios_dir>/<cycle date>/ (T_0, T_1, ... from `analysis_pipeline forecast`,
or one set at the date folder itself) and runs the runout part (runout/, its own
venv: AvaFrame 2.1 needs numpy < 2) on it:

  1. Each set must have READY and match its manifest (handoff.verify): every
     file present with its recorded size and sha256. A set that fails is left
     out with an error; no readable set at all is exit 2.
  2. The runout tree for the slope, all under [runout] work_dir:
       config/local.yaml          avachain_root = work_dir, scenario_root,
                                  publish_root (generated each run)
       config/{paths,physics,profiles.yaml} -> the repo's runout/config/
       scen/<path_profile>/<YYYYMMDD>/T_n -> each verified release set, or
                                  a merged view of it when scenarios repeat
                                  the same runout input, or a near-identical
                                  release (merge_view: one run per identical
                                  group, two at half weight per near group)
     Runout then writes its work tree, logs and products under work_dir and
     publishes report.html etc. to <publish_root>/forecasts/<path_profile>/.
  3. One global lock ([runout] lock_file) for every runout on the host, taken
     blocking: AvaFrame sims can reach >10 GB each and the 4-sim cap
     (execution.max_workers_cap) must hold across slopes, not only per run.
  4. runout's forecast profile with --snow-height set: each day entrains its
     own set's scour_depth.tif (entrainment rule B). runout publishes the
     report after each day, with the days still running shown as pending. An
     empty set (status no_scenarios) needs no sims; runout reports why there
     is no forecast for that day.

Forced explosive shots ([scenarios] force_explosive_triggers): when the
cycle also has shot sets at <date>/shots[/T_n], a second runout runs on them
under the same lock, right after the model run. It has its own tree,
<work_dir>/shots/, and its own web folder, <publish_root>/shots/forecasts/
<path_profile>/, so neither run's report, index or latest/ touches the
other's. Its path profile is a generated copy whose display names it as the
explosive-shot forecast and says what the probabilities are conditional on.

Exit status is runout's (the first failure of the two runs). The run scripts treat a failure as a warning: the
survey stays DONE, because snowpack and release succeeded and are published
(Ron, 2026-11-04), and runout can be rerun alone with this command.
"""
import argparse
import fcntl
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ProjectConfig  # noqa: E402
import handoff  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RUNOUT = REPO / "runout"


def runout_settings(toml_path: Path) -> dict | None:
    """The TOML's [runout] table with defaults, or None when it has none."""
    rc = tomllib.loads(Path(toml_path).read_text()).get("runout")
    if not rc:
        return None
    for key in ("path_profile", "work_dir"):
        if not rc.get(key):
            raise ValueError(f"{toml_path}: [runout] {key} is required")
    out = dict(rc)
    out["work_dir"] = Path(rc["work_dir"])
    out["lock_file"] = Path(rc.get("lock_file") or out["work_dir"].parent / ".runout.lock")
    out["profile"] = rc.get("profile", "forecast")
    out["publish_root"] = rc.get("publish_root") or None
    out["priority"] = int(rc.get("priority", 9))
    return out


def merge_near(rc: dict) -> tuple | None:
    """[runout] merge_near (default on) -> (min release IoU, min volume ratio), or None."""
    if not rc.get("merge_near", True):
        return None
    return (float(rc.get("merge_near_release_iou", NEAR_MIN_RELEASE_IOU)),
            float(rc.get("merge_near_volume_ratio", NEAR_MIN_VOLUME_RATIO)))


SHOTS = "shots"     # analysis_pipeline.SHOT_SET_NAME
SHOT_DISPLAY_SUFFIX = " — explosive shots"
SHOT_CAVEAT = (
    "Explosive-shot forecast: every scenario starts at one of the slope's "
    "explosive-control shot locations, assumed to initiate a failure. Only "
    "propagation is modelled, and a shot whose crack does not propagate "
    "releases nothing. Each shot carries 1/N of the probability, and a shot "
    "that does not release counts as no reach, so P(reach) here is per shot "
    "fired, not conditional on release. The model forecast is published "
    "separately.")


def shot_settings(rc: dict) -> dict:
    """[runout] settings for the shot run: its own tree and web folder."""
    out = dict(rc)
    out["work_dir"] = rc["work_dir"] / SHOTS
    out["publish_root"] = (str(Path(rc["publish_root"]) / SHOTS)
                           if rc["publish_root"] else None)
    out["shots"] = True
    return out


def release_sets(cfg: ProjectConfig, cycle_date: str, shots: bool = False) -> dict:
    """The cycle's published release sets, {label: dir}, T_0 first.

    A forecast cycle publishes <scenarios_dir>/<date>/T_0, T_1, ...
    (analysis_pipeline forecast); a single-day run publishes the set at
    <scenarios_dir>/<date>/ itself, which runs as T_0. A folder counts once
    it has READY (verification comes after)."""
    base = cfg.scenarios_dir / cycle_date
    if shots:
        base = base / SHOTS
    sets = {d.name: d for d in sorted(base.glob("T_*"), key=lambda d: d.name)
            if d.is_dir() and d.name[2:].isdigit() and handoff.is_ready(d)} \
        if base.is_dir() else {}
    if not sets and handoff.is_ready(base):
        sets = {"T_0": base}
    return dict(sorted(sets.items(), key=lambda kv: int(kv[0][2:])))


def prepare_tree(rc: dict, sets: dict, cycle_date: str) -> Path:
    """Write runout's config dir and one T_n link per set. Returns the config dir."""
    work = rc["work_dir"]
    cfg_dir = work / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Generated by src/avachain/runout_step.py from the slope TOML [runout];",
        "# rewritten every run, do not edit.",
        f"avachain_root: {work}",
        f"scenario_root: {work / 'scen'}",
    ]
    if rc["publish_root"]:
        lines.append(f"publish_root: {rc['publish_root']}")
    (cfg_dir / "local.yaml").write_text("\n".join(lines) + "\n")
    for name in ("paths", "physics", "profiles.yaml"):
        link = cfg_dir / name
        if link.is_symlink():
            link.unlink()
        elif link.is_dir():
            shutil.rmtree(link)
        elif link.exists():
            link.unlink()
        if name == "paths" and (rc.get("shots") or rc.get("caveats") or rc.get("latest_survey")):
            _write_path_profile(rc["path_profile"], link, shots=bool(rc.get("shots")),
                                caveats=rc.get("caveats"),
                                latest_survey=rc.get("latest_survey"))
        else:
            link.symlink_to(RUNOUT / "config" / name)
    day = work / "scen" / rc["path_profile"] / cycle_date.replace("-", "")
    day.mkdir(parents=True, exist_ok=True)
    for old in day.glob("T_*"):                 # an earlier run of this date
        if old.is_symlink():
            old.unlink()
        elif old.is_dir():                      # a merged view (merge_view)
            shutil.rmtree(old)
    near = merge_near(rc)
    for label, set_dir in sets.items():
        merge_view(Path(set_dir).resolve(), day / label, near)
    return cfg_dir


# Scenarios whose runout inputs are identical run once (Ron, 2026-11-18).
# With the distance caps off (calibration 2026-11-17.1) the size factors scale
# nothing in the release BFS, so the five size-factor variants of a trigger
# and depth percentile are the same polygon, depth raster, density and
# parameters: Jan 18 holds 15 distinct model runouts in 75 scenarios and 9 in
# 45 shots. com1DFA is deterministic on identical input (checked on Jan 18:
# every duplicate's rasters byte-identical), so one run carries the group,
# with the summed scenario_probability. Every weighted product (P(reach) stack,
# envelope, contours, weighted road and reference-point fractions) sums
# w_i * mask_i, which is unchanged; absolute shot weights keep
# ensemble_weight_total, so P(no release) is unchanged too. What does change
# is anything that counts runs: n_scenarios, n_reached, the unweighted
# fraction and its Wilson interval, which now count distinct runouts.
#
# These are the only fields that may differ inside a group: labels the runout
# never reads. Any other difference, in any file, keeps the scenarios apart.
MERGE_LABEL_PARAMS = ("scenario_probability", "size_factor")
MERGE_LABEL_RELEASE_PROPS = ("scenario_id", "size_factor", "weight")


def _input_key(scen_dir: Path) -> str:
    """A digest of everything a scenario gives the runout, labels left out."""
    h = hashlib.sha256()
    for f in sorted(p for p in scen_dir.rglob("*") if p.is_file()):
        if f.name == "params.json":
            d = json.loads(f.read_text())
            blob = json.dumps({k: v for k, v in d.items()
                               if k not in MERGE_LABEL_PARAMS}, sort_keys=True)
        elif f.name == "release.geojson":
            d = json.loads(f.read_text())
            for feat in d.get("features") or []:
                feat["properties"] = {k: v for k, v in (feat.get("properties") or {}).items()
                                      if k not in MERGE_LABEL_RELEASE_PROPS}
            blob = json.dumps(d, sort_keys=True)
        else:
            blob = f.read_bytes()
        if isinstance(blob, str):
            blob = blob.encode()
        h.update(f.relative_to(scen_dir).as_posix().encode() + b"\0"
                 + hashlib.sha256(blob).digest())
    return h.hexdigest()


# Near-identical releases run once too (Ron, 2026-12-01). On a day the slab
# propagates, the triggers converge on one slab: on Jan 18 (calibration
# 2026-11-17.1) the five triggers give release polygons with IoU >= 0.991 and
# volumes within 1 %, and their com1DFA reach masks overlap >= 0.98, so the 15
# distinct runs are nearly 3 (one per depth percentile). A scenario joins a
# group when, against the group's first scenario,
#   - every runout input except the release itself is identical: params other
#     than the labels above and NEAR_TOLERATED_PARAMS, density.json's mean, and
#     every other file of the scenario (depth.prj included);
#   - the release polygons have IoU >= NEAR_MIN_RELEASE_IOU and the release
#     volumes (total_volume_m3) ratio >= NEAR_MIN_VOLUME_RATIO. The depth
#     raster is not compared cell by cell: same footprint and volume bound it.
# NEAR_TOLERATED_PARAMS describe the release (area, depth, volume) or the
# trigger, or are read by the runout only in fallbacks: scour_depth_m is the
# entrainment depth only when the forecast's scour_depth.tif raster is missing
# (on Jan 18 every run used the raster); each run keeps its own value, and
# params.json records every member's under
# `near_merged`. Not free: the members' runouts are replaced by the group's
# runs, so the margins lose some of com1DFA's scatter under sub-1 % release
# changes (see NEAR_RUNS_PER_GROUP). Measured on the nightly sets of 2026-11-26..30, near
# merging saves nothing there (quiet-day fallback rectangles of different
# triggers sit apart); on Jan 18 15 -> 6 model runs, 9 -> 6 shots. [runout] merge_near =
# false turns it off; merge_near_release_iou / merge_near_volume_ratio set the
# thresholds.
NEAR_MIN_RELEASE_IOU = 0.98
NEAR_MIN_VOLUME_RATIO = 0.98
# Two runs per near group (Ron, 2026-12-01, option 2): one run carrying the
# whole group's weight gives a hard edge; two runs of the first two distinct
# inputs, EACH carrying HALF the group's weight, keep most of the margin
# scatter. The 50/50 split matters: Jan 18, triggers 1772 + 37, 146 m2 move
# > 0.2 at 50/50 against 694 m2 when the triggers are dealt 3/2 (60/40); any
# pair at 50/50 gives 134-323 m2 (of ~69 000). Jan 18: 15 -> 6 model runs.
NEAR_RUNS_PER_GROUP = 2
NEAR_TOLERATED_PARAMS = ("release_area_m2", "mean_depth_m", "total_volume_m3", "trigger_cluster",
                         "A_ca_m", "depth_percentile", "scour_depth_m", "scour_depth_mid_m",
                         "hand_hardness_value")
NEAR_RELEASE_FILES = ("release.geojson", "depth.tif", "depth.asc")


def _near_key(scen_dir: Path) -> str:
    """A digest of every runout input except the release (see NEAR_*)."""
    h = hashlib.sha256()
    for f in sorted(p for p in scen_dir.rglob("*") if p.is_file()):
        rel = f.relative_to(scen_dir).as_posix()
        if rel in NEAR_RELEASE_FILES:
            continue
        if f.name == "params.json":
            d = json.loads(f.read_text())
            blob = json.dumps({k: v for k, v in d.items() if k not in MERGE_LABEL_PARAMS
                               and k not in NEAR_TOLERATED_PARAMS}, sort_keys=True).encode()
        elif f.name == "density.json":
            blob = json.dumps(json.loads(f.read_text()).get("mean_kgm3")).encode()
        else:
            blob = f.read_bytes()
        h.update(rel.encode() + b"\0" + hashlib.sha256(blob).digest())
    return h.hexdigest()


def _release(scen_dir: Path):
    """(release polygon, total_volume_m3) of a scenario; the volume may be None."""
    from shapely.geometry import shape
    from shapely.ops import unary_union
    gj = json.loads((scen_dir / "release.geojson").read_text())
    poly = unary_union([shape(f["geometry"]) for f in gj.get("features") or []])
    vol = json.loads((scen_dir / "params.json").read_text()).get("total_volume_m3")
    return poly, vol


def near_match(a: Path, b: Path, min_iou=NEAR_MIN_RELEASE_IOU, min_vol=NEAR_MIN_VOLUME_RATIO):
    """(release IoU, volume ratio) of b against a when they qualify, else None."""
    pa, va = _release(a)
    pb, vb = _release(b)
    if not va or not vb or pa.is_empty or pb.is_empty:
        return None
    u = pa.union(pb).area
    iou = pa.intersection(pb).area / u if u else 0.0
    ratio = min(va, vb) / max(va, vb)
    return (iou, ratio) if iou >= min_iou and ratio >= min_vol else None


def merge_groups(set_dir: Path, near: tuple | None = None) -> list[list[Path]]:
    """The set's scenario dirs grouped by identical runout input, in id order;
    the first of each group is the one that runs.

    @param near: (min release IoU, min volume ratio) to also merge
                 near-identical releases (see NEAR_*); None = identical only.
    """
    groups: dict[str, list[Path]] = {}
    scen_root = set_dir / "scenarios"
    if not scen_root.is_dir():
        return []
    for d in sorted(scen_root.iterdir()):
        if d.is_dir() and d.name.startswith("scenario_"):
            groups.setdefault(_input_key(d), []).append(d)
    exact = list(groups.values())
    if not near:
        return exact
    merged: list[list[list[Path]]] = []     # near groups, each a list of exact groups
    keys: list[str] = []
    for g in exact:
        k = _near_key(g[0])
        for i, m in enumerate(merged):
            if keys[i] == k and near_match(m[0][0], g[0], *near):
                m.append(g)
                break
        else:
            merged.append([g])
            keys.append(k)
    # one list per near group; its exact groups' representatives are the
    # candidates for the NEAR_RUNS_PER_GROUP runs (near_runs)
    return [sorted((d for g in m for d in g), key=lambda d: d.name) for m in merged]


def near_runs(group: list[Path]) -> list[Path]:
    """The scenarios that run for a group: one per distinct runout input, in id
    order, at most NEAR_RUNS_PER_GROUP. An identical-only group gives one."""
    seen: dict[str, Path] = {}
    for d in group:
        seen.setdefault(_input_key(d), d)
    return list(seen.values())[:NEAR_RUNS_PER_GROUP]


def merge_view(set_dir: Path, view: Path, near: tuple | None = None) -> None:
    """Link `view` to the set; where scenarios duplicate, a merged view instead.

    No duplicates: `view` is a symlink to the published set, as before.
    Otherwise `view` is a directory of links to the set's files, with one
    scenario per group: its files linked, except params.json, which gets the
    group's summed scenario_probability and `merged_scenarios` (the ids it
    stands for, itself first). The published set is never written.
    @param near: as merge_groups; members that are only near-identical are
                 listed under `near_merged` with their release IoU, volume
                 ratio and scour_depth_m."""
    groups = merge_groups(set_dir, near)
    if all(len(g) == 1 for g in groups):
        view.symlink_to(set_dir)
        return
    view.mkdir()
    for f in set_dir.iterdir():
        if f.name != "scenarios":
            (view / f.name).symlink_to(f)
    scen = view / "scenarios"
    scen.mkdir()
    for group in groups:
        runs = near_runs(group) if near else [group[0]]
        share = 1.0 / len(runs)
        total = math.fsum(json.loads((d / "params.json").read_text())["scenario_probability"]
                          for d in group)
        for rep in runs:
            out = scen / rep.name
            out.mkdir()
            for f in rep.iterdir():
                if f.name != "params.json":
                    (out / f.name).symlink_to(f)
            params = json.loads((rep / "params.json").read_text())
            if len(group) > 1:
                params["scenario_probability"] = total * share
                params["merged_scenarios"] = [d.name for d in group]
                if len(runs) > 1:
                    params["near_runs"] = [r.name for r in runs]
                    params["weight_share"] = share
                key = _input_key(rep)
                nm = {}
                for d in group:
                    if d != rep and _input_key(d) != key:
                        iou, ratio = near_match(rep, d, 0.0, 0.0)
                        nm[d.name] = {"release_iou": round(iou, 4), "volume_ratio": round(ratio, 4),
                                      "scour_depth_m": json.loads((d / "params.json").read_text())
                                      .get("scour_depth_m")}
                if nm:
                    params["near_merged"] = nm
            (out / "params.json").write_text(json.dumps(params, indent=2))
    n = sum(len(g) for g in groups)
    n_runs = sum(len(near_runs(g)) if near else 1 for g in groups)
    print(f"  {set_dir.name}: {n} scenarios, {n_runs} runs ({len(groups)} groups) "
          f"(identical{' and near-identical' if near else ''} inputs run once with their "
          f"summed probability)")
    (view / "merged_scenarios.json").write_text(json.dumps(
        {r.name: [d.name for d in g] for g in groups for r in (near_runs(g) if near else [g[0]])},
        indent=2))


def latest_survey_date(cfg: ProjectConfig, cycle_date: str) -> str | None:
    """Date of the newest survey the snowpack uses, on or before the cycle date.

    From discover_surveys, the pipeline's own list, so a FAILED or held survey
    and last season's rasters never count. None when there is no survey yet."""
    from pipeline_io import discover_surveys
    days = [d.isoformat() for d, _ in discover_surveys(cfg)]
    return max((d for d in days if d <= cycle_date), default=None)


def _write_path_profile(path_profile: str, paths_dir: Path, shots: bool = True,
                        caveats: list | None = None,
                        latest_survey: str | None = None) -> None:
    """The path profile as the run's only one: relabelled for the shot run,
    with this cycle's own caveats (a station outage) first, and with the date
    of the most recent survey for the report's header."""
    import yaml
    data = yaml.safe_load((RUNOUT / "config" / "paths" / f"{path_profile}.yaml").read_text())
    display = dict(data.get("display") or {})
    if shots:
        display["project_name"] = (display.get("project_name") or path_profile) + SHOT_DISPLAY_SUFFIX
    display["caveats"] = (list(caveats or []) + ([SHOT_CAVEAT] if shots else [])
                          + list(display.get("caveats") or []))
    if latest_survey:
        display["latest_survey"] = latest_survey
    data["display"] = display
    paths_dir.mkdir()
    (paths_dir / f"{path_profile}.yaml").write_text(
        f"# Generated by src/avachain/runout_step.py for the {'explosive-shot' if shots else 'model'} run\n"
        f"# from runout/config/paths/{path_profile}.yaml; rewritten every run.\n"
        + yaml.safe_dump(data, sort_keys=False, allow_unicode=True))


def runout_command(rc: dict, cfg_dir: Path, cycle_date: str, slope: str,
                   horizons=None) -> list[str]:
    # --snow-height set: each day entrains its own set's scour_depth.tif
    # (T_0..T_n come from different snowpack states). With horizons, runout
    # runs only those and keeps the cycle's other days in its report.
    return [str(RUNOUT / ".venv" / "bin" / "python"), "-m", "scripts", "run",
            "--profile", rc["profile"], "--path", rc["path_profile"],
            "--date", cycle_date.replace("-", ""),
            "--config-dir", str(cfg_dir),
            "--snow-height", "set",
            "--run-name", f"{slope}_{'shots_' if rc.get('shots') else ''}"
                          f"{cycle_date.replace('-', '')}"] \
        + [a for h in (horizons or []) for a in ("--horizon", h)]


# The host's runout queue (Ron, 2026-11-18). Every runout takes the one
# [runout] lock_file; flock alone hands it to whichever waiter the kernel
# picks. Waiters now also hold a ticket in <lock dir>/.runout_queue, and only
# the first ticket by (phase, [runout] priority, arrival) may take the lock:
# phase 0 is a run that includes today (T_0), phase 1 the later days. So
# every slope's T_0 goes before any T_1/T_2, Sisters (1) before Professor (2)
# before Widow (3). A ticket whose process is gone is dropped. A runout
# without a ticket (an older checkout, a hand run) still serialises through
# the flock; it just has no place in the order.
QUEUE_DIR = ".runout_queue"
QUEUE_POLL_S = 10.0


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _queue_head(qdir: Path) -> str | None:
    """Name of the first live ticket; dead ones are removed."""
    live = []
    for t in qdir.iterdir():
        try:
            phase, prio, ns, pid = t.name.split("_")
            key = (int(phase), int(prio), int(ns))
            pid = int(pid)
        except ValueError:
            continue
        if _alive(pid):
            live.append((key, t.name))
        else:
            t.unlink(missing_ok=True)
    return min(live)[1] if live else None


def take_runout_lock(lock_file: Path, phase: int, priority: int,
                     poll_s: float | None = None):
    """Block until this run is first in the queue and holds the flock.
    Returns the open lock file; closing it releases the lock."""
    poll_s = QUEUE_POLL_S if poll_s is None else poll_s
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    qdir = lock_file.parent / QUEUE_DIR
    qdir.mkdir(exist_ok=True)
    ticket = qdir / f"{phase}_{priority:03d}_{time.time_ns():020d}_{os.getpid()}"
    ticket.write_text("")
    lock = open(lock_file, "a")
    t0 = time.monotonic()
    waited = False
    try:
        while True:
            if _queue_head(qdir) == ticket.name:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    pass
            if not waited:
                print(f"  waiting for {lock_file} (another runout is running or "
                      f"ahead in the queue; phase {phase}, priority {priority})", flush=True)
                waited = True
            time.sleep(poll_s)
    except BaseException:
        lock.close()
        raise
    finally:
        ticket.unlink(missing_ok=True)
    if waited:
        print(f"  lock taken after {time.monotonic() - t0:.0f} s", flush=True)
    return lock


def select_horizons(sets: dict, which: str) -> dict:
    """`all`, `T_0` (today: the phase-1 run) or `later` (every day after T_0)."""
    if which == "all":
        return dict(sets)
    if which == "T_0":
        return {k: v for k, v in sets.items() if k == "T_0"}
    if which == "later":
        return {k: v for k, v in sets.items() if k != "T_0"}
    raise ValueError(f"--horizons must be all, T_0 or later, not {which!r}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--toml", required=True, type=Path)
    ap.add_argument("--snapshot-date", default=None,
                    help="release set date YYYY-MM-DD (default: today, or the replay clock)")
    ap.add_argument("--horizons", default="all", choices=("all", "T_0", "later"),
                    help="all days (default); T_0, today only (the nightly chain, "
                         "due 03:00); later, the days after T_0, one at a time (cron, "
                         "queued behind every slope's T_0)")
    ap.add_argument("--dry-run", action="store_true",
                    help="check the set and prepare the tree; print the command, run nothing")
    args = ap.parse_args(argv)

    rc = runout_settings(args.toml)
    if rc is None:
        print(f"No [runout] in {args.toml}: runout not configured for this slope — skipped")
        return 0
    cfg = ProjectConfig.from_toml(args.toml)
    if args.snapshot_date is None:
        from analysis_pipeline import default_snapshot_date
        args.snapshot_date = default_snapshot_date()

    sets = _readable(release_sets(cfg, args.snapshot_date))
    shot_sets = _readable(release_sets(cfg, args.snapshot_date, shots=True))
    if not sets and not shot_sets:
        print(f"ERROR: no readable release set for {args.snapshot_date} under "
              f"{cfg.scenarios_dir / args.snapshot_date} (READY + verified manifest)",
              file=sys.stderr)
        return 2
    py = RUNOUT / ".venv" / "bin" / "python"
    if not py.exists():
        print(f"ERROR: no runout venv at {py.parent.parent}; run install.py "
              f"(or: cd {RUNOUT} && uv sync --frozen)", file=sys.stderr)
        return 2

    # Batches of days, each taken under the lock on its own: all days at
    # once; today alone; or each later day alone, so a slope's T_0 that
    # queues while T_1 runs waits for one day's runout, not two.
    wanted = select_horizons({**shot_sets, **sets}, args.horizons)
    if not wanted:
        print(f"No {args.horizons} days in the {args.snapshot_date} release sets — nothing to run")
        return 0 if args.horizons == "later" else 2
    if args.horizons == "all":
        batches = [None]
    elif args.horizons == "T_0":
        batches = [["T_0"]]
    else:
        batches = [[label] for label in sorted(wanted, key=lambda k: int(k[2:]))]
    phase = 0 if "T_0" in wanted else 1

    # A station outage filled from WRF / SNOTEL is said on the report. It must
    # never stop a runout.
    try:
        import station_fill
        note = station_fill.report_caveat(cfg)
    except Exception as e:
        print(f"WARNING: station fill caveat not available: {e}")
        note = None
    if note:
        rc["caveats"] = [note]
        print(f"Report caveat: {note}")

    # Shown in the report's header (Ron, 2026-12-30). Never stops a runout.
    try:
        rc["latest_survey"] = latest_survey_date(cfg, args.snapshot_date)
    except Exception as e:
        print(f"WARNING: most recent survey date not available: {e}")

    trees = []          # (name, settings, sets, config dir)
    for name, r, run_sets in (("model", rc, sets), ("shots", shot_settings(rc), shot_sets)):
        if not run_sets:
            continue
        trees.append((name, r, run_sets, prepare_tree(r, run_sets, args.snapshot_date)))
    plan = []           # [(batch, [(name, command)])]
    for batch in batches:
        runs = []
        for name, r, run_sets, cfg_dir in trees:
            if batch is not None and not set(batch) & set(run_sets):
                continue
            days = None if batch is None else [h for h in batch if h in run_sets]
            cmd = runout_command(r, cfg_dir, args.snapshot_date, cfg.slope_name, days)
            print(f"Runout ({name}) on " + ", ".join(
                f"{k}={v}" for k, v in run_sets.items() if days is None or k in days))
            print("  " + " ".join(cmd))
            runs.append((name, cmd))
        plan.append((batch, runs))
    if args.dry_run:
        return 0 if sets else 2

    codes = []
    env = dict(os.environ)
    env.pop("VIRTUAL_ENV", None)          # the run scripts activate avachain's venv
    for n, (batch, runs) in enumerate(plan):
        with take_runout_lock(rc["lock_file"], phase, rc["priority"]):
            if n == 0:
                # A rerun republishes the date's reports: keep the ones
                # forecasters already had (season record, Ron 2026-11-08).
                # Before the later days that is the T_0 page of 03:00.
                import metrics
                metrics.keep_published_reports(cfg, args.snapshot_date)
            # Model first: its report is the one due at 03:00.
            for name, cmd in runs:
                r = subprocess.run(cmd, cwd=RUNOUT, env=env)
                print(f"Runout ({name}{'' if batch is None else ' ' + ','.join(batch)}) "
                      f"exit {r.returncode}")
                codes.append(r.returncode)
            # Still inside the host-wide lock, so two slopes never write
            # the all-slopes page at once.
            refresh_hub(rc)
    if not sets:
        print("ERROR: no readable model release set; only the shot sets ran",
              file=sys.stderr)
        return 2
    return next((c for c in codes if c), 0)


def refresh_hub(rc: dict) -> None:
    """Rebuild <publish_root>/index.html, the one page linking every slope's
    latest report (report_hub). A failure here is printed, never fatal: the
    reports themselves are already published."""
    if not rc.get("publish_root"):
        return
    try:
        import report_hub
        print(f"All-slopes page: {report_hub.write_hub(rc['publish_root'])}")
    except Exception as e:                  # noqa: BLE001
        print(f"WARNING: all-slopes page not rebuilt: {e}", file=sys.stderr)


def _readable(found: dict) -> dict:
    """The sets that pass handoff.verify; the others are reported and left out."""
    sets = {}
    for label, set_dir in found.items():
        problems = handoff.verify(set_dir)
        if problems:
            print(f"ERROR: release set {set_dir} cannot be read; {label} left out:",
                  file=sys.stderr)
            for p in problems:
                print(f"  {p}", file=sys.stderr)
        else:
            sets[label] = set_dir
    return sets


if __name__ == "__main__":
    sys.exit(main())
