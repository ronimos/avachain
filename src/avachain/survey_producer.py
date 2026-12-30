"""Survey producer: UAS flights in S3 -> ODM (uas_pipeline) -> snow height -> survey dir.

This is the producer side of docs/deployment.md 2.1. It replaces SiteScan (Ron,
2026-11-30). The chain side (survey markers, survey_check, run_<path>.sh) does not
change: this module only delivers ``YYMMDD_<path>_snowHeight.tif`` and then
``YYMMDD_<path>_snowHeight.READY`` into each path's ``survey_dir``.

    python src/avachain/survey_producer.py --config slopes/survey_producer.toml poll
    python src/avachain/survey_producer.py --config ... status
    python src/avachain/survey_producer.py --config ... deliver --date 2026-11-29 \\
        --group profwidow --dsm <final shifted ODM DSM> --qa <qa.json> \\
        [--flights F ...] [--force-hold "reason"] [--dry-run]
    python src/avachain/survey_producer.py --config ... upload-dsm --date 2026-11-29 \\
        --group profwidow [--dsm <final shifted ODM DSM>] [--dry-run] [--overwrite] [--path SLOPE ...]

poll (cron, every 10 min). Lists ``raw/`` and tracks each flight folder in
``<work_dir>/flights/<folder>/state.json``. There is no upload-done object (Ron,
2026-11-30), so:

1. A folder is a candidate once its key list and sizes have not changed for
   ``quiet_minutes``, or at once when it holds an ``UPLOAD_DONE`` object (optional,
   uploaded last from the field; asked of Ryan 2026-11-30).
2. Completeness check: split the JPGs into flight segments (a time gap greater
   than ``segment_gap_s``, or a photo counter that restarts). Every segment needs
   its ``DJI_<ts>_*_D.MRK`` with as many lines as it has photos, and the ``.OBS``
   beside it. If the check fails, wait one more quiet period. If it still fails,
   download anyway, alert, and keep the gaps in the state; they go into the READY
   body. Real case: 261129_widow_sz has an 82-photo second segment with no
   MRK/OBS.
3. Download: photos to ``<folder>/images/``, everything else to ``<folder>/gnss/``
   (process_flight.py reads ``<dir>/images/`` and ``<dir>/gnss/``). The downloads are untrusted data:
   nothing is executed from them.
4. A folder that changes after it was downloaded raises an alert. It is fetched
   again only while nothing from it has been delivered.

deliver. For every path of the flight group (Professor + Widow are one ODM job,
Ron 2026-11-30), the snow height is the RAW difference (Ron, 2026-11-30, as
SiteScan did): the final shifted ODM DSM, relabelled EPSG:6342 (ODM labels it
WGS84 / UTM 13N while the numbers are NAD83(2011); no transform, CLAUDE.md "CRS"), bilinear onto the path's TOML ``dem``
grid, minus that DEM. It is float32 with nodata, negatives kept, nothing
clipped or filled. uas_pipeline's cleaned snow_height_5cm.tif would break
survey_check's p10 frame check, so it is never delivered. Before anything is
written, delivery refuses when:

- a per-DSM QA check failed (alignment, GCPs, GNSS shift, structures), unless
  ``--force-hold`` gives a reason, which is recorded. ``qa.json``'s own status
  is NOT the gate: on a combined job its negative/filled fractions were taken
  against one path's DEM only (``DEM_CHECKS``; uas_work, 2026-11-30). Per path,
  survey_check on the raw difference is the gate;
- survey_check FAILs the difference (frame, coverage);
- the path already has a survey for this date or a later one. Surveys must
  arrive oldest first: survey_markers refuses a READY older than a DONE.

The TIF is written under a temporary name and renamed, then the READY is
written. The chain keeps the READY body under ``ready``.

After delivery, the final shifted DSM goes to S3, one folder per slope (Ron,
2026-12-11): ``<[s3] dsm_prefix>/<site>/<YYMMDD>_<site>_<sz|full>_odm_dsm.tiff``.
It is the DSM the snow height was differenced from, so it is in NAD83(2011)
(labelled EPSG:6342, ellipsoidal heights), not the drone's ITRF frame. A group of
one path uploads it whole; a combined group (Professor + Widow) is cut to each
path's DEM extent, on the DSM's own grid, values untouched. A failed upload
alerts and is recorded in the group state; it never undoes the delivery.
``upload-dsm`` uploads a delivered group by hand (the delivery's source copy).

process / run-group run ODM (uas_pipeline's process_flight.py under the shared
NodeODM lock) on one flight group at a time, apply the RTK base frame shift
([rtk_base]) and deliver. cron runs poll, process and cleanup every 10 min
through run_survey_producer.sh (install.py --survey-producer; docs/deployment.md
2.0).
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

FOLDER_RE = re.compile(r"^(\d{6})_([a-z0-9]+)_(sz|full)_rtk$")
JPG_RE = re.compile(r"^DJI_(\d{14})_(\d{4})_V\.JPE?G$", re.IGNORECASE)
MRK_RE = re.compile(r"^DJI_(\d{14})_(\d{4})_D\.MRK$", re.IGNORECASE)
MRK_MATCH_S = 120          # MRK timestamp to the segment's first photo
NODATA = -9999.0
UPLOAD_DONE = "UPLOAD_DONE"
# qa.json checks computed against process_flight's single --snow-off DEM: not valid
# for every path of a combined job, so they do not gate delivery (reported only).
# Checks process_flight takes against its own snow height on the group's ground VRT.
# On a combined job they mix the paths (and, before a frame shift, carry the raw
# RTK offset), so per-path survey_check on the delivered difference is the gate.
DEM_CHECKS = ("negative_fraction", "filled_fraction", "path_polygon_coverage")
# What a known-frame RTK base replaces: no GCPs, and no CORS PPK shift (it is skipped).
FRAME_REPLACES = ("gcps_used", "gnss_shift")

_REPO = Path(__file__).resolve().parent.parent.parent


# --------- Config ---------

def load_config(path) -> dict:
    """The producer TOML plus every slope it serves.

    Each slope TOML with a ``[survey_producer]`` table is a path: ``s3_site`` is
    the site token in the S3 folder name, and ``flight_group`` names the sites
    that are flown and processed together (default: the site itself).
    """
    path = Path(path).resolve()
    cfg = tomllib.loads(path.read_text())
    slopes = {}
    for name in cfg.get("slopes", []):
        toml = path.parent / name / "slope_config.toml"
        sp = tomllib.loads(toml.read_text()).get("survey_producer")
        if not sp:
            raise ValueError(f"{toml}: no [survey_producer] table")
        site = sp["s3_site"]
        slopes[name] = {"toml": toml, "site": site, "group": sp.get("flight_group", site)}
        if sp.get("structures_csv"):
            # fixed structures (GazEx shelters, exploders) for the shift check; Sisters only so far
            slopes[name]["structures"] = {"csv": sp["structures_csv"], "ref": sp["structures_ref"]}
    sites = [s["site"] for s in slopes.values()]
    if len(sites) != len(set(sites)):
        raise ValueError(f"an S3 site is mapped to two paths: {sites}")
    cfg["slopes"] = slopes
    cfg["_path"] = path
    p = cfg.setdefault("poll", {})
    p.setdefault("quiet_minutes", 20)
    p.setdefault("segment_gap_s", 180)
    p.setdefault("first_date", "2000-01-01")
    return cfg


def work_dir(cfg) -> Path:
    return Path(cfg["paths"]["work_dir"])


def site_slopes(cfg, site) -> Optional[str]:
    for name, s in cfg["slopes"].items():
        if s["site"] == site:
            return name
    return None


def group_slopes(cfg, group) -> list:
    return [n for n, s in cfg["slopes"].items() if s["group"] == group]


# --------- S3 (aws CLI; avachain's venv has no boto3) ---------

def _aws(cfg, *args, capture=True) -> str:
    s3 = cfg["s3"]
    cmd = ["aws", *args, "--region", s3["region"]]
    if s3.get("profile"):
        cmd += ["--profile", s3["profile"]]
    r = subprocess.run(cmd, capture_output=capture, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd[:4])} … failed ({r.returncode}): {(r.stderr or '')[-500:]}")
    return r.stdout if capture else ""


def s3_list(cfg, latest: Optional[dict] = None) -> dict:
    """{folder: {name: size}} under raw/. The CLI pages through the listing itself.
    @param latest: if given, filled with {folder: newest LastModified (UTC)}"""
    s3 = cfg["s3"]
    prefix = s3["raw_prefix"].rstrip("/") + "/"
    out = _aws(cfg, "s3api", "list-objects-v2", "--bucket", s3["bucket"], "--prefix", prefix,
               "--output", "json")
    folders = {}
    for o in (json.loads(out) if out.strip() else {}).get("Contents", []) or []:
        rel = o["Key"][len(prefix):]
        if "/" not in rel:
            continue
        folder, name = rel.split("/", 1)
        folders.setdefault(folder, {})
        if latest is not None:
            t = dt.datetime.fromisoformat(o["LastModified"].replace("Z", "+00:00"))
            latest[folder] = max(latest.get(folder, t), t)
        if name and "/" not in name:          # skip the folder's own 0-byte key
            folders[folder][name] = int(o["Size"])
    return folders


def s3_head(cfg, key) -> Optional[dict]:
    """The object's head (size, ETag, metadata), or None when there is no such key.
    Any other error (403, network) raises: never read it as "not there"."""
    try:
        out = _aws(cfg, "s3api", "head-object", "--bucket", cfg["s3"]["bucket"], "--key", key,
                   "--output", "json")
    except RuntimeError as e:
        if "(404)" in str(e) or "Not Found" in str(e):
            return None
        raise
    return json.loads(out) if out.strip() else None


def s3_uri(cfg, folder, name="") -> str:
    s3 = cfg["s3"]
    return f"s3://{s3['bucket']}/{s3['raw_prefix'].rstrip('/')}/{folder}/{name}"


# --------- Completeness ---------

def _ts(s: str) -> dt.datetime:
    return dt.datetime.strptime(s, "%Y%m%d%H%M%S")


def segments(names, gap_s=180) -> list:
    """Split the flight's photos into segments: a gap greater than gap_s, or a photo
    counter that restarts, starts a new one. @returns [{start, end, photos}]"""
    jpgs = sorted((_ts(m[1]), int(m[2]), n) for n in names if (m := JPG_RE.match(n)))
    segs = []
    for t, seq, n in jpgs:
        cur = segs[-1] if segs else None
        if cur is None or (t - cur["_last"]).total_seconds() > gap_s or seq <= cur["_seq"]:
            cur = {"start": t, "photos": []}
            segs.append(cur)
        cur["photos"].append(n)
        cur["_last"], cur["_seq"] = t, seq
    return [{"start": s["start"].isoformat(), "end": s["_last"].isoformat(),
             "photos": s["photos"]} for s in segs]


def completeness(names, mrk_lines, gap_s=180) -> dict:
    """Check each segment for its MRK (one line per photo) and OBS.

    @param names: object names in the folder
    @param mrk_lines: {mrk name: line count}
    @returns: {"ok", "segments": [...], "problems": [...]}
    """
    names = set(names)
    mrks = [(_ts(m[1]), n) for n in names if (m := MRK_RE.match(n))]
    problems, segs = [], []
    for s in segments(names, gap_s):
        start = dt.datetime.fromisoformat(s["start"])
        near = [n for t, n in mrks if abs((t - start).total_seconds()) <= MRK_MATCH_S]
        rec = {"start": s["start"], "end": s["end"], "n_photos": len(s["photos"]),
               "mrk": near[0] if len(near) == 1 else None}
        if not near:
            problems.append(f"segment {s['start']}..{s['end']} ({len(s['photos'])} photos): no MRK")
        elif len(near) > 1:
            problems.append(f"segment {s['start']}: several MRK {sorted(near)}")
        else:
            mrk = near[0]
            obs = mrk[:-4] + ".OBS"
            if obs not in names:
                problems.append(f"segment {s['start']}: {obs} missing")
            n = mrk_lines.get(mrk)
            rec["mrk_lines"] = n
            if n is not None and n != len(s["photos"]):
                problems.append(f"segment {s['start']}: {mrk} has {n} lines for "
                                f"{len(s['photos'])} photos")
        segs.append(rec)
    if not segs:
        problems.append("no photos")
    return {"ok": not problems, "segments": segs, "problems": problems}


def count_lines(path) -> int:
    return sum(1 for ln in Path(path).read_text(errors="replace").splitlines() if ln.strip())


# --------- State ---------

def state_path(cfg, folder) -> Path:
    return work_dir(cfg) / "flights" / folder / "state.json"


def read_state(cfg, folder) -> Optional[dict]:
    p = state_path(cfg, folder)
    return json.loads(p.read_text()) if p.exists() else None


def write_state(cfg, folder, st) -> None:
    p = state_path(cfg, folder)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(".state.json.tmp")
    tmp.write_text(json.dumps(st, indent=2) + "\n")
    os.replace(tmp, p)


def signature(listing: dict) -> str:
    return hashlib.sha256(json.dumps(sorted(listing.items())).encode()).hexdigest()


def _iso(t: dt.datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse(s: str) -> dt.datetime:
    return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)


def flight_dir(cfg, folder) -> Path:
    """process_flight --flight dir: photos in images/, DJI GNSS files in gnss/."""
    return work_dir(cfg) / "flights" / folder


# --------- Download ---------

def download(cfg, folder, listing) -> None:
    """Photos into images/, the rest into gnss/. Then check that every object
    arrived with its listed size."""
    img = flight_dir(cfg, folder) / "images"
    gnss = flight_dir(cfg, folder) / "gnss"
    img.mkdir(parents=True, exist_ok=True)
    gnss.mkdir(parents=True, exist_ok=True)
    src = s3_uri(cfg, folder)
    _aws(cfg, "s3", "sync", src, str(img), "--exclude", "*", "--include", "*.JPG",
         "--include", "*.jpg", "--include", "*.JPEG", "--include", "*.jpeg", "--only-show-errors")
    _aws(cfg, "s3", "sync", src, str(gnss), "--exclude", "*.JPG", "--exclude", "*.jpg",
         "--exclude", "*.JPEG", "--exclude", "*.jpeg", "--only-show-errors")
    bad = []
    for name, size in listing.items():
        f = (img if JPG_RE.match(name) or name.lower().endswith((".jpg", ".jpeg")) else gnss) / name
        if not f.exists() or f.stat().st_size != size:
            bad.append(name)
    if bad:
        raise RuntimeError(f"{folder}: {len(bad)} objects missing or short after download: {bad[:5]}")


def fetch_mrks(cfg, folder, listing) -> dict:
    """Download only the MRK files (small) and count their lines."""
    gnss = flight_dir(cfg, folder) / "gnss"
    gnss.mkdir(parents=True, exist_ok=True)
    out = {}
    for name in listing:
        if MRK_RE.match(name):
            f = gnss / name
            if not f.exists() or f.stat().st_size != listing[name]:
                _aws(cfg, "s3", "cp", s3_uri(cfg, folder, name), str(f), "--only-show-errors")
            out[name] = count_lines(f)
    return out


# --------- Poll ---------

def _alert(cfg, site, subject, body) -> None:
    import alerts
    name = site_slopes(cfg, site)
    toml = cfg["slopes"][name]["toml"] if name else next(iter(cfg["slopes"].values()))["toml"]
    alerts.send(toml, f"survey producer: {subject}", body)


def poll_folder(cfg, folder, listing, now, fetch=True, latest=None) -> dict:
    """Advance one folder's state. @returns the new state.

    @param latest: newest S3 LastModified in the folder. On first sight the quiet
                   period counts from it, so a folder that has sat in S3 for hours
                   does not wait another quiet period.

    States: uploading -> downloading -> downloaded. A folder that is not a
    configured site, or is dated before first_date, is 'ignored'.
    """
    m = FOLDER_RE.match(folder)
    st = read_state(cfg, folder)
    sig = signature(listing)
    new = st is None
    if st is None:
        st = {"folder": folder, "first_seen": _iso(now), "status": "uploading",
              "signature": sig, "last_change": _iso(min(now, latest) if latest else now),
              "history": []}
        if not m:
            st["status"], st["reason"] = "ignored", "name is not <YYMMDD>_<site>_<sz|full>_rtk"
        else:
            date = dt.datetime.strptime(m[1], "%y%m%d").date()
            st.update(date=date.isoformat(), site=m[2], kind=m[3])
            if site_slopes(cfg, m[2]) is None:
                st["status"], st["reason"] = "ignored", f"site {m[2]!r} is not in the producer config"
            elif date < dt.date.fromisoformat(str(cfg["poll"]["first_date"])):
                st["status"], st["reason"] = "ignored", f"before first_date {cfg['poll']['first_date']}"
    if st["status"] == "ignored":
        if new:
            write_state(cfg, folder, st)
        return st

    if new:
        st["n_objects"], st["total_bytes"] = len(listing), sum(listing.values())
    if sig != st["signature"]:
        st["n_objects"], st["total_bytes"] = len(listing), sum(listing.values())
        prev = st["status"]
        st["history"].append({"at": _iso(now), "event": "changed", "status_before": prev,
                              "n_objects": len(listing)})
        st.update(signature=sig, last_change=_iso(now))
        if prev in ("downloaded", "downloading"):
            delivered = bool(st.get("delivered"))
            _alert(cfg, st["site"], f"{folder} changed after download",
                   f"S3 folder {s3_uri(cfg, folder)} changed after it was downloaded "
                   f"({len(listing)} objects now).\n"
                   + ("It was already delivered: NOT reprocessed. Decide by hand."
                      if delivered else "Not delivered yet: it will be downloaded again."))
            if not delivered:
                st["status"] = "uploading"
                st.pop("incomplete_since", None)
        else:
            st["status"] = "uploading"
            st.pop("incomplete_since", None)
        write_state(cfg, folder, st)
        return st

    # Nothing changed: do not rewrite the state (deliver may be writing it right now)
    if st["status"] != "uploading":
        if new:
            write_state(cfg, folder, st)
        return st
    quiet = dt.timedelta(minutes=float(cfg["poll"]["quiet_minutes"]))
    done_marker = UPLOAD_DONE in listing
    if not done_marker and now - _parse(st["last_change"]) < quiet:
        if new:
            write_state(cfg, folder, st)
        return st

    comp = completeness(listing, fetch_mrks(cfg, folder, listing) if fetch else {},
                        int(cfg["poll"]["segment_gap_s"]))
    st["completeness"] = comp
    if not comp["ok"]:
        if "incomplete_since" not in st:
            st["incomplete_since"] = _iso(now)
            st["history"].append({"at": _iso(now), "event": "incomplete", "problems": comp["problems"]})
            write_state(cfg, folder, st)
            return st
        if now - _parse(st["incomplete_since"]) < quiet:
            return st
        st["gaps"] = comp["problems"]
        _alert(cfg, st["site"], f"{folder} incomplete, processing anyway",
               f"S3 folder {s3_uri(cfg, folder)} has been quiet for two periods but fails the "
               "completeness check:\n  " + "\n  ".join(comp["problems"])
               + "\n\nIt is downloaded and processed as is; the gaps go into the READY body.")
    st["status"] = "downloading"
    st["keys"] = sorted(listing)
    write_state(cfg, folder, st)
    if fetch:
        try:
            download(cfg, folder, listing)
        except Exception as e:
            st["status"] = "uploading"           # retried on the next poll
            st["history"].append({"at": _iso(now), "event": "download_failed", "error": str(e)[-500:]})
            write_state(cfg, folder, st)
            raise
    st["status"] = "downloaded"
    st["downloaded_at"] = _iso(dt.datetime.now(dt.timezone.utc))
    st["history"].append({"at": st["downloaded_at"], "event": "downloaded",
                          "n_objects": len(listing), "bytes": sum(listing.values())})
    write_state(cfg, folder, st)
    return st


def poll(cfg, now=None) -> int:
    now = now or dt.datetime.now(dt.timezone.utc)
    lock = work_dir(cfg) / ".poll.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with open(lock, "w") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("poll: another poll is running (download in progress?); nothing to do")
            return 0
        rc = 0
        latest = {}
        for folder, listing in sorted(s3_list(cfg, latest).items()):
            try:
                st = poll_folder(cfg, folder, listing, now, latest=latest.get(folder))
            except Exception as e:
                print(f"{folder}: ERROR {e}", flush=True)
                rc = 1
                continue
            if st["status"] != "ignored":
                print(f"{folder}: {st['status']} ({st.get('n_objects')} objects)", flush=True)
        return rc


def status(cfg) -> int:
    root = work_dir(cfg) / "flights"
    for p in sorted(root.glob("*/state.json")) if root.exists() else []:
        st = json.loads(p.read_text())
        extra = st.get("reason") or "; ".join(st.get("gaps") or
                                              (st.get("completeness") or {}).get("problems") or [])
        print(f"{st['folder']:32s} {st['status']:12s} {st.get('n_objects', ''):>5} {extra}")
    groot = work_dir(cfg) / "groups"
    for p in sorted(groot.glob("*/state.json")) if groot.exists() else []:
        g = json.loads(p.read_text())
        print(f"group {g['id']:26s} {g['status']:12s} {', '.join(g['flights'])} {g.get('reason', '')}")
    return 0


# --------- Snow height ---------

def is_utm13n(crs) -> bool:
    """True for a UTM zone 13N label of any datum (6342, or ODM's WGS84 one)."""
    if crs is None:
        return False
    from pyproj import CRS as PCRS
    return PCRS.from_wkt(crs.to_wkt()).utm_zone == "13N"


def raw_difference(dsm_path, dem_path, out_path, strip_rows=2048) -> dict:
    """Raw snow height = DSM (relabelled 6342, bilinear onto the DEM grid) - DEM.

    Covers the DEM window under the DSM's bounds. Written strip by strip, so the
    memory use stays small on a 5 cm grid. Negatives are kept; nodata where either
    surface has none. @returns stats
    """
    import numpy as np
    import rasterio
    from rasterio.crs import CRS
    from rasterio.enums import Resampling
    from rasterio.warp import reproject
    from rasterio.windows import Window, from_bounds

    epsg = CRS.from_epsg(6342)
    with rasterio.open(dem_path) as dem, rasterio.open(dsm_path) as dsm:
        if dem.crs is None or dem.crs.to_epsg() != 6342:
            raise ValueError(f"{dem_path}: CRS {dem.crs} is not EPSG:6342")
        if not is_utm13n(dsm.crs):
            # ODM labels its output WGS84 / UTM 13N while the numbers are 6342 (CLAUDE.md "CRS")
            raise ValueError(f"{dsm_path}: CRS {dsm.crs} is not a UTM zone 13N label")
        win = from_bounds(*dsm.bounds, transform=dem.transform).round_offsets().round_lengths()
        win = win.intersection(Window(0, 0, dem.width, dem.height))
        prof = {"driver": "GTiff", "dtype": "float32", "count": 1, "nodata": NODATA,
                "crs": epsg, "transform": dem.window_transform(win),
                "width": int(win.width), "height": int(win.height),
                "compress": "deflate", "predictor": 3, "tiled": True,
                "blockxsize": 512, "blockysize": 512, "BIGTIFF": "IF_SAFER"}
        vals, n_valid, n_neg = [], 0, 0
        rng = np.random.default_rng(0)
        with rasterio.open(out_path, "w", **prof) as out:
            for r0 in range(0, int(win.height), strip_rows):
                h = min(strip_rows, int(win.height) - r0)
                w = Window(win.col_off, win.row_off + r0, win.width, h)
                ground = dem.read(1, window=w, masked=True).astype("float32").filled(np.nan)
                snow = np.full(ground.shape, np.nan, dtype="float32")
                reproject(source=rasterio.band(dsm, 1), destination=snow,
                          src_transform=dsm.transform, src_crs=epsg, src_nodata=dsm.nodata,
                          dst_transform=dem.window_transform(w), dst_crs=epsg,
                          dst_nodata=np.nan, resampling=Resampling.bilinear)
                hs = snow - ground
                ok = np.isfinite(hs)
                n_valid += int(ok.sum())
                n_neg += int((hs[ok] < 0).sum())
                if ok.any():
                    v = hs[ok]
                    vals.append(v if v.size <= 20000 else rng.choice(v, 20000, replace=False))
                out.write(np.where(ok, hs, NODATA).astype("float32"), 1,
                          window=Window(0, r0, win.width, h))
            tags = {"VERTICAL_REFERENCE": "NAD83(2011) ellipsoidal heights on both surfaces, no geoid "
                                          "(snow height is their difference)",
                    "VERTICAL_UNITS": "metre",
                    "SOURCE": f"raw difference: {Path(dsm_path).name} (ODM, relabelled EPSG:6342, "
                              f"bilinear) - {Path(dem_path).name}; negatives kept, nothing filled",
                    "PRODUCER": "avachain survey_producer.py"}
            out.update_tags(**tags)
    st = {"valid_cells": n_valid, "negative_fraction": n_neg / n_valid if n_valid else None,
          "res_m": abs(prof["transform"].a), "shape": [prof["height"], prof["width"]]}
    if vals:
        v = np.concatenate(vals)
        st.update({f"p{q}_m": round(float(np.percentile(v, q)), 3) for q in (5, 10, 50, 95)})
    return st


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# --------- RTK base frame ---------
#
# From 2026-11-29 Ryan sets the RTK base up on one surveyed point per site (one at
# Sisters, one for Professor/Widow) and uses it for every flight. The point's
# coordinates are NAD83(2011) (Ryan, via Ron, 2026-12-01), yet the photo positions,
# and so the ODM DSM, come out in ITRF (WGS84) at the current epoch: on 11/29 the
# Sisters structures put the DSM at E -1.12 N +0.44 U -0.75 m, the two usable PPK
# solutions at Prof/Widow at -1.35/+0.46/-0.56 and -1.42/+0.38/-0.68, and
# ITRF2014 @ 2026.91 - NAD83(2011) here is -1.36/+0.49/-0.84. Most likely the DJI
# app converts the entered NAD83 coordinates to WGS84 and tags the photos in
# WGS84 (not confirmed; the .RTK logs carry no base position, 1005/1006). What
# counts here is the frame of the PHOTO POSITIONS, measured, not the label of the
# base coordinates. The CORS PPK
# behind the GNSS shift (cobk, 19.5 km, 0-22 % fixed) is worse than that, so it
# is skipped (--no-gnss-shift) and the DSM is translated by the computed frame
# difference instead (Ron, 2026-12-01). Where structures exist (Sisters) they
# still supply the shift, and the frame difference is checked against them.

def rtk_base(cfg, group, date) -> Optional[dict]:
    """The ``[rtk_base.<group>]`` table when it covers this flight date, else None."""
    b = (cfg.get("rtk_base") or {}).get(group)
    if not b:
        return None
    d = date if isinstance(date, dt.date) else dt.date.fromisoformat(str(date))
    return b if d >= dt.date.fromisoformat(str(b["from_date"])) else None


def decimal_year(d: dt.date) -> float:
    n = (dt.date(d.year + 1, 1, 1) - dt.date(d.year, 1, 1)).days
    return d.year + (d.timetuple().tm_yday - 0.5) / n


def frame_shift_enu(x: float, y: float, frame_epsg: int, date: dt.date, h: float = 3600.0) -> list:
    """(frame - NAD83(2011)) at EPSG:6342 (x, y), in metres, as [E, N, U] on the 6342 grid.

    This is the DSM's offset (RTK - truth, the sign of qa.json shifts) when the
    photo positions are in ``frame_epsg`` (geographic 3D). The time-dependent
    Helmert needs the epoch; a ballpark (null) transform is refused. h only
    matters at the ppb level.
    """
    from pyproj import Transformer
    from pyproj.transformer import TransformerGroup
    to_geo = Transformer.from_crs("EPSG:6342", "EPSG:6318", always_xy=True)
    lon, lat = to_geo.transform(x, y)
    tg = TransformerGroup("EPSG:6319", f"EPSG:{int(frame_epsg)}", always_xy=True, allow_ballpark=False)
    if not tg.transformers:
        raise RuntimeError(f"no non-ballpark NAD83(2011) -> EPSG:{frame_epsg} transformation in PROJ")
    lon2, lat2, h2, _ = tg.transformers[0].transform(lon, lat, h, decimal_year(date))
    x2, y2 = to_geo.transform(lon2, lat2, direction="INVERSE")
    return [round(x2 - x, 4), round(y2 - y, 4), round(h2 - h, 4)]


def translate_dsm(src_path, dst_path, enu) -> None:
    """dst = src moved by -enu: the grid origin by (-E, -N), every value by -U. Nothing resampled."""
    import numpy as np
    import rasterio
    from affine import Affine
    e, n, u = enu
    with rasterio.open(src_path) as src:
        prof = src.profile.copy()
        t = src.transform
        prof.update(transform=Affine(t.a, t.b, t.c - e, t.d, t.e, t.f - n), compress="deflate",
                    predictor=3, tiled=True, blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER")
        tmp = Path(dst_path).with_name(f".{Path(dst_path).name}.partial")
        with rasterio.open(tmp, "w", **prof) as dst:
            for _, w in src.block_windows(1):
                a = src.read(1, window=w)
                ok = np.isfinite(a) if src.nodata is None else (a != src.nodata) & np.isfinite(a)
                dst.write(np.where(ok, a - u, a).astype(prof["dtype"]), 1, window=w)
        os.replace(tmp, dst_path)


def apply_frame_shift(base: dict, qa: dict, polygon: Path, date: dt.date, out_dir: Path) -> tuple:
    """@returns (frame_shift record for deliver or None, check record or None).

    Structures shift applied (Sisters): delivered as is; the check compares it to
    the frame difference. No shift and no GCPs: the DSM is translated by the frame
    difference and the record says so.
    """
    from shapely.geometry import shape
    from shapely.ops import unary_union
    geo = json.loads(Path(polygon).read_text())
    c = unary_union([shape(f["geometry"]) for f in geo["features"]]).centroid
    enu = frame_shift_enu(c.x, c.y, base["frame_epsg"], date)
    rec = {"source": "rtk_base_frame", "frame_epsg": int(base["frame_epsg"]),
           "epoch": round(decimal_year(date), 3), "enu_m": enu, "at_6342": [round(c.x, 1), round(c.y, 1)],
           "base_from_date": str(base["from_date"])}
    checks = {k["name"]: k for k in qa.get("checks", [])}
    src = (qa.get("shift_applied") or {}).get("source")
    if src == "structures":
        st = (qa.get("structures") or {}).get("shift_enu_m")
        diff = [round(a - b, 3) for a, b in zip(st, enu)]
        tol = float(base.get("max_structure_diff_m", 0.5))
        return None, {**rec, "structures_enu_m": st, "diff_m": diff, "tolerance_m": tol,
                      "ok": max(abs(v) for v in diff) <= tol}
    if src is None and not checks.get("gcps_used", {}).get("pass"):
        out = Path(out_dir) / "dsm_frame_shifted.tif"
        translate_dsm(qa["final_dsm"], out, enu)
        return {**rec, "dsm": str(out), "from_dsm": qa["final_dsm"]}, None
    return None, None


# --------- GCP checkpoints (record only) ---------
#
# Ron, 2026-12-01: the GCP finder (uas_pipeline scripts/find_gcps.py) runs after
# ODM on every group with [gcp_check.<group>], and every target it places is
# recorded as delivered DSM minus surveyed height. RECORD ONLY: no alert, no hold,
# never ODM control, and a failure of the step never stops a delivery.
#
# Why not a check yet (measured on the 11/29 deliveries): the targets are small
# and on boulders, and the snow-flight DSM smooths them. On the Sisters DSM, which
# the structures confirm to ~0.1 m, the six targets read -1.39 .. +0.25 m
# (median -0.38); Professor/Widow -0.44 .. +0.36. The finder's own ray
# intersection is no better: it rejects targets far from their survey
# ("inconsistent"), so it cannot see an offset. As control the 2-6 targets per
# flight, all flagged for review, would hold every flight. The record is kept to
# learn whether each target's offset is stable between flights: if it is, a
# change between flights (base moved, app setting) would show even though the
# absolute values are biased.

def load_gcp_csv(path) -> dict:
    """Surveyed GCPs, repeated occupations averaged: id -> (e, n, h), EPSG:6342 ellipsoidal.
    Same columns as uas_pipeline's load_gcps (gcp_id/name, X/easting, Y/northing, Elevation/h)."""
    import csv
    rows: dict = {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        r = csv.DictReader(fh)
        cols = {c.lower(): c for c in r.fieldnames}
        pick = lambda *ns: next((cols[n] for n in ns if n in cols), None)
        ci, ce, cn, ch = (pick("gcp_id", "name", "id", "point"), pick("x", "easting", "e"),
                          pick("y", "northing", "n"), pick("elevation", "ellh", "height", "h", "z"))
        if None in (ci, ce, cn, ch):
            raise ValueError(f"{path}: no id/easting/northing/height columns in {r.fieldnames}")
        for row in r:
            rows.setdefault(row[ci].strip(), []).append((float(row[ce]), float(row[cn]), float(row[ch])))
    return {k: tuple(sum(c) / len(v) for c in zip(*v)) for k, v in rows.items()}


def dsm_minus_gcps(dsm, gcps: dict, radius_m: float = 0.25) -> dict:
    """id -> median DSM height within radius_m of the point minus its surveyed height (m).
    Points off the DSM or with no valid cells are left out. The ODM DSM carries
    ODM's WGS84 / UTM 13N label but holds EPSG:6342 numbers: it is indexed by
    coordinate, never reprojected."""
    import numpy as np
    import rasterio
    from rasterio.windows import Window
    out = {}
    with rasterio.open(dsm) as d:
        r = max(1, int(round(radius_m / abs(d.res[0]))))
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        disk = (yy ** 2 + xx ** 2) <= r * r
        for k, (e, n, h) in gcps.items():
            row, col = d.index(e, n)
            if not (0 <= row < d.height and 0 <= col < d.width):
                continue
            a = d.read(1, window=Window(col - r, row - r, 2 * r + 1, 2 * r + 1), masked=True, boundless=True)
            v = a[disk].compressed()
            v = v[np.isfinite(v)]
            if v.size:
                out[k] = round(float(np.median(v)) - h, 3)
    return out


def find_targets(cfg, images: Path, gcps_csv: Path, out: Path) -> tuple:
    """Run the finder. @returns (ids it placed with status ok, exit code).
    Exit 0 ok, 2 too few GCPs, 4 needs review: all still give usable 'ok' targets.
    'inconsistent' and 'too-few-views' targets are not checkpoints."""
    uas = Path(cfg["paths"]["uas_pipeline"])
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "find_gcps.log", "w") as log:
        rc = subprocess.run([str(uas / ".venv" / "bin" / "python"), str(uas / "scripts" / "find_gcps.py"),
                             "--images", str(images), "--gcps", str(gcps_csv), "--out", str(out)],
                            cwd=str(uas), stdout=log, stderr=subprocess.STDOUT, timeout=3600).returncode
    rep = out / "gcp_report.json"
    if rc not in (0, 2, 4) or not rep.exists():
        raise RuntimeError(f"find_gcps exit {rc} (log {out / 'find_gcps.log'})")
    status = json.loads(rep.read_text()).get("status", {})
    st = lambda v: v if isinstance(v, str) else (v or {}).get("state")
    return sorted(k for k, v in status.items() if st(v) == "ok"), rc


def gcp_checkpoints(cfg, group: str, images: Path, dsm, out: Path) -> Optional[dict]:
    """Checkpoint record for the delivered DSM (information only), or None when the
    group has no [gcp_check]."""
    c = cfg.get("gcp_check", {}).get(group)
    if not c:
        return None
    gcps = load_gcp_csv(c["csv"])
    found, rc = find_targets(cfg, images, Path(c["csv"]), out)
    dz = dsm_minus_gcps(dsm, {k: gcps[k] for k in found if k in gcps}, float(c.get("radius_m", 0.25)))
    v = sorted(dz.values())
    med = round((v[(len(v) - 1) // 2] + v[len(v) // 2]) / 2, 3) if v else None
    return {"mode": "record_only", "gcps_csv": str(c["csv"]), "finder_exit": rc, "found": found,
            "dz_m": dz, "n": len(dz), "median_dz_m": med,
            "max_abs_dz_m": round(max(map(abs, v)), 3) if v else None,
            "radius_m": float(c.get("radius_m", 0.25)), "dsm": str(dsm)}


# --------- Bare-rock height (rock_check.py; warns, never holds) ---------

def group_ortho(work: Path) -> Path:
    return Path(work) / "odm" / "odm_orthophoto" / "odm_orthophoto.tif"


def run_survey_tilt(cfg, g: dict, qa: dict, work: Path, fs: Optional[dict]) -> Optional[dict]:
    """slope -> survey_tilt.py's record, with "dsm" the corrected copy deliver uses for a slope that
    has enough rock; None without [survey_tilt.<group>]. A slope without it, or a failure, is
    delivered as measured: this never stops a delivery."""
    if not cfg.get("survey_tilt", {}).get(g["group"]):
        return None
    import survey_tilt
    try:
        src = fs["dsm"] if fs else qa["final_dsm"]
        res = survey_tilt.for_group(cfg, g["group"], src, group_ortho(work),
                                    tuple((fs or {}).get("enu_m") or (0, 0))[:2])
        print("Height correction from rock and trees:\n"
              + survey_tilt.report({s: r for s, (r, _, _) in res.items()}), flush=True)
        out = {}
        for s, (rec, plane, bounds) in res.items():
            out[s] = {**rec, "source_dsm": str(src), "plane": survey_tilt.plane_record(plane)}
            if rec["correct"]:
                dst = Path(work) / "survey_tilt" / f"{s}.tif"
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(f".{s}.part.tif")
                survey_tilt.write_corrected(src, tmp, plane, bounds)
                os.replace(tmp, dst)
                out[s]["dsm"] = str(dst)
        return out
    except Exception as e:
        print(f"Height correction failed, delivering as measured: {type(e).__name__}: {e}", flush=True)
        return {"error": f"{type(e).__name__}: {e}"}


def tilt_text(tilt: Optional[dict]) -> str:
    """One line per slope for a mail: what was done to its height."""
    if not tilt:
        return ""
    if "error" in tilt:
        return f"Height correction failed ({tilt['error']}): delivered as measured."
    return "\n".join(f"{s}: " + (f"lowered by {r['correction_m']:.2f} m over the start zone ({r['model']})"
                                 if r.get("dsm") else f"NOT corrected: {r.get('reason')}")
                     for s, r in tilt.items())


def run_rock_check(cfg, g: dict, qa: dict, work: Path, fs: Optional[dict],
                   tilt: Optional[dict] = None) -> Optional[dict]:
    """What the delivered DSM reads on exposed rock, or None without [rock_check.<group>].
    Over warn_m it mails a warning. A failure is recorded and never stops a delivery."""
    if not cfg.get("rock_check", {}).get(g["group"]):
        return None
    import rock_check
    try:
        rec = rock_check.for_group(cfg, g["group"], fs["dsm"] if fs else qa["final_dsm"],
                                   group_ortho(work), tuple((fs or {}).get("enu_m") or (0, 0))[:2])
        text = rock_check.report(rec)
        print(f"Bare-rock check:\n{text}", flush=True)
        if rec["warn"]:
            _alert(cfg, cfg["slopes"][group_slopes(cfg, g["group"])[0]]["site"],
                   f"{g['id']}: snow height is off on bare rock ({', '.join(rec['warn'])})",
                   f"These sites show rock in this flight's orthophoto, so they should read about "
                   f"0 m. Over {rec['warn_m']} m means the survey's height is off there, and a change "
                   f"from the previous survey may be that error and not snow. The readings are "
                   f"before any height correction; this check holds nothing.\n\n{text}"
                   + (f"\n\nHeight correction (survey_tilt.py):\n{tilt_text(tilt)}" if tilt else ""))
        return rec
    except Exception as e:
        print(f"Bare-rock check failed: {type(e).__name__}: {e}", flush=True)
        return {"error": f"{type(e).__name__}: {e}"}


# --------- Survey grade (survey_grade.py; report only) ---------

def run_survey_grade(cfg, name: str, sc, staged: Path, date: dt.date, chk: dict, rocks: Optional[dict],
                     dry_run: bool = False, tilt: Optional[dict] = None) -> dict:
    """GOOD / REVIEW / REJECT for one slope's survey. Mails anything but GOOD. It never holds a
    survey, and a failure here never stops a delivery."""
    try:
        import survey_grade
        rec = survey_grade.for_survey(sc, staged, rocks, chk.get("pair"), name, tilt)
        text = survey_grade.report(rec)
        print(f"{name}: {text}", flush=True)
        if rec["grade"] != "GOOD" and not dry_run:
            _alert(cfg, cfg["slopes"][name]["site"],
                   f"{name} survey {date}: quality {rec['grade'] or 'not graded'}",
                   f"{text}\n\nReport only: the survey was delivered and the model uses it as it is. "
                   f"To keep a bad one out, mark it FAILED before its run starts, or rebuild from the "
                   f"previous survey after it.\n")
        return rec
    except Exception as e:
        print(f"{name}: survey grade failed: {type(e).__name__}: {e}", flush=True)
        return {"error": f"{type(e).__name__}: {e}"}


# --------- Deliver ---------

def dsm_checks_failed(qa: dict, frame_shift: Optional[dict] = None) -> list:
    """Failed qa.json checks that hold for the whole DSM (not DEM_CHECKS, and not
    FRAME_REPLACES when a frame shift georeferences the DSM)."""
    skip = DEM_CHECKS + (FRAME_REPLACES if frame_shift else ())
    return [c["name"] for c in qa.get("checks", []) if not c.get("pass") and c["name"] not in skip]


def crosscheck_problem(qa: dict, frame_shift: Optional[dict] = None) -> Optional[str]:
    """Why the DSM's georeferencing is not independently confirmed, or None.

    A GNSS (PPK) shift alone is not trusted (uas_work, 2026-11-30): a float
    kinematic solution over 20-80 km baselines converges to a biased answer that
    stays consistent between photos, so its IQR cannot see the bias. On 11/24
    Sisters, EC01 was 5.6 m off vertically with IQR U 0.31 m and would have passed
    shift_ok. So a GNSS shift needs the structures check after it to pass. A
    structures shift, or GCPs in the bundle, stands on its own.

    A frame shift (``[rtk_base]``: the drone RTK positions come from a base on a
    surveyed point, so the DSM is off from NAD83(2011) by the frame difference
    only) stands on its own too (Ron, 2026-12-01, for Professor/Widow, which have
    no structures).
    """
    if frame_shift:
        return None
    checks = {c["name"]: c for c in qa.get("checks", [])}
    passed = lambda n: n in checks and checks[n].get("pass")
    if passed("gcps_used"):
        return None
    src = (qa.get("shift_applied") or {}).get("source")
    if "shift_applied" not in qa and passed("structures_used") and passed("structure_plane_residual_m"):
        src = "structures"      # a qa.json from before f2c900b: these checks exist only when applied
    if src == "structures":
        return None
    if src == "gnss":
        if passed("structure_residual_up_m") and passed("structure_residual_horizontal_m"):
            return None
        return "GNSS shift applied but not cross-checked (no passing structures check after it)"
    return "no GCPs and no shift applied: the DSM carries the raw RTK offset"


def _qa_summary(qa: dict) -> dict:
    failed = [c["name"] for c in qa.get("checks", []) if not c.get("pass")]
    return {"status": qa.get("status"), "failed_checks": failed,
            "failed_dsm_checks": dsm_checks_failed(qa), "crosscheck": crosscheck_problem(qa), "flight_id": qa.get("flight_id"),
            "alignment": qa.get("alignment"), "gnss_shift": qa.get("gnss_shift"),
            "structures": {k: (qa.get("structures") or {}).get(k)
                           for k in ("shift_enu_m", "applied", "n_xy", "n_z")} if qa.get("structures") else None,
            "final_dsm": qa.get("final_dsm"), "shift_applied": qa.get("shift_applied"),
            "finished": qa.get("finished")}


def _uas_commit(cfg) -> Optional[str]:
    repo = (cfg.get("paths") or {}).get("uas_pipeline")
    if not repo:
        return None
    try:
        return subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def order_problem(cfg_slope, date: dt.date) -> Optional[str]:
    """A survey for this date or a later one already in the path's survey dir."""
    from survey_markers import survey_tifs, state_of
    for d, tif in survey_tifs(cfg_slope):
        if d >= date:
            return (f"{tif.name} ({state_of(tif) or 'no marker'}) is already in {cfg_slope.survey_dir}; "
                    "surveys must arrive oldest first")
    return None


def path_dsm(dsm_path, out_path, bounds=None, strip_rows=2048) -> dict:
    """A copy of the DSM labelled EPSG:6342, optionally cut to ``bounds``.

    ODM labels its DSM WGS84 / UTM 13N while the numbers are NAD83(2011)
    (CLAUDE.md "CRS"): the label is replaced, nothing is transformed. The cut is
    on the DSM's own grid (whole cells), so every value is the DSM's.
    @param bounds: (left, bottom, right, top) in 6342, e.g. a path's DEM; None = whole
    @returns {"shape", "bounds", "res_m"}
    """
    import rasterio
    from rasterio.crs import CRS
    from rasterio.windows import Window, from_bounds

    with rasterio.open(dsm_path) as src:
        if not is_utm13n(src.crs):
            raise ValueError(f"{dsm_path}: CRS {src.crs} is not a UTM zone 13N label")
        full = Window(0, 0, src.width, src.height)
        win = full
        if bounds is not None:
            from rasterio.errors import WindowError
            try:
                win = from_bounds(*bounds, transform=src.transform).round_offsets().round_lengths() \
                    .intersection(full)
            except WindowError:
                win = None
            if win is None or win.width < 1 or win.height < 1:
                raise ValueError(f"{dsm_path} does not cover {bounds}")
        prof = {"driver": "GTiff", "dtype": src.dtypes[0], "count": 1, "nodata": src.nodata,
                "crs": CRS.from_epsg(6342), "transform": src.window_transform(win),
                "width": int(win.width), "height": int(win.height),
                "compress": "deflate", "predictor": 3, "tiled": True,
                "blockxsize": 512, "blockysize": 512, "BIGTIFF": "IF_SAFER"}
        tmp = Path(out_path).with_name(Path(out_path).name + ".part.tif")
        with rasterio.open(tmp, "w", **prof) as out:
            for r0 in range(0, int(win.height), strip_rows):
                h = min(strip_rows, int(win.height) - r0)
                out.write(src.read(1, window=Window(win.col_off, win.row_off + r0, win.width, h)), 1,
                          window=Window(0, r0, win.width, h))
            out.update_tags(VERTICAL_REFERENCE="NAD83(2011) ellipsoidal heights, no geoid",
                            VERTICAL_UNITS="metre",
                            SOURCE=f"{Path(dsm_path).name} (ODM final DSM, shifted; relabelled EPSG:6342, "
                                   "no transform" + (", cut to the path's DEM extent" if bounds else "") + ")",
                            PRODUCER="avachain survey_producer.py")
        b = rasterio.windows.bounds(win, src.transform)
    # Cloud Optimized GeoTIFF (Val, 2026-12-14): GDAL/QGIS read a window straight
    # from S3, so a QC look costs a few range requests, not a 200-600 MB download.
    # Same values, same grid; the overviews are for viewing only.
    from rasterio.shutil import copy as rio_copy
    try:
        rio_copy(tmp, out_path, driver="COG", COMPRESS="DEFLATE", PREDICTOR="YES", BLOCKSIZE=512,
                 OVERVIEWS="AUTO", RESAMPLING="AVERAGE", BIGTIFF="IF_SAFER")
    finally:
        tmp.unlink(missing_ok=True)
    return {"shape": [prof["height"], prof["width"]], "bounds": [round(v, 3) for v in b],
            "res_m": abs(prof["transform"].a), "format": "COG"}


def dsm_key(cfg, date: dt.date, site: str, flights=()) -> str:
    """S3 key of a path's DSM: <dsm_prefix>/<site>/<YYMMDD>_<site>_<sz|full>_odm_dsm.tiff.
    The flight kind is the site's own flight's, else the group's first flight's, else sz."""
    kinds = {}
    for f in flights:
        m = FOLDER_RE.match(f)
        if m:
            kinds.setdefault(m.group(2), m.group(3))
    kind = kinds.get(site) or next(iter(kinds.values()), "sz")
    prefix = cfg["s3"]["dsm_prefix"].strip("/")
    return f"{prefix}/{site}/{date.strftime('%y%m%d')}_{site}_{kind}_odm_dsm.tiff"


class DsmExists(RuntimeError):
    """The S3 key holds a different DSM; uploads overwrite silently, so refuse."""


def upload_dsm(cfg, date: dt.date, group: str, dsm, flights=(), dry_run=False, overwrite=False,
               paths=None) -> dict:
    """Upload the group's DSM to every path's S3 folder. @returns {path: record}

    One path in the group: the DSM whole. Several: each cut to its path's DEM
    extent. Staged under deliveries/<group>/dsm_upload/ and deleted once uploaded.

    S3 replaces an existing key without a word (Val, 2026-12-14), so each key is
    checked first: the same sha256 is not sent again (no second upload), a
    different DSM there raises DsmExists unless overwrite. The dry run runs that
    check and ``aws s3 cp --dryrun``, which shows the exact source and target.

    @param paths: only these of the group's paths (e.g. leave out a path whose
        survey was held: 261212 Professor, 2026-12-14). The cut is still decided
        by the whole group, so a path's file is the same either way.
    """
    import rasterio
    from config import ProjectConfig

    names = group_slopes(cfg, group)
    if paths is not None:
        unknown = set(paths) - set(names)
        if unknown:
            raise ValueError(f"not in flight group {group!r}: {sorted(unknown)} (it has {names})")
    stage = work_dir(cfg) / "deliveries" / f"{date.strftime('%y%m%d')}_{group}" / "dsm_upload"
    stage.mkdir(parents=True, exist_ok=True)
    rec = {}
    for name in names:
        if paths is not None and name not in paths:
            continue
        site = cfg["slopes"][name]["site"]
        bounds = None
        if len(names) > 1:
            with rasterio.open(ProjectConfig.from_toml(cfg["slopes"][name]["toml"]).dem_path) as d:
                bounds = tuple(d.bounds)
        key = dsm_key(cfg, date, site, flights)
        uri = f"s3://{cfg['s3']['bucket']}/{key}"
        out = stage / Path(key).name
        info = path_dsm(dsm, out, bounds)
        digest = sha256(out)
        r = {"s3": uri, "sha256": digest, "bytes": out.stat().st_size, "from_dsm": str(dsm),
             "cut_to_dem": bounds is not None, **info}
        cp = ["s3", "cp", str(out), uri, "--only-show-errors", "--content-type", "image/tiff",
              "--metadata", f"sha256={digest},source={Path(dsm).name},producer=avachain-survey_producer"]
        try:
            head = s3_head(cfg, key)
            there = ((head or {}).get("Metadata") or {}).get("sha256")
            if head is not None and there == digest:
                r["already_there"] = True
                print(f"{name}: {uri} already holds this DSM (sha256 matches): not sent again", flush=True)
            elif head is not None and not overwrite:
                raise DsmExists(f"{uri} already exists with other content (sha256 {there or 'not recorded'}, "
                                f"{head.get('ContentLength')} bytes, {head.get('LastModified')}); "
                                "pass --overwrite to replace it")
            elif dry_run:
                print(f"{name}: dry run ({r['bytes'] / 1e6:.0f} MB"
                      f"{', REPLACES the existing object' if head is not None else ', new key'}):", flush=True)
                print(_aws(cfg, *cp[:4], "--dryrun", *cp[5:]).strip() or f"  {out} -> {uri}", flush=True)
            else:
                _aws(cfg, *cp)
                r["uploaded"] = _iso(dt.datetime.now(dt.timezone.utc))
                if head is not None:
                    r["replaced"] = {"sha256": there, "bytes": head.get("ContentLength"),
                                     "last_modified": head.get("LastModified"),
                                     "version_id": head.get("VersionId")}
                print(f"{name}: DSM uploaded to {uri}", flush=True)
        finally:
            out.unlink()                         # no 200-600 MB copy is left behind
        rec[name] = r
    return rec


def upload_after_delivery(cfg, date: dt.date, group: str, dsm, flights=(), overwrite=False,
                          paths=None) -> Optional[dict]:
    """deliver's last step: upload, record it in the group state, alert on failure.
    Never raises: the survey is already delivered."""
    if not cfg["s3"].get("dsm_prefix"):
        return None
    gid = f"{date.strftime('%y%m%d')}_{group}"
    try:
        rec = {"ok": True, "paths": upload_dsm(cfg, date, group, dsm, flights, overwrite=overwrite, paths=paths)}
        if paths is not None:
            rec["only_paths"] = sorted(paths)
    except Exception as e:
        rec = {"ok": False, "error": f"{type(e).__name__}: {e}"[:2000]}
        print(f"DSM upload FAILED: {rec['error']}", flush=True)
        _alert(cfg, cfg["slopes"][group_slopes(cfg, group)[0]]["site"], f"{gid} DSM upload to S3 FAILED",
               f"The survey was delivered; only the DSM upload failed.\n{rec['error']}\n\n"
               f"Retry: survey_producer.py --config {cfg['_path']} upload-dsm --date {date} --group {group}"
               + (" --overwrite (check first that the S3 copy should be replaced)"
                  if isinstance(e, DsmExists) else ""))
    g = read_group(cfg, gid)
    if g is not None:
        g["dsm_upload"] = rec
        write_group(cfg, gid, g)
    return rec


def deliver(cfg, date: dt.date, group: str, dsm: Optional[Path], qa_path: Path, flights=(),
            force_hold: Optional[str] = None, dry_run=False, force_check: Optional[str] = None,
            frame_shift: Optional[dict] = None, checkpoints: Optional[dict] = None,
            rocks: Optional[dict] = None, tilt: Optional[dict] = None) -> int:
    """Deliver one flight group's survey to every path in it. @returns exit code.

    @param checkpoints: the record from gcp_checkpoints, carried in the READY body
                        and the group record (information; never a gate).
    @param rocks: the record from run_rock_check, carried the same way.
    @param tilt: the record from run_survey_tilt: a slope with a corrected copy of THIS dsm is
                 differenced from the copy, any other from ``dsm``.

    @param frame_shift: the record from apply_frame_shift; ``dsm`` is then its
                        translated DSM. It replaces GCPs / the GNSS shift in the gate.
    """
    from config import ProjectConfig
    import survey_check

    os.umask(0o002)
    names = group_slopes(cfg, group)
    if not names:
        print(f"no path has flight_group {group!r}")
        return 2
    qa = json.loads(Path(qa_path).read_text())
    if dsm is None:
        if not qa.get("final_dsm"):
            print(f"{qa_path} has no final_dsm (older uas_pipeline): pass --dsm")
            return 2
        dsm = Path(qa["final_dsm"])
    if not qa.get("checks"):
        print(f"{qa_path} has no checks: not a process_flight QA record")
        return 2
    failed = dsm_checks_failed(qa, frame_shift)
    xc = crosscheck_problem(qa, frame_shift)
    if (failed or xc) and not force_hold:
        print(f"QA held on {failed or ''}{'; ' if failed and xc else ''}{xc or ''}: not delivered. "
              "A person decides; deliver anyway with --force-hold \"reason\".")
        return 5
    yymmdd = date.strftime("%y%m%d")
    g0 = read_group(cfg, f"{yymmdd}_{group}")
    if g0 and g0.get("status") == "processing" and g0.get("pid") and _pid_alive(g0["pid"]) \
            and g0["pid"] != os.getpid():
        print(f"{yymmdd}_{group} is being processed (pid {g0['pid']}): not delivered by hand now")
        return 2
    stage = work_dir(cfg) / "deliveries" / f"{yymmdd}_{group}"
    stage.mkdir(parents=True, exist_ok=True)
    flight_states = {f: read_state(cfg, f) for f in flights}

    def slope_dsm(name) -> Path:
        t = (tilt or {}).get(name)
        return Path(t["dsm"]) if isinstance(t, dict) and t.get("dsm") and t.get("source_dsm") == str(dsm) else Path(dsm)

    plan, rc = [], 0
    for name in names:
        sc = ProjectConfig.from_toml(cfg["slopes"][name]["toml"])
        prob = order_problem(sc, date)
        if prob:
            print(f"{name}: REFUSED: {prob}")
            rc = 2
            continue
        staged = stage / f"{yymmdd}_{name}_snowHeight.tif"
        print(f"{name}: raw difference against {sc.dem_path.name} …", flush=True)
        stats = raw_difference(slope_dsm(name), sc.dem_path, staged)
        # Level and change-since-the-previous-survey checks, as the chain's Step 0
        # runs them; a FAIL here is never delivered (12-07 Widow, Ron 2026-12-08).
        try:
            import aws_ingest
            aws_ingest.fetch_and_cache(sc)
        except Exception as e:                   # judged on the record there is
            print(f"{name}: station fetch failed: {type(e).__name__}: {e}")
        chk = survey_check.check(sc, staged, date, accept=force_check)
        verdict, msgs = chk.pop("verdict"), chk.pop("messages")
        report = survey_check.report_text({**chk, "verdict": verdict, "messages": msgs},
                                          name, date)
        (stage / f"{name}_survey_check.txt").write_text(report)
        print(f"{name}: survey_check {verdict}: inside boundary p10 {chk.get('p10_m')} median "
              f"{chk.get('p50_m')} m, cover {chk['cover']:.0%} (whole raster p10 {stats.get('p10_m')}, "
              f"median {stats.get('p50_m')} m, {stats.get('negative_fraction') or 0:.0%} negative) "
              + " ".join(msgs), flush=True)
        if verdict == "FAIL":
            rc = 2
            continue
        plan.append((name, sc, staged, stats, {"result": verdict, "messages": msgs, **chk}))
    if rc:
        print("nothing delivered: fix the refusals above (each path of a group is delivered together)")
        return rc

    src_copy = None
    if not dry_run:
        # The READY must not point at a file someone else can rewrite: keep the source
        import shutil
        src_dir = stage / "source"
        src_dir.mkdir(exist_ok=True)
        for f in (dsm, qa_path):
            shutil.copyfile(f, src_dir / Path(f).name)
        src_copy = {"dsm": str(src_dir / Path(dsm).name), "dsm_sha256": sha256(src_dir / Path(dsm).name),
                    "qa_json": str(src_dir / Path(qa_path).name)}

    grades = {name: run_survey_grade(cfg, name, sc, staged, date, chk, rocks, dry_run,
                                     tilt[name] if slope_dsm(name) != Path(dsm) else None)
              for name, sc, staged, _, chk in plan}
    for name, sc, staged, stats, chk in plan:
        final = sc.survey_dir / staged.name
        ready = final.with_suffix(".READY")
        body = {
            "producer": "avachain survey_producer.py", "producer_commit": _commit(),
            "created_at": _iso(dt.datetime.now(dt.timezone.utc)),
            "flight_group": group, "path": name, "date": date.isoformat(),
            "flights": {f: {"s3": s3_uri(cfg, f), "gaps": (s or {}).get("gaps"),
                            "n_objects": (s or {}).get("n_objects")} for f, s in flight_states.items()},
            "dsm": str(slope_dsm(name)), "dem": str(sc.dem_path), "qa_json": str(qa_path), "source_copy": src_copy,
            "qa": _qa_summary(qa), "uas_pipeline_commit": _uas_commit(cfg),
            "forced_on_hold": force_hold,
            "accepted_change": force_check if any("was accepted" in m for m in chk["messages"]) else None,
            "frame_shift": frame_shift, "gcp_checkpoints": checkpoints,
            "rock_check": rocks,
            "survey_tilt": tilt if "error" in (tilt or {}) else (tilt or {}).get(name),
            "snow_height": stats, "survey_check": chk,
            "survey_grade": grades[name],
            "tif_sha256": sha256(staged),
        }
        if dry_run:
            print(f"{name}: dry run: would write {final} and {ready.name}")
            continue
        sc.survey_dir.mkdir(parents=True, exist_ok=True)
        tmp = sc.survey_dir / f".{final.name}.partial"
        import shutil
        shutil.copyfile(staged, tmp)
        os.replace(tmp, final)
        # Only where the reason overrode this path's change FAIL: the chain's Step 0
        # reads it (survey_check.accept_reason), and another path of the group must
        # not inherit an acceptance nobody gave it.
        if force_check and any("was accepted" in m for m in chk["messages"]):
            final.with_suffix(".ACCEPT").write_text(force_check.strip() + "\n")
        rtmp = sc.survey_dir / f".{ready.name}.partial"
        rtmp.write_text(json.dumps(body, indent=2) + "\n")
        os.replace(rtmp, ready)
        print(f"{name}: delivered {final}", flush=True)
        (stage / f"{name}_ready.json").write_text(json.dumps(body, indent=2) + "\n")
    if not dry_run:
        for f, s in flight_states.items():
            if s is not None:
                s["delivered"] = _iso(dt.datetime.now(dt.timezone.utc))
                write_state(cfg, f, s)
        gid = f"{yymmdd}_{group}"
        # recorded even for a hand delivery, so `process` never runs this group again
        g = read_group(cfg, gid) or {"id": gid, "date": date.isoformat(), "group": group,
                                     "flights": sorted(flights), "started": _iso(dt.datetime.now(dt.timezone.utc)),
                                     "reason": "delivered by hand"}
        g.update(status="delivered", forced_on_hold=force_hold, frame_shift=frame_shift,
                 delivered=_iso(dt.datetime.now(dt.timezone.utc)))
        if checkpoints is not None:
            g["gcp_check"] = checkpoints
        if rocks is not None:
            g["rock_check"] = rocks
        if tilt is not None:
            g["survey_tilt"] = tilt
        g["survey_grade"] = grades
        write_group(cfg, gid, g)
        upload_after_delivery(cfg, date, group, dsm, flights)
    return 0


def _commit() -> Optional[str]:
    try:
        return subprocess.run(["git", "-C", str(_REPO), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


# --------- Process: flight group -> ODM (uas_pipeline) -> deliver ---------
#
# A flight group is every downloaded flight of one date whose site belongs to
# one flight_group (Professor + Widow = one combined ODM job, Ron 2026-11-30).
# One group runs at a time, under the host's NodeODM lock, in date order: a group
# waits while an older group sharing a path is not delivered or skipped, because
# once a newer survey is delivered an older one can never follow it.
# Group states: processing -> delivered | hold | failed; a person turns hold or
# failed into delivered (deliver --force-hold) or skipped (resolve --skip).

TERMINAL = ("delivered", "skipped")


def group_id(date: str, group: str) -> str:
    return f"{dt.date.fromisoformat(date).strftime('%y%m%d')}_{group}"


def group_dir(cfg, gid) -> Path:
    return work_dir(cfg) / "groups" / gid


def read_group(cfg, gid) -> Optional[dict]:
    p = group_dir(cfg, gid) / "state.json"
    return json.loads(p.read_text()) if p.exists() else None


def write_group(cfg, gid, st) -> None:
    p = group_dir(cfg, gid) / "state.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(".state.json.tmp")
    tmp.write_text(json.dumps(st, indent=2) + "\n")
    os.replace(tmp, p)


def flight_states(cfg) -> list:
    root = work_dir(cfg) / "flights"
    out = []
    for p in sorted(root.glob("*/state.json")) if root.exists() else []:
        st = json.loads(p.read_text())
        if st.get("status") != "ignored":
            out.append(st)
    return out


def _group_of(cfg, st) -> str:
    return cfg["slopes"][site_slopes(cfg, st["site"])]["group"]


def _in_night(cfg, now) -> bool:
    pr = cfg.get("process", {})
    tz = __import__("zoneinfo").ZoneInfo(pr.get("timezone", "America/Denver"))
    t = now.astimezone(tz).time()
    a = dt.time.fromisoformat(pr.get("night_start", "21:00"))
    b = dt.time.fromisoformat(pr.get("night_end", "05:00"))
    return (t >= a or t < b) if a > b else (a <= t < b)


def next_group(cfg, now) -> tuple:
    """The group to process now, or (None, reason). Oldest first, per path: a group
    waits while an older group sharing one of its paths is not delivered or skipped
    (once a newer survey is delivered an older one can never follow). Groups with
    no path in common do not wait for each other."""
    flights = flight_states(cfg)
    groups = {}
    for st in flights:
        groups.setdefault((st["date"], _group_of(cfg, st)), []).append(st)
    wait = dt.timedelta(minutes=float(cfg.get("process", {}).get("group_wait_minutes", 60)))
    # one ODM job on the host at a time, whatever its date
    groot = work_dir(cfg) / "groups"
    for p in sorted(groot.glob("*/state.json")) if groot.exists() else []:
        g = json.loads(p.read_text())
        if g.get("status") != "processing":
            continue
        if g.get("pid") and not _pid_alive(g["pid"]):
            g.update(status="failed", reason=f"run-group pid {g['pid']} died without a result")
            write_group(cfg, g["id"], g)
            _alert(cfg, cfg["slopes"][group_slopes(cfg, g["group"])[0]]["site"] if g.get("group") else "",
                   f"{g['id']} processing died", f"{g['reason']}. Log: {g.get('log')}")
            continue
        return None, f"{g['id']} is processing"
    blocked, reasons = set(), []
    for (date, group) in sorted(groups):
        gid = group_id(date, group)
        paths = set(group_slopes(cfg, group))
        g = read_group(cfg, gid)
        if g and g["status"] in TERMINAL:
            continue
        why = None
        if paths & blocked:
            why = f"{gid}: an older survey of {sorted(paths & blocked)} is not delivered yet"
        elif g and g["status"] in ("hold", "failed"):
            why = f"{gid} is {g['status']}: a person decides (deliver --force-hold or resolve --skip)"
        else:
            members = groups[(date, group)]
            pending = [m["folder"] for m in members if m["status"] != "downloaded"]
            if pending:
                why = f"{gid}: waiting for {pending}"
            elif now - max(_parse(m["downloaded_at"]) for m in members) < wait:
                why = f"{gid}: waiting {wait} after the last download for the rest of the group"
        if why:
            blocked |= paths
            reasons.append(why)
            continue
        return {"id": gid, "date": date, "group": group,
                "flights": sorted(m["folder"] for m in groups[(date, group)])}, ""
    return None, "; ".join(reasons) or "nothing to process"


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def process(cfg, now=None, launch=True) -> int:
    """Start the next flight group as a detached run-group process (cron/poll calls this)."""
    now = now or dt.datetime.now(dt.timezone.utc)
    nxt, why = next_group(cfg, now)
    if nxt is None:
        print(f"process: {why}")
        return 0
    if _in_night(cfg, now):
        print(f"process: {nxt['id']} ready, but no ODM start in the night window (avachain nightly runs)")
        return 0
    lock = Path(cfg["paths"]["nodeodm_lock"])
    with open(lock, "a") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fh, fcntl.LOCK_UN)
        except BlockingIOError:
            print(f"process: {nxt['id']} ready, NodeODM lock {lock} is held; next poll")
            return 0
    gdir = group_dir(cfg, nxt["id"])
    gdir.mkdir(parents=True, exist_ok=True)
    st = {**nxt, "status": "processing", "started": _iso(now), "log": str(gdir / "run.log")}
    write_group(cfg, nxt["id"], st)
    if not launch:
        return 0
    with open(gdir / "run.log", "ab") as log:
        p = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--config", str(cfg["_path"]),
                              "run-group", "--id", nxt["id"]],
                             stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True)
    st["pid"] = p.pid
    write_group(cfg, nxt["id"], st)
    print(f"process: started {nxt['id']} ({', '.join(nxt['flights'])}), pid {p.pid}, log {gdir / 'run.log'}")
    return 0


def build_inputs(cfg, g) -> dict:
    """Flight dir (symlinks to every member's photos and DJI GNSS files), the ground
    VRT of the group's DEMs and the union of their boundaries (EPSG:6342 GeoJSON)."""
    from config import ProjectConfig
    from kml_io import kml_polygons
    from shapely.geometry import mapping

    gdir = group_dir(cfg, g["id"])
    fl = gdir / "flight"
    for sub in ("images", "gnss"):
        d = fl / sub
        d.mkdir(parents=True, exist_ok=True)
        for old in d.iterdir():
            if old.is_symlink():
                old.unlink()
    for f in g["flights"]:
        src = flight_dir(cfg, f)
        for p in sorted((src / "images").iterdir()):
            (fl / "images" / p.name).symlink_to(p)
        for p in sorted((src / "gnss").iterdir()):
            if p.name.upper().startswith("DJI_"):      # ppk_file_name.pbk exists once per folder
                (fl / "gnss" / p.name).symlink_to(p)
    slopes = [ProjectConfig.from_toml(cfg["slopes"][n]["toml"]) for n in group_slopes(cfg, g["group"])]
    vrt = gdir / "ground.vrt"
    subprocess.run(["gdalbuildvrt", "-q", "-overwrite", "-resolution", "highest", str(vrt),
                    *[str(s.dem_path) for s in slopes]], check=True)
    feats = [{"type": "Feature", "properties": {"path": s.slope_name},
              "geometry": mapping(poly)} for s in slopes for poly in kml_polygons(s.boundary_kml, 6342)]
    poly = gdir / "paths_6342.geojson"
    poly.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    structs = [cfg["slopes"][n].get("structures") for n in group_slopes(cfg, g["group"])]
    structs = [s for s in structs if s]
    return {"flight": fl, "ground": vrt, "polygon": poly, "structures": structs[0] if structs else None}


def process_flight_cmd(cfg, g, inp, work) -> list:
    pr = cfg.get("process", {})
    uas = Path(cfg["paths"]["uas_pipeline"])
    d = dt.date.fromisoformat(g["date"])
    cmd = [str(uas / ".venv" / "bin" / "python"), str(uas / "scripts" / "process_flight.py"),
           "--flight", str(inp["flight"]), "--flight-id", f"{g['group']}/{d:%Y%m%d}",
           "--work", str(work), "--snow-off", str(inp["ground"]), "--polygon", str(inp["polygon"]),
           "--no-gcps", "--no-upload"]
    if pr.get("select"):
        cmd += ["--select", pr["select"]]
        if pr.get("select_set"):
            cmd += ["--select-set", *pr["select_set"]]
    s = inp.get("structures")
    cmd += (["--structures", s["csv"], "--structures-ref", s["ref"]] if s else ["--no-structures"])
    if rtk_base(cfg, g["group"], d):
        cmd += ["--no-gnss-shift"]      # the frame shift replaces the CORS PPK (Ron, 2026-12-01)
    return cmd


def run_group(cfg, gid) -> int:
    """One flight group, end to end, holding the NodeODM lock. Ends with 'GROUP <id> EXIT <rc>'."""
    os.umask(0o002)
    g = read_group(cfg, gid)
    rc = 1
    try:
        lock = Path(cfg["paths"]["nodeodm_lock"])
        with open(lock, "a") as fh:
            print(f"{_iso(dt.datetime.now(dt.timezone.utc))} waiting for {lock}", flush=True)
            fcntl.flock(fh, fcntl.LOCK_EX)
            inp = build_inputs(cfg, g)
            work = group_dir(cfg, gid) / "work"
            cmd = process_flight_cmd(cfg, g, inp, work)
            env = dict(os.environ)
            env["PATH"] = f"{cfg['process'].get('rtklib_bin', '')}:{env.get('PATH', '')}"
            if cfg["process"].get("nodeodm_url"):
                env["UAS_NODEODM_URL"] = cfg["process"]["nodeodm_url"]
            print(f"{_iso(dt.datetime.now(dt.timezone.utc))} {' '.join(cmd)}", flush=True)
            pf = subprocess.run(cmd, env=env, cwd=str(cfg["paths"]["uas_pipeline"])).returncode
        g.update(process_flight_rc=pf, finished=_iso(dt.datetime.now(dt.timezone.utc)))
        qa = work / "qa.json"
        base = rtk_base(cfg, g["group"], g["date"]) if qa.exists() and pf in (0, 5) else None
        fs = fcheck = None
        if base:
            fs, fcheck = apply_frame_shift(base, json.loads(qa.read_text()), inp["polygon"],
                                           dt.date.fromisoformat(g["date"]), work)
            g.update(frame_shift=fs, frame_check=fcheck)
        ck = None
        if qa.exists() and pf in (0, 5) and cfg.get("gcp_check", {}).get(g["group"]):
            # GCP targets measured on the DSM that is delivered, record only (Ron, 2026-12-01)
            try:
                ck = gcp_checkpoints(cfg, g["group"], inp["flight"] / "images",
                                     fs["dsm"] if fs else json.loads(qa.read_text())["final_dsm"],
                                     group_dir(cfg, gid) / "gcp_check")
            except Exception as e:      # never stops a delivery
                ck = {"mode": "record_only", "error": f"{type(e).__name__}: {e}"}
            g["gcp_check"] = ck
            print(f"GCP checkpoints: {json.dumps({k: ck.get(k) for k in ('found', 'dz_m', 'median_dz_m', 'error')})}",
                  flush=True)
        rocks = tilt = None
        if qa.exists() and pf in (0, 5):
            tilt = run_survey_tilt(cfg, g, json.loads(qa.read_text()), work, fs)
            if tilt is not None:
                g["survey_tilt"] = tilt
            rocks = run_rock_check(cfg, g, json.loads(qa.read_text()), work, fs, tilt)
            if rocks is not None:
                g["rock_check"] = rocks
        if pf not in (0, 5) or not qa.exists():
            g["status"], g["reason"] = "failed", f"process_flight exit {pf}"
            _alert(cfg, cfg["slopes"][group_slopes(cfg, g["group"])[0]]["site"],
                   f"{gid} processing FAILED", f"process_flight exited {pf}. Log: {g['log']}")
            rc = 1
        elif fcheck and not fcheck["ok"]:
            # Two independent georeferencings disagree, and which one is wrong is not
            # known here: hold, a person decides (Ron, 2026-12-03). Until then the
            # structures won and the survey was delivered: 12-03 Sisters, 4 structures,
            # N +0.68 m off the frame, read p50 -0.03 m inside the boundary where the
            # frame E/N gave +0.52 m (11/29: 0.73); survey_check passed it.
            q = json.loads(qa.read_text())
            g["status"] = "hold"
            g["reason"] = (f"structures disagree with the RTK base frame by {fcheck['diff_m']} m "
                           f"(E, N, U; tolerance {fcheck['tolerance_m']} m)")
            _alert(cfg, cfg["slopes"][group_slopes(cfg, g["group"])[0]]["site"],
                   f"{gid} on HOLD: structures disagree with the RTK base frame",
                   f"Structures shift {fcheck['structures_enu_m']} vs frame difference {fcheck['enu_m']} "
                   f"(EPSG:{fcheck['frame_epsg']} - NAD83(2011)): {fcheck['diff_m']} m, over "
                   f"{fcheck['tolerance_m']} m. Not delivered: either the structure fit is off (few "
                   f"structures, a horizontal error moves snow height on steep ground) or the base point, "
                   f"its coordinates or their frame changed.\n\nQA: {json.dumps(_qa_summary(q), indent=1)[:3000]}"
                   f"\n\nDeliver on the structures anyway: survey_producer.py --config {cfg['_path']} deliver "
                   f"--date {g['date']} --group {g['group']} --qa {qa} --flights {' '.join(g['flights'])} "
                   f"--force-hold \"reason\"\nOr drop it: survey_producer.py --config {cfg['_path']} "
                   f"resolve --id {gid} --skip \"reason\"\nLog: {g['log']}")
            rc = 5
        elif g["date"] in [str(x) for x in cfg.get("process", {}).get("review_dates", [])]:
            # processed, never delivered automatically: a person looks first
            q = json.loads(qa.read_text())
            g["status"], g["reason"] = "hold", f"{g['date']} is in [process] review_dates"
            _alert(cfg, cfg["slopes"][group_slopes(cfg, g["group"])[0]]["site"],
                   f"{gid} processed, held for review",
                   f"{g['reason']}: processed but not delivered.\n\nQA: "
                   f"{json.dumps(_qa_summary(q), indent=1)[:3000]}\n\nDeliver: survey_producer.py --config "
                   f"{cfg['_path']} deliver --date {g['date']} --group {g['group']} --qa {qa} --flights "
                   f"{' '.join(g['flights'])}{' --frame-shifted' if fs else ''} [--force-hold \"reason\"]\n"
                   f"Or drop it: survey_producer.py "
                   f"--config {cfg['_path']} resolve --id {gid} --skip \"reason\"\nLog: {g['log']}")
            rc = 5
        else:
            d = deliver(cfg, dt.date.fromisoformat(g["date"]), g["group"], Path(fs["dsm"]) if fs else None,
                        qa, g["flights"], frame_shift=fs, checkpoints=ck, rocks=rocks, tilt=tilt)
            if d == 0:
                g["status"] = "delivered"
                # deliver recorded the DSM upload in the group state; keep it
                g["dsm_upload"] = (read_group(cfg, gid) or {}).get("dsm_upload")
                rc = 0
            else:
                q = json.loads(qa.read_text())
                g["status"] = "hold"
                g["reason"] = ("QA held: " + "; ".join(filter(None, [", ".join(dsm_checks_failed(q, fs)),
                                                                     crosscheck_problem(q, fs)]))) if d == 5 else \
                    "delivery refused (order or survey_check); see log"
                # The survey_check reports of every path (deliver writes them), so the
                # mail says what was wrong rather than "see log".
                reps = sorted((work_dir(cfg) / "deliveries" / gid).glob("*_survey_check.txt"))
                checks = "\n\n".join(r.read_text().rstrip() for r in reps)
                failed_paths = [r.name.split("_survey_check")[0] for r in reps
                                if ": FAIL\n" in r.read_text().splitlines()[0] + "\n"]
                if d != 5 and failed_paths:
                    g["reason"] = f"survey_check FAILED for {', '.join(failed_paths)}"
                _alert(cfg, cfg["slopes"][group_slopes(cfg, g["group"])[0]]["site"],
                       f"{gid} on HOLD, not delivered" + (f": survey check FAILED ({', '.join(failed_paths)})"
                                                         if d != 5 and failed_paths else ""),
                       f"{g['reason']}. Nothing of this flight group was delivered (its paths go "
                       f"together).\n\n" + (f"{checks}\n\n" if d != 5 and checks else "")
                       + f"QA: {json.dumps(_qa_summary(q), indent=1)[:3000]}\n\n"
                       f"Deliver anyway: survey_producer.py --config {cfg['_path']} deliver --date "
                       f"{g['date']} --group {g['group']} --qa {qa} --flights {' '.join(g['flights'])} "
                       f"{'--frame-shifted ' if fs else ''}"
                       + ("--force-hold \"reason\"" if d == 5 else
                          "--force-check \"reason\"   (only if the change is real; it also "
                          "lets the chain accept it)")
                       + f"\nOr drop it: survey_producer.py --config {cfg['_path']} "
                       f"resolve --id {gid} --skip \"reason\"\nLog: {g['log']}")
                rc = 5
    except Exception as e:
        g.update(status="failed", reason=f"{type(e).__name__}: {e}")
        _alert(cfg, cfg["slopes"][group_slopes(cfg, g["group"])[0]]["site"], f"{gid} processing FAILED",
               f"{type(e).__name__}: {e}\nLog: {g['log']}")
        rc = 1
    write_group(cfg, gid, g)
    print(f"GROUP {gid} EXIT {rc}", flush=True)
    return rc


# --------- Cleanup ---------
#
# Photos and ODM intermediates are not kept once a survey is safely in the chain
# (Ron, 2026-11-30): S3 raw/ keeps the photos (versioned, standard storage), and a
# re-download takes minutes. A group is cleaned CLEANUP_DAYS after the chain marked
# every path's survey DONE (or after a person skipped it). Held and failed groups
# are never touched. Kept: the flight's gnss/ files and state, the final DSM, the
# orthophoto, qa.json, the ODM report, and everything under deliveries/.

KEEP_ODM = ("odm_orthophoto", "odm_report")


def _du(path: Path) -> int:
    n = 0
    for root, _, files in os.walk(path):
        for f in files:
            fp = Path(root) / f
            if not fp.is_symlink():
                n += fp.stat().st_size
    return n


def _rm(path: Path) -> int:
    import shutil
    if path.is_symlink() or path.is_file():
        n = 0 if path.is_symlink() else path.stat().st_size
        path.unlink()
        return n
    if path.is_dir():
        n = _du(path)
        shutil.rmtree(path)
        return n
    return 0


def cleanup_due(cfg, g, now) -> tuple:
    """(due, reason). Due once every path's survey is DONE (marker mtime, written when the
    chain finished) or the group was skipped, CLEANUP_DAYS ago."""
    from config import ProjectConfig
    days = dt.timedelta(days=float(cfg.get("process", {}).get("cleanup_days", 7)))
    if g.get("cleaned"):
        return False, "already cleaned"
    if g["status"] == "skipped":
        since = _parse(g.get("resolved") or g.get("finished") or g["started"])
    elif g["status"] == "delivered":
        yymmdd = dt.date.fromisoformat(g["date"]).strftime("%y%m%d")
        since = None
        for name in group_slopes(cfg, g["group"]):
            sc = ProjectConfig.from_toml(cfg["slopes"][name]["toml"])
            done = sc.survey_dir / f"{yymmdd}_{name}_snowHeight.DONE"
            if not done.exists():
                return False, f"{done.name} not DONE yet"
            t = dt.datetime.fromtimestamp(done.stat().st_mtime, dt.timezone.utc)
            since = t if since is None else max(since, t)
    else:
        return False, f"{g['status']}: kept until a person resolves it"
    if now - since < days:
        return False, f"until {_iso(since + days)}"
    return True, ""


def cleanup_group(cfg, g, dry_run=False) -> int:
    """Delete one group's photos and ODM intermediates. @returns bytes freed."""
    gdir = group_dir(cfg, g["id"])
    work = gdir / "work"
    targets = [flight_dir(cfg, f) / "images" for f in g.get("flights", [])]
    targets.append(gdir / "flight" / "images")               # symlinks into the photos
    final = None
    qa = work / "qa.json"
    if qa.exists():
        final = json.loads(qa.read_text()).get("final_dsm")
    odm = work / "odm"
    if odm.is_dir():
        for p in odm.iterdir():
            if p.name in KEEP_ODM or not p.is_dir():
                continue
            if p.name == "odm_dem":                          # keep only the DSM delivery was made from
                targets += [f for f in p.iterdir() if not final or f.resolve() != Path(final).resolve()]
            else:
                targets.append(p)
    for sub in ("products", "images_selected", "images_gcp", "select/heads"):
        targets.append(work / sub)
    freed = 0
    for t in targets:
        if t.exists() or t.is_symlink():
            if dry_run:
                print(f"  would delete {t}")
                freed += _du(t) if t.is_dir() else (0 if t.is_symlink() else t.stat().st_size)
            else:
                freed += _rm(t)
    return freed


def cleanup(cfg, now=None, dry_run=False) -> int:
    now = now or dt.datetime.now(dt.timezone.utc)
    groot = work_dir(cfg) / "groups"
    total = 0
    for p in sorted(groot.glob("*/state.json")) if groot.exists() else []:
        g = json.loads(p.read_text())
        due, why = cleanup_due(cfg, g, now)
        if not due:
            continue
        freed = cleanup_group(cfg, g, dry_run)
        total += freed
        print(f"cleanup: {g['id']}: {'would free' if dry_run else 'freed'} {freed / 1e9:.1f} GB")
        if not dry_run:
            g.update(cleaned=_iso(now), cleaned_bytes=freed)
            write_group(cfg, g["id"], g)
    if total:
        print(f"cleanup: {total / 1e9:.1f} GB {'would be ' if dry_run else ''}freed")
    return 0


def resolve(cfg, gid, skip=None, delivered=False) -> int:
    """A person's decision on a held or failed group."""
    g = read_group(cfg, gid)
    if g is None:
        print(f"no group {gid}")
        return 2
    if skip:
        g.update(status="skipped", reason=skip, resolved=_iso(dt.datetime.now(dt.timezone.utc)))
    elif delivered:
        g.update(status="delivered", resolved=_iso(dt.datetime.now(dt.timezone.utc)))
    write_group(cfg, gid, g)
    print(f"{gid}: {g['status']}")
    return 0


# --------- CLI ---------

def upload_dsm_cmd(cfg, date: dt.date, group: str, dsm: Optional[Path], dry_run=False,
                   overwrite=False, paths=None) -> int:
    """upload-dsm: a delivered group only; the DSM defaults to its delivery's source copy."""
    if not cfg["s3"].get("dsm_prefix"):
        print("[s3] dsm_prefix is not set")
        return 2
    gid = f"{date.strftime('%y%m%d')}_{group}"
    g = read_group(cfg, gid)
    if not g or g.get("status") != "delivered":
        print(f"{gid} is {(g or {}).get('status', 'unknown')}, not delivered: nothing uploaded")
        return 2
    if dsm is None:
        tifs = sorted((work_dir(cfg) / "deliveries" / gid / "source").glob("*.tif"))
        if len(tifs) != 1:
            print(f"{gid}: expected one DSM in the delivery's source/, found {len(tifs)}: pass --dsm")
            return 2
        dsm = tifs[0]
    if dry_run:
        try:
            upload_dsm(cfg, date, group, dsm, g.get("flights", ()), dry_run=True, overwrite=overwrite,
                       paths=paths)
        except DsmExists as e:
            print(f"dry run: {e}")
            return 1
        return 0
    if paths is not None and set(paths) - set(group_slopes(cfg, group)):
        print(f"--path {sorted(set(paths) - set(group_slopes(cfg, group)))} is not in {group!r}: "
              f"{group_slopes(cfg, group)}")
        return 2
    rec = upload_after_delivery(cfg, date, group, dsm, g.get("flights", ()), overwrite=overwrite, paths=paths)
    return 0 if rec and rec["ok"] else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True, type=Path, help="slopes/survey_producer.toml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("poll", help="list S3, track flights, download complete ones")
    sub.add_parser("status", help="one line per tracked flight folder and flight group")
    sub.add_parser("process", help="start the next flight group (detached), if one is ready")
    rg = sub.add_parser("run-group", help="process + deliver one flight group (process starts it)")
    rg.add_argument("--id", required=True)
    cl = sub.add_parser("cleanup", help="delete photos + ODM intermediates 7 days after the chain's DONE")
    cl.add_argument("--dry-run", action="store_true")
    rs = sub.add_parser("resolve", help="a person's decision on a held or failed group")
    rs.add_argument("--id", required=True)
    rs.add_argument("--skip", metavar="REASON", required=True, help="never deliver this group")
    d = sub.add_parser("deliver", help="raw snow height + READY for every path of a flight group")
    d.add_argument("--date", required=True, type=dt.date.fromisoformat)
    d.add_argument("--group", required=True)
    d.add_argument("--dsm", type=Path, help="final (shifted) ODM DSM; default qa.json final_dsm")
    d.add_argument("--qa", required=True, type=Path, help="process_flight qa.json")
    d.add_argument("--flights", nargs="*", default=[], help="S3 flight folders processed")
    d.add_argument("--force-hold", metavar="REASON", help="deliver although QA held; recorded")
    d.add_argument("--force-check", metavar="REASON", default=None,
                   help="deliver although survey_check's change check FAILs (a real large "
                        "change): the reason is kept in the READY and in <stem>.ACCEPT, which "
                        "the chain's Step 0 honours. Frame and coverage FAILs are never delivered")
    d.add_argument("--frame-shifted", action="store_true",
                   help="deliver the frame-shifted DSM run-group recorded for this group ([rtk_base])")
    d.add_argument("--no-tilt", action="store_true",
                   help="deliver as measured, without the height correction run-group recorded ([survey_tilt])")
    d.add_argument("--dry-run", action="store_true")
    u = sub.add_parser("upload-dsm", help="upload a delivered group's DSM to its slopes' S3 folders")
    u.add_argument("--date", required=True, type=dt.date.fromisoformat)
    u.add_argument("--group", required=True)
    u.add_argument("--dsm", type=Path, help="default: the DSM in the delivery's source/ copy")
    u.add_argument("--dry-run", action="store_true")
    u.add_argument("--overwrite", action="store_true",
                   help="replace a different DSM already at the S3 key (S3 overwrites silently)")
    u.add_argument("--path", action="append", dest="paths", metavar="SLOPE",
                   help="only this path of the group (repeatable), e.g. --path Widow; default: every path")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.cmd == "upload-dsm":
        return upload_dsm_cmd(cfg, a.date, a.group, a.dsm, a.dry_run, a.overwrite, a.paths)
    if a.cmd == "poll":
        return poll(cfg)
    if a.cmd == "status":
        return status(cfg)
    if a.cmd == "process":
        return process(cfg)
    if a.cmd == "run-group":
        return run_group(cfg, a.id)
    if a.cmd == "cleanup":
        return cleanup(cfg, dry_run=a.dry_run)
    if a.cmd == "resolve":
        return resolve(cfg, a.id, skip=a.skip)
    fs = None
    if a.frame_shifted:
        g = read_group(cfg, group_id(a.date.isoformat(), a.group)) or {}
        fs = g.get("frame_shift")
        if not fs:
            print(f"--frame-shifted: group {a.date} {a.group} has no frame_shift record (run-group writes it)")
            return 2
        if a.dsm and Path(a.dsm) != Path(fs["dsm"]):
            print(f"--frame-shifted delivers {fs['dsm']}; do not pass another --dsm")
            return 2
    # a hand delivery of a held group keeps the checkpoints run-group measured
    rec = read_group(cfg, group_id(a.date.isoformat(), a.group)) or {}
    ck = rec.get("gcp_check")
    return deliver(cfg, a.date, a.group, Path(fs["dsm"]) if fs else a.dsm, a.qa, a.flights, a.force_hold,
                   a.dry_run, a.force_check, frame_shift=fs, checkpoints=ck,
                   rocks=rec.get("rock_check"), tilt=None if a.no_tilt else rec.get("survey_tilt"))


if __name__ == "__main__":
    sys.exit(main())
