"""survey_check.py — is a new snow-height survey in the ground DEM's vertical frame?

    python src/avachain/survey_check.py --toml T [--survey-date YYYY-MM-DD]
                                        [--survey FILE] [--json out.json]

Ron, 2026-11-07. Snow height is snow DSM − ground DEM, so both must share a
vertical frame. The DEM series is NAD83(2011) ellipsoidal heights with no
geoid (docs/deployment.md §2.1). At Little Professor GEOID18 N = −12.42 m, so
a snow DSM with a geoid applied, differenced against the ellipsoidal ground,
reads about +12.4 m of snow everywhere (−12.4 m the other way round). Nothing
downstream would stop it: SNOWPACK takes HS as given.

The check reads the survey inside the slope boundary and takes the shallow
end of the distribution, p10, as its bare-ground level. Surveys don't reach
the road, and their minima are edge and tree artefacts (−11 to −18 m on last
season's rasters), so neither can serve as the reference. On Little
Professor some wind-scoured ground is always near bare. Over the 23 surveys
of 2025-26, p10 ran from −0.57 to +0.68 m and the median from −0.06 to
+1.43 m.

  FAIL  |p10| > FRAME_FAIL_M (6 m, half the geoid separation): the survey
        and the DEM are in different frames. The run stops before any state
        changes and the survey ends FAILED with an alert.
  FAIL  fewer than MIN_BOUNDARY_COVER of the boundary cells have data, so
        the level cannot be read.
  WARN  |p10| > SHALLOW_WARN_M (1.5 m): no near-bare ground. This is possible
        after a slope-wide storm, but it is also what a partial datum shift
        (a different base or control) looks like. The run continues and
        alerts.

The thresholds are physical (the geoid separation) or set with a wide margin
around last season's range. They are not fitted to any event.

Change since the previous survey (Ron, 2026-12-08). The 12-07 Widow survey
was a failed dense reconstruction: the alignment passed, but the surface came
out -6 to +28 m off over most of the open slope. Its p10 read +1.85 m, so the
level check only warned, and about 1.5 m of phantom snow and a false wind-scour
event reached SNOWPACK. Neither a frame mix nor a scour, it shows as a change
since the previous survey that the weather cannot explain. So the check also
differences the survey against the previous visible one (RUNNING/DONE) on a
1 m grid inside the boundary, takes the median change of each
PAIR_BLOCK_M block, and compares it with the station's HS change between the
two flight hours:

  FAIL  more than PAIR_FAIL_FRAC of the blocks differ from the station change
        by more than PAIR_OFF_M, or the median block does by more than
        PAIR_MEDIAN_FAIL_M. The run stops before any state changes.
  WARN  the same at PAIR_WARN_FRAC / PAIR_MEDIAN_WARN_M.

Wind moves a lot of snow, so the limits sit far outside what real survey
pairs did (scratchpad measurement 2026-12-08, every consecutive pair of
2025-26 Little Professor and of 2026-27 so far; see PAIR_* below). A change
that is real but beyond them (a large avalanche, extreme loading) is accepted
by a person: a text file <survey stem>.ACCEPT holding the reason turns a
change FAIL into a WARN. survey_producer.py deliver --force-check "reason"
writes it. The level checks above are never overridden by it.

The first survey of a season has no previous one, and a station record that
does not reach the flight hour gives no station change; both are reported and
the change check is then skipped or judged against zero change.

Every run writes a plain-text report (--text) for the alert email: what was
checked, the numbers, the producer's QA record, and what to do. Exit codes:
0 PASS, 3 WARN, 1 FAIL, 2 cannot run (no survey, unreadable file).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import rasterio
from rasterio.enums import Resampling

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ProjectConfig  # noqa: E402

GEOID_N_M = -12.42           # NGS GEOID18 at Little Professor (2026-11-07)
FRAME_FAIL_M = 6.0           # half of |GEOID_N_M|
SHALLOW_WARN_M = 1.5
MIN_BOUNDARY_COVER = 0.5
SHALLOW_PCT = 10
READ_RES_M = 1.0             # surveys are ~0.05 m; 1 m is plenty for a level

# Change since the previous survey, against the station (module docstring).
PAIR_BLOCK_M = 10            # block side; a block needs PAIR_MIN_FILL of its cells
PAIR_MIN_FILL = 0.5
PAIR_OFF_M = 3.0             # a block "disagrees" beyond this from the station change
# Measured 2026-12-08 on 22 consecutive 2025-26 Little Professor pairs and 4
# real 2026-27 pairs (Professor, Sisters): blocks > 3 m off at most 16.8 %
# (2025-12-31 -> 2026-01-06; 11-17 % through December, wind loading),
# |median - station| at most 0.87 m. The 12-07 Widow reconstruction failure:
# 68 %, +4.85 m. The bad 12-03 Sisters survey (a horizontal error, -0.77 m)
# is inside the real range: this check does not catch it; the producer's
# structures-vs-frame hold does.
PAIR_WARN_FRAC = 0.25
PAIR_FAIL_FRAC = 0.40
PAIR_MEDIAN_WARN_M = 1.5
PAIR_MEDIAN_FAIL_M = 2.5
STATION_MAX_GAP_H = 3        # station record must reach the flight hour within this

EXIT = {"PASS": 0, "WARN": 3, "FAIL": 1}


def survey_stats(survey: Path, boundary_kml: Path) -> dict:
    """p10/p50 of HS (m) inside the boundary, read at ~READ_RES_M."""
    from snowpack_io import kml_to_mask
    with rasterio.open(survey) as s:
        f = max(1, int(round(READ_RES_M / abs(s.res[0]))))
        shape = (max(1, s.height // f), max(1, s.width // f))
        a = s.read(1, out_shape=shape, resampling=Resampling.average,
                   masked=True).astype("float64").filled(np.nan)
        tf = s.transform * s.transform.scale(s.width / shape[1], s.height / shape[0])
    inside = kml_to_mask(boundary_kml, shape, tf)
    v = a[inside & np.isfinite(a)]
    out = {"survey": str(survey), "boundary_cells": int(inside.sum()),
           "cells": int(v.size),
           "cover": float(v.size / inside.sum()) if inside.sum() else 0.0}
    if v.size:
        p10, p50 = np.percentile(v, [SHALLOW_PCT, 50])
        out.update({"p10_m": round(float(p10), 3), "p50_m": round(float(p50), 3)})
    return out


def judge(st: dict) -> tuple[str, list[str]]:
    msgs = []
    if st["cover"] < MIN_BOUNDARY_COVER:
        return "FAIL", [f"survey covers {st['cover']:.0%} of the slope boundary "
                        f"(< {MIN_BOUNDARY_COVER:.0%}); cannot read its level"]
    p10 = st["p10_m"]
    if abs(p10) > FRAME_FAIL_M:
        return "FAIL", [
            f"shallowest 10% of the slope reads {p10:+.2f} m of snow (median "
            f"{st['p50_m']:+.2f} m). A frame mix reads ~{-GEOID_N_M:.1f} m here: the snow "
            "DSM and the ground DEM are probably in different vertical frames (geoid vs "
            "ellipsoid). Ask the producer to reprocess it in NAD83(2011) ellipsoidal "
            "heights against the current ground DEM (docs/deployment.md 2.1)."]
    if abs(p10) > SHALLOW_WARN_M:
        msgs.append(f"no near-bare ground: shallowest 10% reads {p10:+.2f} m (2025-26 range "
                    "-0.57..+0.68 m). Possible after a slope-wide storm, or a datum shift "
                    "from a processing change; check before trusting it.")
        return "WARN", msgs
    return "PASS", msgs


def _grid_1m(boundary_kml: Path):
    """A 1 m grid (transform, shape) over the boundary's bounds, EPSG:6342."""
    import geopandas as gpd
    from rasterio.transform import from_origin
    from config import RASTER_EPSG
    b = gpd.read_file(boundary_kml).to_crs(RASTER_EPSG).total_bounds
    tf = from_origin(np.floor(b[0]), np.ceil(b[3]), READ_RES_M, READ_RES_M)
    shape = (int(np.ceil((b[3] - b[1]) / READ_RES_M)) + 1,
             int(np.ceil((b[2] - b[0]) / READ_RES_M)) + 1)
    return tf, shape


def _read_on(path: Path, tf, shape) -> np.ndarray:
    from rasterio.warp import reproject
    out = np.full(shape, np.nan, dtype="float64")
    with rasterio.open(path) as s:
        reproject(rasterio.band(s, 1), out, src_nodata=s.nodata, dst_nodata=np.nan,
                  dst_transform=tf, dst_crs=s.crs, resampling=Resampling.average)
    return out


def station_change(wx_hs_cm, t0, t1) -> dict:
    """Station HS change (m) between two times, from an hourly HS series in cm.
    `dhs_m` is None when the record does not reach either time."""
    import pandas as pd
    hs = wx_hs_cm.dropna()
    out = {"t0": str(t0), "t1": str(t1),
           "record_end": str(hs.index.max()) if len(hs) else None, "dhs_m": None}
    gap = pd.Timedelta(hours=STATION_MAX_GAP_H)
    if not len(hs) or hs.index.min() > t0 + gap or hs.index.max() < t1 - gap:
        return out
    out["dhs_m"] = round(float(hs.asof(t1) - hs.asof(t0)) / 100.0, 3)
    return out


def pair_stats(survey: Path, prev: Path, boundary_kml: Path,
               stn_dhs_m: Optional[float]) -> dict:
    """Change new - prev inside the boundary, per PAIR_BLOCK_M block, against
    the station change (0 when unknown)."""
    from snowpack_io import kml_to_mask
    tf, shape = _grid_1m(boundary_kml)
    d = _read_on(survey, tf, shape) - _read_on(prev, tf, shape)
    inside = kml_to_mask(boundary_kml, shape, tf)
    d[~inside] = np.nan
    b = int(round(PAIR_BLOCK_M / READ_RES_M))
    H, W = (shape[0] // b) * b, (shape[1] // b) * b
    blk = d[:H, :W].reshape(H // b, b, W // b, b).transpose(0, 2, 1, 3).reshape(H // b, W // b, -1)
    ok = np.isfinite(blk).sum(-1) >= PAIR_MIN_FILL * b * b
    with np.errstate(all="ignore"):
        bm = np.nanmedian(blk[ok], axis=-1) if ok.any() else np.array([])
    ref = stn_dhs_m if stn_dhs_m is not None else 0.0
    r = bm - ref
    out = {"previous": str(prev), "common_cells": int(np.isfinite(d).sum()),
           "blocks": int(bm.size), "station_dhs_m": stn_dhs_m}
    if bm.size:
        out.update({
            "median_change_m": round(float(np.median(bm)), 2),
            "median_vs_station_m": round(float(np.median(r)), 2),
            "blocks_off_frac": round(float((np.abs(r) > PAIR_OFF_M).mean()), 3),
            "blocks_up_frac": round(float((r > PAIR_OFF_M).mean()), 3),
            "blocks_down_frac": round(float((r < -PAIR_OFF_M).mean()), 3),
            "block_p05_p95_m": [round(float(x), 2) for x in np.percentile(r, [5, 95])],
        })
    return out


def judge_pair(pair: Optional[dict], accept: Optional[str] = None) -> tuple[str, list[str]]:
    """Verdict on the change since the previous survey (module docstring)."""
    if not pair or not pair.get("blocks"):
        return "PASS", []
    off, med = pair["blocks_off_frac"], pair["median_vs_station_m"]
    stn = pair["station_dhs_m"]
    ref = ("the station's change" if stn is not None
           else "zero change (no station record for the window)")
    what = (f"{off:.0%} of the slope's {PAIR_BLOCK_M:g} m blocks changed by more than "
            f"{PAIR_OFF_M:g} m from {ref} ({pair['blocks_up_frac']:.0%} up, "
            f"{pair['blocks_down_frac']:.0%} down); the median block is {med:+.2f} m from it")
    if off > PAIR_FAIL_FRAC or abs(med) > PAIR_MEDIAN_FAIL_M:
        lim = (f"limits {PAIR_FAIL_FRAC:.0%} of blocks / {PAIR_MEDIAN_FAIL_M:g} m median; "
               f"real survey pairs 2025-27 reached at most 17% / 0.9 m")
        if accept:
            return "WARN", [f"change since the previous survey is beyond the FAIL limits ({what}; "
                            f"{lim}) but was accepted: {accept}"]
        return "FAIL", [f"the change since the previous survey does not match the weather: {what} "
                        f"({lim}). This is what a failed reconstruction looks like (12-07 Widow: "
                        f"68% / +4.8 m), not snow."]
    if off > PAIR_WARN_FRAC or abs(med) > PAIR_MEDIAN_WARN_M:
        return "WARN", [f"large change since the previous survey: {what} (WARN at "
                        f"{PAIR_WARN_FRAC:.0%} / {PAIR_MEDIAN_WARN_M:g} m). Real after strong "
                        f"wind loading or a large avalanche; check the survey before trusting it."]
    return "PASS", []


def _worst(*verdicts: str) -> str:
    return max(verdicts, key=["PASS", "WARN", "FAIL"].index)


def accept_reason(survey_dir: Path, name: str) -> Optional[str]:
    """The reason in <stem>.ACCEPT next to the survey, if a person wrote one."""
    p = Path(survey_dir) / (Path(name).stem + ".ACCEPT")
    if p.exists():
        return p.read_text().strip() or "(no reason given)"
    return None


def previous_survey(cfg: ProjectConfig, date: dt.date) -> Optional[tuple]:
    """The latest visible (RUNNING/DONE) survey dated before `date`."""
    from pipeline_io import discover_surveys
    prev = [s for s in discover_surveys(cfg) if s[0] < date]
    return prev[-1] if prev else None


def check(cfg: ProjectConfig, survey: Path, date: Optional[dt.date],
          wx_hs_cm=None, accept: Optional[str] = None) -> dict:
    """Level + change checks for one survey. Returns stats with verdict and messages."""
    import pandas as pd
    st = survey_stats(Path(survey), cfg.boundary_kml)
    verdict, msgs = judge(st)
    if verdict != "FAIL" and date is not None:
        prev = previous_survey(cfg, date)
        if prev is None:
            st["pair"] = {"skipped": "no earlier survey this season"}
        else:
            if wx_hs_cm is None:
                try:
                    from pipeline_io import load_weather
                    wx_hs_cm = load_weather(cfg)["HS"]
                except Exception as e:        # no station cache: judge against zero
                    print(f"  station record not readable: {e}")
            h = pd.Timedelta(hours=cfg.flight_hour_utc)
            t0, t1 = pd.Timestamp(prev[0]) + h, pd.Timestamp(date) + h
            stn = (station_change(wx_hs_cm, t0, t1) if wx_hs_cm is not None
                   else {"t0": str(t0), "t1": str(t1), "record_end": None, "dhs_m": None})
            pair = pair_stats(Path(survey), prev[1], cfg.boundary_kml, stn["dhs_m"])
            pair.update(previous_date=prev[0].isoformat(), station=stn)
            st["pair"] = pair
            pv, pm = judge_pair(pair, accept)
            verdict, msgs = _worst(verdict, pv), msgs + pm
    st.update({"verdict": verdict, "messages": msgs, "accepted": accept})
    return st


def _ready_record(survey: Path) -> Optional[dict]:
    """The producer's READY body, as kept in the survey's marker (if any)."""
    try:
        import survey_markers as sm
        state = sm.state_of(survey)
        if state is None:
            return None
        rec = json.loads(sm.marker_path(survey, state).read_text() or "{}")
        return rec.get("ready", rec if "producer" in rec else None)
    except Exception:
        return None


def report_text(st: dict, slope: str, date, ready: Optional[dict] = None) -> str:
    """The alert email body: verdict, what it means, the numbers, what to do."""
    v = st["verdict"]
    name = Path(st["survey"]).name
    head = {"FAIL": "NOT PROCESSED: the run stopped before any state changed; the survey is "
                    "marked FAILED and nothing downstream saw it.",
            "WARN": "PROCESSED with a warning: the run continued.",
            "PASS": "passed."}[v]
    L = [f"{slope} survey {date} ({name}): {v}", head, ""]
    if st.get("messages"):
        L += ["Why:"] + [f"  - {m}" for m in st["messages"]] + [""]
    L.append("Snow height inside the slope boundary:")
    if "p10_m" in st:
        L.append(f"  coverage {st['cover']:.0%}, shallowest 10% {st['p10_m']:+.2f} m, "
                 f"median {st['p50_m']:+.2f} m (2025-26: p10 -0.57..+0.68, median -0.06..+1.43 m)")
    else:
        L.append(f"  coverage {st['cover']:.0%}")
    pr = st.get("pair")
    if pr and pr.get("skipped"):
        L.append(f"Change since the previous survey: not checked ({pr['skipped']}).")
    elif pr:
        stn = pr.get("station") or {}
        s_txt = (f"{pr['station_dhs_m']:+.2f} m" if pr.get("station_dhs_m") is not None
                 else f"unknown (station record ends {stn.get('record_end')})")
        L += [f"Change since the previous survey ({pr['previous_date']}):",
              f"  station HS change {stn.get('t0', '')[:16]} -> {stn.get('t1', '')[:16]} UTC: {s_txt}"]
        if pr.get("blocks"):
            L += [f"  survey change, median {PAIR_BLOCK_M:g} m block: {pr['median_change_m']:+.2f} m "
                  f"({pr['median_vs_station_m']:+.2f} m from the station)",
                  f"  blocks more than {PAIR_OFF_M:g} m from the station change: "
                  f"{pr['blocks_off_frac']:.0%} ({pr['blocks_up_frac']:.0%} up, "
                  f"{pr['blocks_down_frac']:.0%} down) of {pr['blocks']}; "
                  f"5-95% range {pr['block_p05_p95_m'][0]:+.2f}..{pr['block_p05_p95_m'][1]:+.2f} m",
                  f"  limits: WARN {PAIR_WARN_FRAC:.0%} / {PAIR_MEDIAN_WARN_M:g} m, "
                  f"FAIL {PAIR_FAIL_FRAC:.0%} / {PAIR_MEDIAN_FAIL_M:g} m"]
        else:
            L.append("  the two surveys share no blocks inside the boundary")
    if st.get("accepted"):
        L.append(f"Accepted by a person: {st['accepted']}")
    if ready:
        qa = ready.get("qa") or {}
        al = qa.get("alignment") or {}
        flights = ", ".join(ready.get("flights") or {})
        L += ["", "Producer record (READY):",
              f"  flights {flights or '?'}; ODM images {al.get('images_reconstructed')} of "
              f"{al.get('images_submitted')} reconstructed",
              f"  QA status {qa.get('status')}; failed checks: "
              f"{', '.join(qa.get('failed_checks') or []) or 'none'}",
              f"  forced past a hold: {ready.get('forced_on_hold') or 'no'}; frame shift: "
              f"{(ready.get('frame_shift') or {}).get('source') or 'none'}",
              f"  DSM: {ready.get('dsm')}"]
        if qa.get("final_dsm"):
            L.append(f"  orthophoto: {Path(qa['final_dsm']).parent.parent / 'odm_orthophoto' / 'odm_orthophoto.tif'}")
    L += ["", "What to do:"]
    stem = Path(st["survey"]).stem
    if v == "FAIL" and pr and pr.get("blocks") and not any("vertical frames" in m or "covers" in m
                                                          for m in st["messages"]):
        L += ["  Look at the orthophoto and the DSM. If the survey is bad, leave it FAILED; the",
              "  chain carries on from the previous survey. If the change is real (a large",
              "  avalanche, extreme loading), write the reason into",
              f"    {Path(st['survey']).parent / (stem + '.ACCEPT')}",
              "  and rename the survey's .FAILED marker to .READY; the next cron tick reruns it."]
    elif v == "FAIL":
        L += ["  Have the producer reprocess the survey (frame or coverage), then rename the",
              "  .FAILED marker to .READY."]
    elif v == "WARN":
        L += ["  Check the survey. If it is bad, mark it FAILED and rebuild from the previous",
              "  survey (it is already in the model state)."]
    else:
        L.append("  nothing.")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--toml", required=True, type=Path)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--survey-date", type=dt.date.fromisoformat,
                   help="default: the latest visible survey")
    g.add_argument("--survey", type=Path, help="a snow-height raster, by path")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--text", type=Path, help="write the plain-text report (alert body) here")
    ap.add_argument("--fetch-station", action="store_true",
                    help="bring the station cache up to now first (aws_ingest)")
    a = ap.parse_args(argv)

    cfg = ProjectConfig.from_toml(a.toml)
    survey, date = a.survey, a.survey_date
    if survey is None:
        from pipeline_io import discover_surveys
        surveys = discover_surveys(cfg)
        if a.survey_date is not None:
            surveys = [s for s in surveys if s[0] == a.survey_date]
        if not surveys:
            print("survey_check: no matching survey", file=sys.stderr)
            return 2
        date, survey = surveys[-1]
    else:
        from pipeline_io import parse_survey_date
        try:
            date = parse_survey_date(Path(survey).name)
        except Exception:
            date = None                 # not a survey name: level checks only
    if a.fetch_station:
        try:
            from aws_ingest import fetch_and_cache
            fetch_and_cache(cfg)
        except Exception as e:          # a stale record is reported, not fatal
            print(f"  station fetch failed: {type(e).__name__}: {e}")
    try:
        st = check(cfg, Path(survey), date,
                   accept=accept_reason(Path(survey).parent, Path(survey).name))
    except Exception as e:  # unreadable raster or KML
        print(f"survey_check: cannot read {survey}: {e}", file=sys.stderr)
        return 2
    verdict = st["verdict"]
    st["thresholds"] = {"frame_fail_m": FRAME_FAIL_M, "shallow_warn_m": SHALLOW_WARN_M,
                        "min_boundary_cover": MIN_BOUNDARY_COVER, "pair_block_m": PAIR_BLOCK_M,
                        "pair_off_m": PAIR_OFF_M, "pair_warn_frac": PAIR_WARN_FRAC,
                        "pair_fail_frac": PAIR_FAIL_FRAC,
                        "pair_median_warn_m": PAIR_MEDIAN_WARN_M,
                        "pair_median_fail_m": PAIR_MEDIAN_FAIL_M}
    text = report_text(st, cfg.slope_name, date or "?", _ready_record(Path(survey)))
    print(f"Survey check: {Path(survey).name}")
    print("\n".join("  " + l for l in text.splitlines()))
    print(f"  RESULT {verdict}")
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(st, indent=2))
    if a.text:
        a.text.parent.mkdir(parents=True, exist_ok=True)
        a.text.write_text(text)
    return EXIT[verdict]


if __name__ == "__main__":
    sys.exit(main())
