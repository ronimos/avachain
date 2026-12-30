"""survey_grade.py: a quality grade (GOOD / REVIEW / REJECT) for a snow-height survey. REPORT ONLY.

    python src/avachain/survey_grade.py --toml T [--survey-date YYYY-MM-DD | --survey FILE] [--json out.json]

Ron, 2026-12-30: reject the bad surveys, use the good ones, use and flag the ones in between and
judge those again at the next survey. This is the first step: the grade is written down and mailed.
Nothing reads it, holds a survey, or changes what the model gets.

survey_check.py stops frame mix-ups and total failures. It passed Professor 12-29, whose photos
aligned (0.61 px, all RTK fixed) but whose surface broke up on smooth, flat-lit snow, with holes to
-7 m in the start zone. The grade reads the start zone itself, on a 1 m grid:

  lumpy   share of cells more than LUMP_M off the median of the LUMP_WIN_M square around them.
          Snow buries roughness; a failed dense reconstruction makes it.
  below   share of cells under -BELOW_M of snow.
  height  what bare rock reads (rock_check.py), where the slope has sites. It can only REJECT once
          the survey has been height-corrected (`height_corrected`): an even error is correctable,
          so an uncorrected one is REVIEW.
  change  median change since the previous survey against the station (survey_check's pair).
          REVIEW at most: wind really moves that much snow.

The worst measure sets the grade.

Where the limits come from (2026-12-30, 20 surveys of 2026-27 on three slopes and 23 of 2025-26 on
Professor). Lumpy: the four broken surveys (Professor 12-12, 12-19, 12-29; Widow 12-07) read
27-45 %, all others of 2026-27 at most 13 %; in 2025-26 21 of 23 read at most 5 %, and the other two
(02-19, 03-02; 19-23 %) were already distrusted. Below: Professor 12-12 and 12-29 and Sisters 12-03
(misplaced, not lumpy) read 12-16 %, most others 0-3 %. The limits sit in those gaps; they rest on
about five bad surveys. Height and change limits are judgement, not fitted. Widow reads 10-13 % on
surveys nobody has called broken, so it often lands in REVIEW.

Ruled out: features matched per photo (the broken Widow 12-07 flight had as many as the best).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

LUMP_M = 1.0
LUMP_WIN_M = 21              # odd: a centred window on the 1 m grid
BELOW_M = 0.5
MIN_ZONE_COVER = 0.5         # less of the start zone than this cannot be graded

# (GOOD up to and including, REJECT above); in between is REVIEW
LUMPY_FRAC = (0.10, 0.20)
BELOW_FRAC = (0.03, 0.10)
HEIGHT_M = (0.2, 0.5)
CHANGE_REVIEW_M = 0.5

GRADES = ("GOOD", "REVIEW", "REJECT")


def surface(hs: np.ndarray, zone: np.ndarray) -> dict:
    """Lumpy and below-ground shares of the zone. `hs` in m on a 1 m grid, NaN = no data."""
    from scipy.ndimage import median_filter
    v = hs[zone]
    ok = np.isfinite(v)
    out = {"zone_cells": int(zone.sum()), "zone_cover": round(float(ok.mean()), 3) if v.size else 0.0}
    if out["zone_cover"] < MIN_ZONE_COVER:
        return out
    # gaps take the zone median so the filter has no NaN; they are not counted themselves
    filled = np.where(np.isfinite(hs), hs, np.median(v[ok]))
    off = np.abs(filled - median_filter(filled, size=LUMP_WIN_M))[zone][ok]
    out.update(lumpy_frac=round(float((off > LUMP_M).mean()), 3),
               below_frac=round(float((v[ok] < -BELOW_M).mean()), 3),
               median_m=round(float(np.median(v[ok])), 2))
    return out


def measure(survey: Path, start_zone_kml: Path) -> dict:
    from snowpack_io import kml_to_mask
    from survey_check import _grid_1m, _read_on
    from rasterio.transform import from_origin
    tf, (h, w) = _grid_1m(start_zone_kml)
    p = LUMP_WIN_M               # the snow around the zone, for the windows at its edge
    tf, shape = from_origin(tf.c - p, tf.f + p, 1.0, 1.0), (h + 2 * p, w + 2 * p)
    return surface(_read_on(Path(survey), tf, shape), kml_to_mask(start_zone_kml, shape, tf))


def _band(value: float, limits) -> str:
    return "GOOD" if value <= limits[0] else "REVIEW" if value <= limits[1] else "REJECT"


def grade(surf: dict, rock_dz_m: Optional[float] = None, change_vs_station_m: Optional[float] = None,
          height_corrected: bool = False, height_uncertain: Optional[str] = None) -> dict:
    """The grade and one entry per measure. A measure with no reading is left out and named."""
    if "lumpy_frac" not in surf:
        return {"grade": None, "measures": {}, "missing": ["lumpy", "below"], **surf,
                "why": [f"only {surf['zone_cover']:.0%} of the start zone has data: not graded"]}
    m, why, missing = {}, [], []

    def add(name, value, g, text):
        m[name] = {"value": value, "grade": g}
        if g != "GOOD":
            why.append(text)
    v = surf["lumpy_frac"]
    add("lumpy", v, _band(v, LUMPY_FRAC), f"uneven surface: {v:.0%} of the start zone is more than {LUMP_M:g} m "
        f"off the snow around it (good to {LUMPY_FRAC[0]:.0%}, reject over {LUMPY_FRAC[1]:.0%})")
    v = surf["below_frac"]
    add("below", v, _band(v, BELOW_FRAC), f"{v:.0%} of the start zone reads more than {BELOW_M:g} m below ground "
        f"(good to {BELOW_FRAC[0]:.0%}, reject over {BELOW_FRAC[1]:.0%})")
    if rock_dz_m is None:
        missing.append("height")
    else:
        g = _band(abs(rock_dz_m), HEIGHT_M)
        if g == "REJECT" and not height_corrected:
            g = "REVIEW"
        text = (f"height corrected; the correction misses rock it was not fitted to by {rock_dz_m:.2f} m"
                if height_corrected else f"bare rock reads {rock_dz_m:+.2f} m: the height needs correcting")
        if height_uncertain:
            g = max(g, "REVIEW", key=GRADES.index)
            text += f"; uncertain: {height_uncertain}"
        add("height", rock_dz_m, g, text)
    if change_vs_station_m is None:
        missing.append("change")
    else:
        g = "REVIEW" if abs(change_vs_station_m) > CHANGE_REVIEW_M else "GOOD"
        add("change", change_vs_station_m, g, f"median change since the previous survey is "
            f"{change_vs_station_m:+.2f} m from the station's: wind, or survey error")
    return {"grade": max((x["grade"] for x in m.values()), key=GRADES.index), "measures": m,
            "missing": missing, "why": why, **surf}


def for_survey(cfg, survey: Path, rocks: Optional[dict] = None, pair: Optional[dict] = None,
               name: Optional[str] = None, tilt: Optional[dict] = None) -> dict:
    """`rocks` is rock_check's record, `pair` survey_check's, `tilt` survey_tilt's for this slope;
    any may be missing. For a corrected survey the height reading is the fit's miss on rock it did
    not see: rock_check reads the DSM as measured, and the fit's own residual is ~0 by design."""
    dz, done = (((rocks or {}).get("slopes") or {}).get(name or "") or {}).get("dz_m"), False
    if (tilt or {}).get("dsm"):
        dz, done = tilt["unseen_rock_m"][tilt["model"].replace(" ", "_")], True
    return {"mode": "report_only", **grade(measure(survey, cfg.start_zone_kml), dz,
                                           (pair or {}).get("median_vs_station_m"), done,
                                           tilt.get("uncertain") if done else None)}


def report(rec: dict) -> str:
    L = [f"survey grade {rec['grade'] or 'not graded'} (report only)"]
    if rec["measures"]:
        L.append("  start zone: " + f"{rec['lumpy_frac']:.0%} lumpy, {rec['below_frac']:.0%} below ground, "
                 f"median {rec['median_m']:+.2f} m, {rec['zone_cover']:.0%} covered")
    L += [f"  - {w}" for w in rec["why"]]
    if rec["measures"] and rec["missing"]:
        L.append(f"  not measured: {', '.join(rec['missing'])}")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--toml", required=True, type=Path)
    x = ap.add_mutually_exclusive_group()
    x.add_argument("--survey-date", type=dt.date.fromisoformat, help="default: every visible survey")
    x.add_argument("--survey", type=Path, help="a snow-height raster, by path (also one marked FAILED)")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    from config import ProjectConfig
    from survey_check import _ready_record
    cfg = ProjectConfig.from_toml(a.toml)
    if a.survey:
        surveys = [a.survey]
    else:
        from pipeline_io import discover_surveys
        surveys = [p for d, p in discover_surveys(cfg) if a.survey_date in (None, d)]
    if not surveys:
        print("survey_grade: no matching survey", file=sys.stderr)
        return 2
    out = {}
    for s in surveys:
        r = _ready_record(Path(s)) or {}
        rec = for_survey(cfg, s, r.get("rock_check"), (r.get("survey_check") or {}).get("pair"), r.get("path"),
                         r.get("survey_tilt"))
        out[Path(s).name] = rec
        print(f"{Path(s).name}: {report(rec)}", flush=True)
    if a.json:
        a.json.write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
