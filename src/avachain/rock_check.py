"""rock_check.py: the snow height a survey reads on ground that shows no snow.

    python src/avachain/rock_check.py --config slopes/survey_producer.toml --group 261226_profwidow

Ron, 2026-12-28. The 2026-12-19 Widow survey read 1.0-1.2 m of snow on scree that is bare
in its own orthophoto, and 12-26 read 0.6 m on the same scree, so most of the "wind scour"
between them was survey error. Nothing caught it: Professor and Widow have no structures,
the GCP targets are buried, and survey_check compares with the station only beyond 2.5 m.

Per site (a box in EPSG:6342 around rock that stays exposed): the pixels that are dark in
THIS flight's orthophoto and not blue shade, delivered DSM minus ground model there, median.
Rock is picked per flight, never from a fixed mask: a site that is snowed in gives "too
little rock", not a snow depth. The survey's reading is the median over the sites; the range
over the sites says whether one number describes it (12-19: 0.6 to 1.3 m).

`fit_dz_m` / `fit_en_m` move the ground model sideways (up to FIT_M) to the smallest spread.
Flights sit up to ~1 m apart sideways and on a slope that reads as height. Information only.

A reading over warn_m mails a warning. It never holds, corrects or stops a survey.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np

RES_M = 0.10
FIT_M = 1.5
DARK_FRAC = 0.72        # of the box's 85th percentile brightness (the snow)
SHADE_BLUE_RED = 1.18   # shaded snow is dark and blue; rock is not
MIN_ROCK_M2 = 5.0
WARN_M = 0.3


def _box(path, bands, x0, y0, x1, y1):
    """Cells of RES_M over a box, indexed by coordinate (ODM's WGS84 label is wrong,
    CLAUDE.md "CRS"); NaN outside the raster and on nodata."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds
    h, w = round((y1 - y0) / RES_M), round((x1 - x0) / RES_M)
    shape = (h, w) if isinstance(bands, int) else (len(bands), h, w)
    with rasterio.open(path) as s:
        a = s.read(bands, window=from_bounds(x0, y0, x1, y1, s.transform), boundless=True,
                   masked=True, out_shape=shape, resampling=Resampling.average)
    return np.where(np.ma.getmaskarray(a), np.nan, a.data).astype("f4")


def rock_mask(rgb: np.ndarray) -> np.ndarray:
    v = rgb.mean(0)
    v = np.where(v > 0, v, np.nan)
    if not np.isfinite(v).any():
        return np.zeros(v.shape, bool)
    with np.errstate(invalid="ignore"):
        return (v < DARK_FRAC * np.nanpercentile(v, 85)) & (rgb[2] <= SHADE_BLUE_RED * rgb[0])


def measure_site(dsm, ortho, dem, box, ortho_shift=(0.0, 0.0)) -> dict:
    """@param ortho_shift: (E, N) that was subtracted from the DSM but not from the orthophoto."""
    x0, y0, x1, y1 = map(float, box)
    dx, dy = ortho_shift
    z = _box(dsm, 1, x0, y0, x1, y1)
    rock = rock_mask(_box(ortho, [1, 2, 3], x0 + dx, y0 + dy, x1 + dx, y1 + dy)) & np.isfinite(z)
    k = round(FIT_M / RES_M)
    g = _box(dem, 1, x0 - FIT_M, y0 - FIT_M, x1 + FIT_M, y1 + FIT_M)
    H, W = z.shape
    rock &= np.isfinite(g[k:k + H, k:k + W])
    out = {"rock_m2": round(float(rock.sum()) * RES_M ** 2, 1)}
    if out["rock_m2"] < MIN_ROCK_M2:
        return {**out, "dz_m": None, "note": "too little rock visible"}

    def at(i, j):
        e = z[rock] - g[k + i:k + i + H, k + j:k + j + W][rock]
        m = float(np.nanmedian(e))
        return m, 1.4826 * float(np.nanmedian(np.abs(e - m)))
    m, s = at(0, 0)
    fs, fm, i, j = min((at(i, j)[::-1] + (i, j) for i in range(-k, k + 1) for j in range(-k, k + 1)))
    return {**out, "dz_m": round(m, 2), "spread_m": round(s, 2), "fit_dz_m": round(fm, 2),
            "fit_spread_m": round(fs, 2), "fit_en_m": [round(j * RES_M, 1), round(-i * RES_M, 1)]}


def check(dsm, ortho, sites: dict, dems: dict, ortho_shift=(0.0, 0.0), warn_m: float = WARN_M) -> dict:
    """@param sites: name -> {"slope": key of dems, "box": [e0, n0, e1, n1]}."""
    res = {n: {"slope": s["slope"], **measure_site(dsm, ortho, dems[s["slope"]], s["box"], ortho_shift)}
           for n, s in sites.items()}
    slopes = {}
    for sl in sorted({s["slope"] for s in sites.values()}):
        v = [r["dz_m"] for r in res.values() if r["slope"] == sl and r["dz_m"] is not None]
        slopes[sl] = ({"n": len(v), "dz_m": round(float(np.median(v)), 2), "min_m": min(v), "max_m": max(v)}
                      if v else {"n": 0, "dz_m": None})
    return {"warn_m": warn_m, "sites": res, "slopes": slopes,
            "warn": sorted(k for k, s in slopes.items() if s["dz_m"] is not None and abs(s["dz_m"]) > warn_m)}


def report(rec: dict) -> str:
    out = []
    for k, s in rec["slopes"].items():
        out.append(f"{k}: " + (f"{s['dz_m']:+.2f} m on bare rock ({s['n']} site(s), {s['min_m']:+.2f} to "
                               f"{s['max_m']:+.2f})" if s["n"] else "no exposed rock found, not checked"))
        for n, r in rec["sites"].items():
            if r["slope"] == k:
                out.append(f"    {n}: " + (r["note"] if r["dz_m"] is None else
                           f"{r['dz_m']:+.2f} m, spread {r['spread_m']:.2f}, {r['rock_m2']:.0f} m2 of rock"))
    return "\n".join(out)


def for_group(cfg: dict, group: str, dsm, ortho, ortho_shift) -> Optional[dict]:
    """The check for a producer flight group, or None when it has no [rock_check.<group>]."""
    c = cfg.get("rock_check", {}).get(group)
    if not c:
        return None
    from config import ProjectConfig
    dems = {s["slope"]: ProjectConfig.from_toml(Path(cfg["slopes"][s["slope"]]["toml"])).dem_path
            for s in c["sites"].values()}
    return check(dsm, ortho, c["sites"], dems, ortho_shift, float(c.get("warn_m", WARN_M)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--group", required=True, help="group id, e.g. 261226_profwidow")
    ap.add_argument("--dsm", type=Path, help="the delivered DSM, when it is not the group's own (a hand delivery)")
    ap.add_argument("--shift", type=float, nargs=2, default=None, metavar=("E", "N"),
                    help="with --dsm: the E N difference subtracted from it")
    a = ap.parse_args()
    import survey_producer as sp
    cfg = sp.load_config(a.config)
    work = sp.group_dir(cfg, a.group) / "work"
    g = sp.read_group(cfg, a.group) or {}
    fs = g.get("frame_shift") or {}
    dsm = a.dsm or fs.get("dsm") or json.loads((work / "qa.json").read_text())["final_dsm"]
    shift = a.shift or ((0, 0) if a.dsm else (fs.get("enu_m") or (0, 0))[:2])
    rec = for_group(cfg, a.group.split("_", 1)[1], dsm, sp.group_ortho(work), shift)
    print(report(rec) if rec else "no [rock_check] for this group")
    return 0


if __name__ == "__main__":
    sys.exit(main())
