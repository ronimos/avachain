#!/usr/bin/env python
"""Clickable cluster map of the live SNOWPACK profiles, one data file per slope.

    python src/avachain/profile_map.py --toml slopes/Widow/slope_config.toml [--out DIR]

Writes DIR/index.html, DIR/data/<slope>.js and one symlink per cluster in
DIR/pro/<slope>/ (only the .pro files: a link to the output folder itself would
expose the restart files and the stores). The page reads the .pro the browser
asks for, so a profile is always the live one; the map, snow heights, events and
releases are as of the last run of this script. Reads the pipeline's files,
writes nothing under them. DIR is public (every profile of the slope), so a slope
has a map only when its TOML has [profile_map] out_dir; install.py then puts the
step in both run scripts.
"""
import argparse
import base64
import io
import json
import os
import re
import shutil
import sys
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from PIL import Image
from rasterio.features import shapes
from shapely.geometry import shape

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ProjectConfig                      # noqa: E402
from analysis_pipeline import kml_to_mask             # noqa: E402

NODATA = 65535
FEATURES = {"min_sk38": 2, "slab_thickness": 2, "slab_density": 0, "rc_wl": 2}


def ring_path(rings, inv) -> str:
    """SVG path, in grid-pixel units, of rings given in map coordinates."""
    out = []
    for ring in rings:
        p = [inv * (x, y) for x, y, *_ in ring]
        out.append("M" + "L".join(f"{a:.1f},{b:.1f}" for a, b in p[:-1]) + "Z")
    return "".join(out)


def geom_path(geom, inv) -> str:
    geoms = getattr(geom, "geoms", [geom])
    return "".join(ring_path([g.exterior.coords, *(i.coords for i in g.interiors)], inv)
                   for g in geoms)


def cluster_paths(cm) -> dict:
    """{cluster id: (path, label x, label y)} in pixel units."""
    d = {}
    for g, v in shapes(cm.astype("int32"), mask=cm > 0, connectivity=4):
        d.setdefault(int(v), []).append(g["coordinates"])
    out = {}
    for cid, polys in d.items():
        path = "".join("M" + "L".join(f"{int(x)},{int(y)}" for x, y in r[:-1]) + "Z"
                       for p in polys for r in p)
        big = shape({"type": "Polygon", "coordinates": max(polys, key=lambda p: len(p[0]))})
        c = big.representative_point()
        out[cid] = (path, round(c.x, 1), round(c.y, 1))
    return out


def hillshade_png(dem) -> str:
    z = np.where(np.isfinite(dem), dem, np.nanmedian(dem))
    gy, gx = np.gradient(z)
    sl, asp = np.arctan(np.hypot(gx, gy)), np.arctan2(-gx, gy)
    az, alt = np.radians(315), np.radians(40)
    h = np.sin(alt) * np.cos(sl) + np.cos(alt) * np.sin(sl) * np.cos(az - asp)
    a = np.dstack([np.clip(h * 255, 0, 255), np.where(np.isfinite(dem), 255, 0)]).astype("u1")
    b = io.BytesIO()
    Image.fromarray(a, "LA").save(b, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def read_series(path) -> dict:
    """{time 'YYYY-MM-DDTHH:MM': (HS_mod cm, ski_pen m)} of one SNOWPACK .smet.

    HS_mod equals the .pro height to 0.01 cm. The Zarr store does not: it keeps
    338 layers and drops the snow above them (981 Widow clusters on 2026-12-28).
    """
    out, i, k = {}, None, None
    try:
        with open(path) as fh:
            for line in fh:
                if line.startswith("fields"):
                    names = line.split("=", 1)[1].split()
                    i, k = names.index("HS_mod"), names.index("ski_pen")
                elif line[:2] == "20" and i is not None:
                    r = line.split()
                    out[r[0][:16]] = (float(r[i]), float(r[k]))
    except FileNotFoundError:
        pass
    return out


def encode(a, scale):
    """uint16 of a * scale; SNOWPACK's -999 and missing steps become NODATA."""
    bad = ~np.isfinite(a) | (a < 0)
    return np.where(bad, NODATA, np.clip(np.round(np.where(bad, 0, a) * scale), 0, NODATA - 1)).astype("<u2")


def series(cfg, ids, workers=8):
    """(times, HS in cm, ski penetration in mm, number of observed steps)."""
    files = [cfg.pro_dir / f"cluster_{c:04d}_cluster_{c:04d}.smet" for c in ids]
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(read_series, files, chunksize=64))
    times = sorted(set().union(*rows))
    if not times:
        raise SystemExit(f"no SNOWPACK .smet output in {cfg.pro_dir}")
    at = {t: n for n, t in enumerate(times)}
    a = np.full((2, len(times), len(ids)), np.nan)
    for j, r in enumerate(rows):
        for t, v in r.items():
            a[:, at[t], j] = v
    with xr.open_zarr(str(cfg.zarr_path), consolidated=False) as ds:
        last = pd.Timestamp(ds.time.values[-1]).strftime("%Y-%m-%dT%H:%M")
    return times, encode(a[0], 1), encode(a[1], 1000), sum(t <= last for t in times)


def events(cfg) -> list:
    p = cfg.analysis_dir / "avalanche_events.json"
    if not p.exists():
        return []
    return [{"period": k, "label": v.get("label"), "time": v["event_timestamp"][:16],
             "reinit": bool(v.get("reinit_needed")), "source": "model"}
            for k, v in json.loads(p.read_text()).items() if v.get("event_timestamp")]


def releases(cfg, inv):
    """(set name, [release per trigger]) of the newest published model set."""
    for day in sorted((p for p in cfg.scenarios_dir.glob("20??-??-??") if p.is_dir()), reverse=True):
        for d in (day / "T_0", day):
            s = d / "summary.csv"
            if not s.exists():
                continue
            t = pd.read_csv(s)
            out = []
            for trig, q in t.groupby("trigger_cluster"):
                q = q.iloc[(q.depth_percentile - 50).abs().argsort().values]
                gj = json.loads((d / "scenarios" / q.scenario_id.iloc[0] / "release.geojson").read_text())
                out.append({"trigger": int(trig), "area": round(float(q.release_area_m2.iloc[0])),
                            "depth": round(float(q.mean_depth_m.iloc[0]), 2),
                            "d": "".join(geom_path(shape(f["geometry"]), inv) for f in gj["features"])})
            return day.name, out
    return None, []


def latest_features(cfg):
    c = list(cfg.analysis_dir.glob("forecast/*/T_0/all_start_zone_features_*.csv"))
    c = c or list(cfg.analysis_dir.glob("all_start_zone_features_*.csv"))
    if not c:
        return None, pd.DataFrame()
    p = max(c, key=lambda x: re.findall(r"\d{4}-\d\d-\d\d", x.name)[0])
    return re.findall(r"\d{4}-\d\d-\d\d", p.name)[0], pd.read_csv(p, index_col=0)


def link_profiles(cfg, ids, dst: Path) -> int:
    dst.mkdir(parents=True, exist_ok=True)
    want = {f"cluster_{c:04d}_cluster_{c:04d}.pro" for c in ids}
    for old in dst.iterdir():
        if old.is_symlink() and (old.name not in want
                                 or os.readlink(old) != str(cfg.pro_dir / old.name)):
            old.unlink()                              # ids change with a new cluster map
    n = 0
    for w in sorted(want):
        if (cfg.pro_dir / w).exists():
            if not (dst / w).is_symlink():
                (dst / w).symlink_to(cfg.pro_dir / w)
            n += 1
    return n


def build(cfg, out: Path, observed: list) -> dict:
    with rasterio.open(cfg.analysis_dir / "cluster_map.tif") as s:
        cm, tf = s.read(1), s.transform
    with rasterio.open(cfg.resampled_dir / "dem_1m.tif") as s:
        dem = s.read(1).astype("f4")
        dem[dem == s.nodata] = np.nan
    zone = kml_to_mask(cfg.start_zone_kml, dem.shape, tf)
    r, c = np.where(cm > 0)
    r0, r1, c0, c1 = max(r.min() - 8, 0), r.max() + 9, max(c.min() - 8, 0), c.max() + 9
    cm, dem, zone = cm[r0:r1, c0:c1], dem[r0:r1, c0:c1], zone[r0:r1, c0:c1]
    tf = tf * rasterio.Affine.translation(c0, r0)
    inv = ~tf
    paths = cluster_paths(cm)
    ids = sorted(paths)
    t, hs, pen, n_obs = series(cfg, ids)
    fdate, f = latest_features(cfg)
    f = f[~f.index.duplicated()] if len(f) else f
    feats = {k: [None if pd.isna(v) else round(float(v), dp) for v in f[k].reindex(ids)]
             for k, dp in FEATURES.items() if k in f}
    zp = "".join("M" + "L".join(f"{int(x)},{int(y)}" for x, y in ring[:-1]) + "Z"
                 for g, v in shapes(zone.astype("u1"), mask=zone, connectivity=4)
                 for ring in g["coordinates"])
    rdate, rel = releases(cfg, inv)
    ev = events(cfg)
    for o in observed:
        gj = json.loads(Path(o["geojson"]).read_text())
        ev.append({"period": o["name"], "label": "observed avalanche", "time": o["time"],
                   "reinit": False, "source": "observed", "note": o.get("note", ""),
                   "shapes": [{"name": x["properties"].get("name", ""),
                               "d": geom_path(shape(x["geometry"]), inv)} for x in gj["features"]]})
    name = cfg.slope_name
    d = {"slope": name, "built": pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M"),
         "w": cm.shape[1], "h": cm.shape[0], "x0": tf.c, "y0": tf.f, "res": tf.a,
         "hill": hillshade_png(dem), "zone": zp, "ids": ids,
         "paths": [paths[i][0] for i in ids], "lab": [paths[i][1:] for i in ids],
         "times": t, "n_obs": n_obs,
         "hs": base64.b64encode(hs.tobytes()).decode(), "pen": base64.b64encode(pen.tobytes()).decode(), "feat_date": fdate, "feat": feats,
         "events": sorted(ev, key=lambda e: e["time"]), "rel_date": rdate, "rel": rel}
    (out / "data").mkdir(parents=True, exist_ok=True)
    tmp = out / "data" / f".{name}.js.tmp"
    tmp.write_text("window.PM=window.PM||{};PM[%s]=%s;" % (json.dumps(name), json.dumps(d, separators=(",", ":"))))
    os.replace(tmp, out / "data" / f"{name}.js")
    d["n_pro"] = link_profiles(cfg, ids, out / "pro" / name)
    shutil.copyfile(Path(__file__).with_name("profile_map.html"), out / "index.html")
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--toml", required=True)
    ap.add_argument("--out", type=Path, help="default: [profile_map] out_dir in the TOML")
    ap.add_argument("--observed", type=Path,
                    help="JSON list of observed avalanches: name, time (UTC), geojson, note "
                         "(default: [profile_map] observed)")
    a = ap.parse_args()
    cfg = ProjectConfig.from_toml(a.toml)
    pm = tomllib.loads(Path(a.toml).read_text()).get("profile_map", {})
    out = a.out or (Path(pm["out_dir"]) if pm.get("out_dir") else None)
    if out is None:
        ap.error("no --out and no [profile_map] out_dir in the TOML")
    obs = a.observed or (Path(pm["observed"]) if pm.get("observed") else None)
    d = build(cfg, out, json.loads(obs.read_text()) if obs else [])
    print(f"{d['slope']}: {len(d['ids'])} clusters, {d['n_pro']} profiles, {len(d['times'])} steps "
          f"({d['times'][0]} .. {d['times'][-1]}), {len(d['events'])} events, {len(d['rel'])} releases ({d['rel_date']})")


if __name__ == "__main__":
    main()
