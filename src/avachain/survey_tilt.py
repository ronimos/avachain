"""survey_tilt.py: a height correction per slope and flight, from bare rock and treetops.

    python src/avachain/survey_tilt.py --config slopes/survey_producer.toml --group 261226_profwidow \
           [--dsm D --shift E N] [--json out.json] [--write-dir DIR]

Ron, 2026-12-28. Professor/Widow surveys sit up to ~1 m too high, and by more in one place than
another (12-19 on bare rock: +1.1 m in the west, +0.7 m on the Widow start zone's rock bands).

  rock   20 m tiles of rock visible in THIS flight's orthophoto, delivered DSM minus ground
         (rock_check.py's idea, over whole areas). Should read 0.
  trees  treetop now minus treetop on the snow-free drone surface, single trees. One tree
         scatters ~0.7 m, so they only count as a crowd. Only where the reference surface has
         the trees and reads ~0 against rock (Professor; Widow's trees read -2 m on every flight).

Each slope gets its own fit, on the control around its start zone: one height or a tilted plane,
whichever better predicts control it has not seen (60 m blocks left out). One plane for the whole
flight was tried first: it left Professor's trees 0.5 m off on 12-19 against 0.2, because the
error is not a plane over 800 m. Trees in the forest below the start zones are left out for the
same reason: they sit 0.6-0.7 m off any plane, either way.

Every slope with MIN_OWN_TILES rock tiles of its own is corrected (Ron, 2026-12-30); with fewer it
is left as measured. A fit is marked `uncertain` unless all of these hold: the 90 % range (blocks resampled: neighbouring tiles are not
independent) of its start-zone mean is within +-MAX_HALF_M, and of 95 % of its cells within
+-MAX_CELL_HALF_M; no part of its control sits more than MAX_MISFIT_M, and two standard
errors, off the fit. Beyond the control the plane is held at its edge value (MARGIN_M), never
extrapolated: down the path the correction is a guess.

The producer runs it after ODM on every group with [survey_tilt.<group>] and delivers a corrected
slope from its corrected copy (survey_producer.run_survey_tilt); the DSM itself, and the one uploaded
to S3, stay as measured. By hand it reports, and writes copies with --write-dir.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

RES_M = 0.2
TILE_M = 20.0
MIN_TILE_ROCK_M2 = 4.0
MAX_TILE_SPREAD_M = 0.35
MAX_DZ_M = 2.5
ROCK_SD_M = 0.25        # a tile's own error, incl. what a plane does not describe
TREE_SD_M = 0.70
BLOCK_M = 60.0
MARGIN_M = 60.0
MIN_OWN_TILES = 8
MAX_HALF_M = 0.20
MAX_CELL_HALF_M = 0.35
MAX_MISFIT_M = 0.35
N_BOOT = 300


def read_box(path, bands, box, res=RES_M):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds
    x0, y0, x1, y1 = box
    shape = (round((y1 - y0) / res), round((x1 - x0) / res))
    with rasterio.open(path) as s:
        a = s.read(bands, window=from_bounds(x0, y0, x1, y1, s.transform), boundless=True, masked=True,
                   out_shape=shape if isinstance(bands, int) else (len(bands),) + shape,
                   resampling=Resampling.average)
    return np.where(np.ma.getmaskarray(a), np.nan, a.data).astype("f4")


def _up(a, k, shape):
    a = np.kron(a, np.ones((k, k), a.dtype))
    return np.pad(a, [(0, max(0, n - m)) for n, m in zip(shape, a.shape)], mode="edge")[:shape[0], :shape[1]]


def rock_mask(rgb):
    """Dark against the snow around it (local, the light differs across a flight), not blue shade."""
    from scipy import ndimage as nd
    v = rgb.mean(0)
    v = np.where(v > 0, v, np.nan)
    c = np.nan_to_num(v)[::10, ::10]
    ref = _up(nd.gaussian_filter(nd.percentile_filter(c, 92, size=25), 4), 10, v.shape)
    with np.errstate(invalid="ignore"):
        return (v < 0.70 * ref) & (rgb[2] < 1.12 * rgb[0])


def tall(z, over_m):
    """Trees: above the 12 m neighbourhood once the slope is removed."""
    from scipy import ndimage as nd
    if not np.isfinite(z).any():
        return np.zeros(z.shape, bool)
    f = np.where(np.isfinite(z), z, np.nanmedian(z))[::3, ::3]
    d = f - nd.gaussian_filter(f, 20)
    return _up(d - nd.median_filter(d, 21), 3, z.shape) > over_m


def rock_tiles(z, g, rock, box):
    """[(E, N, dz)] per tile holding enough rock that agrees with itself."""
    n, out = round(TILE_M / RES_M), []
    e, ok = z - g, rock & np.isfinite(z - g)
    for i in range(z.shape[0] // n):
        for j in range(z.shape[1] // n):
            s = (slice(i * n, i * n + n), slice(j * n, j * n + n))
            q = e[s][ok[s]]
            if q.size * RES_M ** 2 < MIN_TILE_ROCK_M2:
                continue
            m = float(np.median(q))
            if 1.4826 * np.median(np.abs(q - m)) < MAX_TILE_SPREAD_M and abs(m) < MAX_DZ_M:
                out.append((box[0] + (j + .5) * TILE_M, box[3] - (i + .5) * TILE_M, m))
    return np.array(out, float).reshape(-1, 3)


def tree_tops(z, g, box, res):
    """[(E, N, dz)] per single tree of the snow-free surface g, 3-15 m tall."""
    from scipy import ndimage as nd
    f = np.where(np.isfinite(g), g, -1e4)
    low = _up(nd.percentile_filter(f[::5, ::5], 25, size=25), 5, g.shape)
    h = nd.gaussian_filter(np.where(np.isfinite(g), g, low), 1) - low
    k, out = round(2 / res), []
    for y, x in zip(*np.nonzero((h == nd.maximum_filter(h, 4 * k + 1)) & (h > 3) & (h < 15))):
        if y < k or x < k or y + k >= g.shape[0] or x + k >= g.shape[1]:
            continue
        w = (slice(y - k, y + k + 1), slice(x - k, x + k + 1))
        if min(np.isfinite(z[w]).mean(), np.isfinite(g[w]).mean()) > .8:
            dz = np.nanpercentile(z[w], 99.5) - np.nanpercentile(g[w], 99.5)
            if abs(dz) < 4:
                out.append((box[0] + x * res, box[3] - y * res, float(dz)))
    return np.array(out, float).reshape(-1, 3)


class Plane:
    """a + b*E + c*N, held at its edge value outside the control's box + MARGIN_M."""

    def __init__(self, coef, center, box):
        self.coef, self.center, self.box = np.asarray(coef, float), center, box

    def __call__(self, e, n):
        x0, y0, x1, y1 = self.box
        return (self.coef[0] + self.coef[1] * (np.clip(e, x0, x1) - self.center[0]) / 100
                + self.coef[2] * (np.clip(n, y0, y1) - self.center[1]) / 100)


def fit(p, sd, tilt=True):
    """Robust (Huber) weighted plane, or one height, through p = [(E, N, dz)]."""
    c = (float(np.mean(p[:, 0])), float(np.mean(p[:, 1])))
    A = np.c_[np.ones(len(p)), (p[:, 0] - c[0]) / 100, (p[:, 1] - c[1]) / 100][:, :3 if tilt else 1]
    w = 1 / sd
    for _ in range(30):
        k = np.linalg.lstsq(A * w[:, None], p[:, 2] * w, rcond=None)[0]
        r = np.abs(p[:, 2] - A @ k) / sd
        w = np.sqrt(1 / np.maximum(1, r / 1.345)) / sd
    return Plane(np.r_[k, np.zeros(3 - len(k))], c, (p[:, 0].min() - MARGIN_M, p[:, 1].min() - MARGIN_M,
                                                     p[:, 0].max() + MARGIN_M, p[:, 1].max() + MARGIN_M))


def plane_record(p):
    """The fit as JSON: height = coef[0] + (coef[1] * (E - center[0]) + coef[2] * (N - center[1])) / 100,
    with E, N held inside box."""
    return None if p is None else {"coef": [float(v) for v in p.coef], "center": [float(v) for v in p.center],
                                   "box": [float(v) for v in p.box]}


def _blocks(p):
    return np.unique(np.floor(p[:, 0] / BLOCK_M) * 1e6 + np.floor(p[:, 1] / BLOCK_M), return_inverse=True)[1]


def unseen(p, sd, tilt):
    """What each point misses by when its 60 m block is left out of the fit."""
    b, out = _blocks(p), np.full(len(p), np.nan)
    for k in np.unique(b):
        i = b == k
        if (~i).sum() >= 6:
            out[i] = p[i, 2] - fit(p[~i], sd[~i], tilt)(p[i, 0], p[i, 1])
    return out


def misfit(plane, rock, trees):
    """(median distance from the fit, its standard error) of the rock and each west-east third of the trees."""
    out = {"rock": rock}
    if len(trees) >= 30:
        q = np.quantile(trees[:, 0], [0, 1 / 3, 2 / 3, 1])
        for i, k in enumerate(("west", "middle", "east")):
            out[f"trees {k}"] = trees[(trees[:, 0] >= q[i]) & (trees[:, 0] <= q[i + 1])]
    res = {}
    for k, p in out.items():
        r = p[:, 2] - plane(p[:, 0], p[:, 1])
        m = float(np.median(r))
        res[k] = [round(m, 2), round(1.25 * 1.4826 * float(np.median(np.abs(r - m))) / len(r) ** .5, 2)]
    return res


def solve(rock, trees, zone, n_own=None, seed=0):
    """One slope. @param rock, trees: [(E, N, dz)] against its ground; @param zone: (E, N) of its start
    zone's cells; @param n_own: rock tiles on the slope itself. @returns (record, Plane or None)."""
    n_own = len(rock) if n_own is None else n_own
    rec = {"n_rock": len(rock), "n_own_rock": n_own, "n_trees": len(trees), "correct": False}
    if n_own < MIN_OWN_TILES:
        rec["reason"] = f"only {n_own} tiles of bare rock on it (needs {MIN_OWN_TILES})"
        return rec, None
    p = np.r_[rock, trees]
    nr, sd = len(rock), np.r_[np.full(len(rock), ROCK_SD_M), np.full(len(trees), TREE_SD_M)]
    miss = {k: unseen(p, sd, k == "tilt") for k in ("tilt", "one height")}
    model = min(miss, key=lambda k: np.nanmean(np.minimum(np.abs(miss[k]) / sd, 3)))
    plane = fit(p, sd, model == "tilt")
    rec.update(model=model, unseen_rock_m={
        **{k.replace(" ", "_"): round(float(np.nanmedian(np.abs(v[:nr]))), 2) for k, v in miss.items()},
        "none": round(float(np.median(np.abs(rock[:, 2]))), 2)}, misfit_m=misfit(plane, rock, trees))
    rng, boot = np.random.default_rng(seed), []
    kinds = [(np.arange(nr), _blocks(rock))] + ([(nr + np.arange(len(trees)), _blocks(trees))] if len(trees) else [])
    groups = [[i[b == k] for k in np.unique(b)] for i, b in kinds]
    for _ in range(N_BOOT):
        i = np.concatenate([g[k] for g in groups for k in rng.integers(0, len(g), len(g))])
        if len(np.unique(p[i, :2], axis=0)) >= 4:
            q = fit(p[i], sd[i], model == "tilt")
            q.box = plane.box
            boot.append(q)
    e, n = zone
    lo, hi = np.percentile([float(np.mean(q(e, n))) for q in boot], [5, 95])
    c = np.percentile([q(e[::5], n[::5]) for q in boot], [5, 95], axis=0)
    v, half, cell = plane(e, n), float(hi - lo) / 2, float(np.percentile((c[1] - c[0]) / 2, 95))
    why = []
    if half > MAX_HALF_M:
        why.append(f"mean uncertain by +-{half:.2f} m (limit {MAX_HALF_M:.2f})")
    if cell > MAX_CELL_HALF_M:
        why.append(f"parts of it uncertain by +-{cell:.2f} m (limit {MAX_CELL_HALF_M:.2f})")
    why += [f"{k} sits {d:+.2f} +- {se:.2f} m off the fit" for k, (d, se) in rec["misfit_m"].items()
            if abs(d) > max(MAX_MISFIT_M, 2 * se)]
    rec.update(correction_m=round(float(v.mean()), 2), range90_m=[round(float(lo), 2), round(float(hi), 2)],
               over_zone_m=[round(float(v.min()), 2), round(float(v.max()), 2)], cell_half_m=round(cell, 2),
               correct=not why)
    if why:
        rec["reason"] = "; ".join(why)
    return rec, plane


def control(cfg, dsm, ortho, shift):
    """@returns (rock tiles against the common ground, the slope each is on, slope -> its trees)."""
    rocks, own = [], []
    trees = {}
    dx, dy = shift
    from scipy import ndimage as nd
    for s, c in cfg["slopes"].items():
        b = [float(v) for v in c["rock_box"]]
        pad = 20.0
        B = [b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad]
        k = round(pad / RES_M)
        z, g = read_box(dsm, 1, B), read_box(c["ground"], 1, B)
        rgb = read_box(ortho, [1, 2, 3], [B[0] + dx, B[1] + dy, B[2] + dx, B[3] + dy])
        can = np.nan_to_num(read_box(c["canopy"], 1, B)) > float(c["canopy_min"])
        can = nd.binary_dilation(can | tall(g, .8), iterations=6) | nd.binary_dilation(tall(z, 1.0), iterations=4)
        i = (slice(k, z.shape[0] - k), slice(k, z.shape[1] - k))
        t = rock_tiles(z[i], g[i], (rock_mask(rgb) & ~can)[i], b)
        t[:, 2] += float(c.get("ground_offset_m", 0.0))
        rocks.append(t)
        own += [s] * len(t)
        if c.get("tree_box"):
            tb = [float(v) for v in c["tree_box"]]
            trees[s] = tree_tops(read_box(dsm, 1, tb, .1), read_box(c["ground"], 1, tb, .1), tb, .1)
    return np.concatenate(rocks), np.array(own), trees


def write_corrected(src, dst, plane, bounds=None, rows=2048):
    """src minus the plane, same grid, nodata kept, cut to bounds."""
    import rasterio
    from rasterio.windows import Window, from_bounds
    with rasterio.open(src) as s:
        w = (from_bounds(*bounds, s.transform).round_offsets().round_lengths()
             .intersection(Window(0, 0, s.width, s.height)) if bounds else Window(0, 0, s.width, s.height))
        t = s.window_transform(w)
        prof = {**s.profile, "width": int(w.width), "height": int(w.height), "transform": t, "count": 1, "num_threads": 4}
        if s.nodata is None:
            raise ValueError(f"{src}: no nodata value")
        with rasterio.open(dst, "w", **prof) as d:
            e = t.c + (np.arange(int(w.width)) + .5) * t.a
            for r in range(0, int(w.height), rows):
                h = min(rows, int(w.height) - r)
                a = s.read(1, window=Window(w.col_off, w.row_off + r, w.width, h))
                n = t.f + (r + np.arange(h) + .5) * t.e
                bad = (a == s.nodata) | ~np.isfinite(a)
                out = np.where(bad, s.nodata, a - plane(e[None, :], n[:, None])).astype(a.dtype)
                d.write(out, 1, window=Window(0, r, w.width, h))


def start_zone(kml, step=2.0):
    import re
    import rasterio.features as rf
    from pyproj import Transformer
    from rasterio.transform import from_origin
    txt = re.search(r"<coordinates>(.*?)</coordinates>", Path(kml).read_text(), re.S)[1].split()
    p = np.array([[float(v) for v in q.split(",")[:2]] for q in txt])
    x, y = Transformer.from_crs(4326, 6342, always_xy=True).transform(p[:, 0], p[:, 1])
    t = from_origin(min(x), max(y), step, step)
    m = rf.rasterize([{"type": "Polygon", "coordinates": [list(zip(x, y))]}],
                     (int((max(y) - min(y)) / step) + 1, int((max(x) - min(x)) / step) + 1), transform=t)
    r, c = np.nonzero(m)
    return t.c + (c + .5) * step, t.f - (r + .5) * step


def always(rec, plane) -> dict:
    """Ron, 2026-12-30: correct every survey. A fit outside the limits is still used, marked
    `uncertain` with what it missed; only a slope with too little rock for a fit stays as measured.
    Leaving one survey of a series as measured turns its whole error into false snow change, which
    was up to ~1 m; the uncertainty of a refused fit was 0.2-0.4 m."""
    if plane is None or rec["correct"]:
        return rec
    return {**rec, "correct": True, "uncertain": rec["reason"]}


def for_group(cfg, group, dsm, ortho, shift):
    """slope -> (record, Plane or None, bounds of its ground raster); None without [survey_tilt.<group>]."""
    import rasterio
    c = cfg.get("survey_tilt", {}).get(group)
    if not c:
        return None
    from config import ProjectConfig
    pcs = {s: ProjectConfig.from_toml(Path(cfg["slopes"][s]["toml"])) for s in c["slopes"]}
    c = {"slopes": {s: {"ground": str(pcs[s].dem_path), **v} for s, v in c["slopes"].items()}}
    rock, own, trees = control(c, dsm, ortho, shift)
    out = {}
    for s, v in c["slopes"].items():
        use = np.isin(own, [s] + list(v.get("rock_from", [])))
        t = rock[use] - [0, 0, float(v.get("ground_offset_m", 0.0))]
        with rasterio.open(v["ground"]) as g:
            b = tuple(g.bounds)
        rec, plane = solve(t, trees.get(s, np.zeros((0, 3))), start_zone(pcs[s].start_zone_kml), int((own == s).sum()))
        out[s] = (always(rec, plane), plane, b)
    return out


def report(res) -> str:
    out = []
    for s, r in res.items():
        out.append(f"{s}: {r['n_rock']} rock tiles ({r['n_own_rock']} on the slope), {r['n_trees']} trees")
        if "correction_m" in r:
            u = r["unseen_rock_m"]
            out += [f"    {r['correction_m']:+.2f} m too high over the start zone (90 % {r['range90_m'][0]:+.2f} to "
                    f"{r['range90_m'][1]:+.2f}; {r['over_zone_m'][0]:+.2f} to {r['over_zone_m'][1]:+.2f} across it), {r['model']}",
                    f"    miss on unseen rock: {u['none']:.2f} m uncorrected, {u['one_height']:.2f} one height, {u['tilt']:.2f} tilt",
                    "    left over: " + ", ".join(f"{k} {d:+.2f} +- {e:.2f}" for k, (d, e) in r["misfit_m"].items())]
        out.append(f"    NOT CORRECTED: {r['reason']}" if not r["correct"] else
                   f"    corrected, UNCERTAIN: {r['uncertain']}" if r.get("uncertain") else "    corrected")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--group", required=True)
    ap.add_argument("--dsm", type=Path)
    ap.add_argument("--shift", type=float, nargs=2, metavar=("E", "N"))
    ap.add_argument("--json", type=Path)
    ap.add_argument("--write-dir", type=Path, help="write <slope>.tif, corrected, for each slope that qualifies")
    a = ap.parse_args()
    import survey_producer as sp
    cfg = sp.load_config(a.config)
    work = sp.group_dir(cfg, a.group) / "work"
    fs = (sp.read_group(cfg, a.group) or {}).get("frame_shift") or {}
    dsm = a.dsm or fs.get("dsm") or json.loads((work / "qa.json").read_text())["final_dsm"]
    shift = a.shift or ((0, 0) if a.dsm else (fs.get("enu_m") or (0, 0))[:2])
    res = for_group(cfg, a.group.split("_", 1)[1], dsm, sp.group_ortho(work), shift)
    if res is None:
        print("no [survey_tilt] for this group")
        return 0
    print(report({s: r for s, (r, _, _) in res.items()}))
    if a.json:
        a.json.write_text(json.dumps({s: {**r, "plane": plane_record(p)} for s, (r, p, _) in res.items()}, indent=1))
    if a.write_dir:
        a.write_dir.mkdir(parents=True, exist_ok=True)
        for s, (r, p, b) in res.items():
            if r["correct"]:
                tmp = a.write_dir / f".{s}.part.tif"
                write_corrected(dsm, tmp, p, b)
                tmp.replace(a.write_dir / f"{s}.tif")
    return 0


if __name__ == "__main__":
    sys.exit(main())
