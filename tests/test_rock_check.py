"""rock_check.py: the height a survey reads on exposed rock (Ron, 2026-12-28)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src" / "avachain"))
sys.path.insert(0, str(REPO / "tests"))
import rock_check as rc                      # noqa: E402
import survey_producer as sp                 # noqa: E402
from test_survey_producer import X0, Y0, _run_group_env, alerts   # noqa: E402,F401

E0, N0, RES, N = 1000.0, 2000.0, 0.1, 300    # 30 m; the site box is 5 m inside
BOX = [E0 + 5, N0 - 25, E0 + 25, N0 - 5]
SNOW, ROCK, SHADE = (220, 225, 230), (90, 85, 80), (60, 75, 100)


def _write(path, a, e0=E0, n0=N0, crs="EPSG:6342"):
    a = np.atleast_3d(a.T).T if a.ndim == 2 else a
    with rasterio.open(path, "w", driver="GTiff", height=a.shape[1], width=a.shape[2], count=a.shape[0],
                       dtype=a.dtype, crs=crs, transform=from_origin(e0, n0, RES, RES)) as d:
        d.write(a)
    return path


def _scene(tmp, offset, snow=1.0, rocky=True, shade=False, shift=(0.0, 0.0)):
    """Rough 30 % ground; `snow` on it except on the rock patch; the DSM reads `offset` too high."""
    yy, xx = np.mgrid[0:N, 0:N] * RES
    ground = 3600 + 0.3 * xx + 0.4 * np.sin(xx * 1.3) * np.cos(yy * 1.1)
    rock = (xx > 10) & (xx < 18) & (yy > 10) & (yy < 18) & rocky
    rgb = np.empty((3, N, N), "uint8")
    rgb[:] = np.array(SNOW)[:, None, None]
    rgb[:, rock] = np.array(ROCK)[:, None]
    if shade:
        rgb[:, yy > 19] = np.array(SHADE)[:, None]
    dsm = ground + np.where(rock, 0, snow) + offset
    # ODM's label on the flight's rasters; the orthophoto keeps the unshifted frame
    odm = "EPSG:326" + "13"
    return (_write(tmp / "dsm.tif", dsm.astype("float32"), crs=odm),
            _write(tmp / "ortho.tif", rgb, E0 + shift[0], N0 + shift[1], crs=odm),
            _write(tmp / "dem.tif", ground.astype("float32")))


@pytest.mark.parametrize("offset", [0.0, 1.05, -0.4])
def test_reads_the_offset_not_the_snow(tmp_path, offset):
    r = rc.measure_site(*_scene(tmp_path, offset), BOX)
    assert r["dz_m"] == pytest.approx(offset, abs=0.02)
    assert r["rock_m2"] == pytest.approx(64, abs=3)


def test_shaded_snow_is_not_rock(tmp_path):
    r = rc.measure_site(*_scene(tmp_path, 0.0, shade=True), BOX)
    assert r["dz_m"] == pytest.approx(0.0, abs=0.02) and r["rock_m2"] < 70


def test_snowed_in_site_gives_no_number(tmp_path):
    r = rc.measure_site(*_scene(tmp_path, 1.0, rocky=False), BOX)
    assert r["dz_m"] is None and "too little rock" in r["note"]


def test_ortho_is_read_in_its_own_frame(tmp_path):
    """The delivered DSM was moved by -(E, N), the orthophoto was not."""
    s = _scene(tmp_path, 0.5, shift=(-6.0, 4.0))
    assert rc.measure_site(*s, BOX, (-6.0, 4.0))["dz_m"] == pytest.approx(0.5, abs=0.02)
    assert rc.measure_site(*s, BOX)["dz_m"] != pytest.approx(0.5, abs=0.2)


def test_sideways_shift_is_told_apart_from_height(tmp_path):
    dsm, ortho, dem = _scene(tmp_path, 0.0)
    a = rasterio.open(dem).read()
    moved = _write(tmp_path / "moved.tif", a, E0 - 1.0, N0)      # ground model 1 m west of the DSM
    r = rc.measure_site(dsm, ortho, moved, BOX)
    assert abs(r["dz_m"]) > 0.2                                  # reads as height on a 30 % slope
    assert r["fit_dz_m"] == pytest.approx(0.0, abs=0.03) and abs(r["fit_en_m"][0]) == pytest.approx(1.0, abs=0.11)


def test_warns_on_the_slope_median_and_only_there(tmp_path):
    dsm, ortho, dem = _scene(tmp_path, 0.5)
    sites = {"a": {"slope": "W", "box": BOX}, "b": {"slope": "P", "box": [E0 + 1, N0 - 8, E0 + 8, N0 - 1]}}
    rec = rc.check(dsm, ortho, sites, {"W": dem, "P": dem}, warn_m=0.3)
    assert rec["warn"] == ["W"] and rec["slopes"]["P"] == {"n": 0, "dz_m": None}
    assert "not checked" in rc.report(rec) and "+0.50 m on bare rock" in rc.report(rec)
    assert rc.check(dsm, ortho, sites, {"W": dem, "P": dem}, warn_m=0.6)["warn"] == []


# --- in the producer ---

def _producer(tmp_path, monkeypatch, dz):
    cfg = _run_group_env(tmp_path, 0, {"PW-01": "ok"})
    cfg["rock_check"] = {"profwidow": {"warn_m": 0.3, "sites": {"s": {"slope": "Widow", "box": [0, 0, 1, 1]}}}}
    seen = {}

    def site(dsm, ortho, dem, box, shift):
        seen.update(dsm=str(dsm), ortho=str(ortho), dem=str(dem))
        if dz is None:
            raise OSError("no orthophoto")
        return {"rock_m2": 50.0, "dz_m": dz, "spread_m": 0.05}
    monkeypatch.setattr(rc, "measure_site", site)
    return cfg, seen


@pytest.mark.parametrize("dz,mails", [(1.05, 1), (0.1, 0)])
def test_an_offset_warns_and_the_survey_is_still_delivered(tmp_path, alerts, monkeypatch, dz, mails):
    cfg, seen = _producer(tmp_path, monkeypatch, dz)
    assert sp.run_group(cfg, "261129_profwidow") == 0
    g = sp.read_group(cfg, "261129_profwidow")
    assert g["status"] == "delivered" and g["rock_check"]["slopes"]["Widow"]["dz_m"] == dz
    body = json.loads((tmp_path / "Widow" / "surveys" / "261129_Widow_snowHeight.READY").read_text())
    assert body["rock_check"] == g["rock_check"]
    assert len(alerts) == mails and all("bare rock (Widow)" in a for a in alerts)
    assert seen["ortho"].endswith("odm/odm_orthophoto/odm_orthophoto.tif") and seen["dem"].endswith("dem.tif")


def test_a_failing_check_never_stops_a_delivery(tmp_path, alerts, monkeypatch):
    cfg, _ = _producer(tmp_path, monkeypatch, None)
    assert sp.run_group(cfg, "261129_profwidow") == 0
    g = sp.read_group(cfg, "261129_profwidow")
    assert g["status"] == "delivered" and "no orthophoto" in g["rock_check"]["error"] and not alerts


def test_repo_toml_sites():
    cfg = sp.load_config(REPO / "slopes" / "survey_producer.toml")
    c = cfg["rock_check"]["profwidow"]
    assert {s["slope"] for s in c["sites"].values()} == set(sp.group_slopes(cfg, "profwidow"))
    for s in c["sites"].values():
        e0, n0, e1, n1 = s["box"]
        assert 0 < e1 - e0 < 50 and 0 < n1 - n0 < 50
