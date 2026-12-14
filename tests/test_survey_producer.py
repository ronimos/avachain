"""
tests/test_survey_producer.py — the ODM survey producer (survey_producer.py).

Pins the upload-complete rule (Ron, 2026-11-30: quiet period + one MRK per
segment with a line per photo; the 261129_widow_sz case), the poll state
machine, the RAW snow-height difference (negatives kept, the DEM's grid, ODM's
32613 label read as 6342 with no transform) and the delivery contract
(QA gate, oldest-first, TIF before READY, nothing half-written).
"""
from __future__ import annotations

import datetime as dt
import os
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src" / "avachain"))

import survey_producer as sp                    # noqa: E402

UTC = dt.timezone.utc
T0 = dt.datetime(2026, 11, 29, 16, 0, tzinfo=UTC)


def _names(start: str, n: int, step_s=2, seq0=1):
    t = dt.datetime.strptime(start, "%Y%m%d%H%M%S")
    return [f"DJI_{(t + dt.timedelta(seconds=i * step_s)).strftime('%Y%m%d%H%M%S')}_{seq0 + i:04d}_V.JPG"
            for i in range(n)]


def _widow_like():
    """261129_widow_sz: 348 photos from 13:48 with their MRK, then 82 from 14:00 without."""
    seg1 = _names("20261129134826", 348, step_s=1)
    seg2 = _names("20261129140044", 82, step_s=2)
    gnss = ["DJI_20261129134826_0002_D.MRK", "DJI_20261129134826_0002_D.OBS",
            "DJI_20261129134826_0002_D.NAV", "ppk_file_name.pbk"]
    return seg1 + seg2 + gnss


# --------- Completeness ---------

def test_segments_split_on_gap_and_counter_restart():
    names = _names("20261129134826", 10) + _names("20261129134900", 5, seq0=1)  # 14 s gap, counter restarts
    segs = sp.segments(names, gap_s=180)
    assert [len(s["photos"]) for s in segs] == [10, 5]
    names = _names("20261129134826", 10) + _names("20261129135500", 5, seq0=11)  # 6 min gap
    assert [len(s["photos"]) for s in sp.segments(names, gap_s=180)] == [10, 5]


def test_widow_case_second_segment_without_mrk_is_incomplete():
    names = _widow_like()
    comp = sp.completeness(names, {"DJI_20261129134826_0002_D.MRK": 348})
    assert not comp["ok"]
    assert [s["n_photos"] for s in comp["segments"]] == [348, 82]
    assert len(comp["problems"]) == 1 and "82 photos" in comp["problems"][0] and "no MRK" in comp["problems"][0]


def test_complete_flight_and_line_mismatch():
    names = _names("20261129133527", 473) + ["DJI_20261129133527_0002_D.MRK", "DJI_20261129133527_0002_D.OBS"]
    assert sp.completeness(names, {"DJI_20261129133527_0002_D.MRK": 473})["ok"]
    bad = sp.completeness(names, {"DJI_20261129133527_0002_D.MRK": 400})
    assert not bad["ok"] and "400 lines for 473 photos" in bad["problems"][0]
    no_obs = sp.completeness(names[:-1], {"DJI_20261129133527_0002_D.MRK": 473})
    assert not no_obs["ok"] and ".OBS missing" in no_obs["problems"][0]


# --------- Poll state machine ---------

def _cfg(tmp_path, slopes=None):
    return {"s3": {"bucket": "b", "raw_prefix": "avachain/raw", "region": "us-west-2"},
            "poll": {"quiet_minutes": 20, "segment_gap_s": 180, "first_date": "2026-11-20"},
            "paths": {"work_dir": str(tmp_path / "work")},
            "slopes": slopes or {"Widow": {"toml": tmp_path / "w.toml", "site": "widow", "group": "profwidow"},
                                 "Professor_PTC": {"toml": tmp_path / "p.toml", "site": "professor",
                                                   "group": "profwidow"}}}


@pytest.fixture
def alerts(monkeypatch):
    sent = []
    monkeypatch.setattr(sp, "_alert", lambda cfg, site, subj, body: sent.append(subj))
    return sent


def _listing(names):
    return {n: 100 for n in names}


def test_poll_waits_quiet_then_one_more_period_then_downloads_with_gaps(tmp_path, alerts, monkeypatch):
    cfg = _cfg(tmp_path)
    monkeypatch.setattr(sp, "fetch_mrks", lambda c, f, l: {"DJI_20261129134826_0002_D.MRK": 348})
    got = []
    monkeypatch.setattr(sp, "download", lambda c, f, l: got.append(f))
    lst = _listing(_widow_like())
    f = "261129_widow_sz_rtk"
    st = sp.poll_folder(cfg, f, lst, T0)
    assert st["status"] == "uploading"
    st = sp.poll_folder(cfg, f, lst, T0 + dt.timedelta(minutes=10))          # not quiet long enough
    assert st["status"] == "uploading" and "completeness" not in st
    st = sp.poll_folder(cfg, f, lst, T0 + dt.timedelta(minutes=20))          # quiet, but incomplete
    assert st["status"] == "uploading" and st["incomplete_since"] and not got and not alerts
    st = sp.poll_folder(cfg, f, lst, T0 + dt.timedelta(minutes=30))          # second period not over
    assert st["status"] == "uploading" and not got
    st = sp.poll_folder(cfg, f, lst, T0 + dt.timedelta(minutes=40))          # give up waiting
    assert st["status"] == "downloaded" and got == [f]
    assert st["gaps"] and "no MRK" in st["gaps"][0]
    assert len(alerts) == 1 and "incomplete" in alerts[0]


def test_new_objects_restart_the_quiet_clock(tmp_path, alerts, monkeypatch):
    cfg = _cfg(tmp_path)
    monkeypatch.setattr(sp, "fetch_mrks", lambda c, f, l: {"DJI_20261129133527_0002_D.MRK": 10})
    monkeypatch.setattr(sp, "download", lambda c, f, l: None)
    names = _names("20261129133527", 10) + ["DJI_20261129133527_0002_D.MRK", "DJI_20261129133527_0002_D.OBS"]
    f = "261129_professor_sz_rtk"
    sp.poll_folder(cfg, f, _listing(names[:5]), T0)
    st = sp.poll_folder(cfg, f, _listing(names), T0 + dt.timedelta(minutes=19))
    assert st["last_change"] == sp._iso(T0 + dt.timedelta(minutes=19))
    st = sp.poll_folder(cfg, f, _listing(names), T0 + dt.timedelta(minutes=30))
    assert st["status"] == "uploading"
    st = sp.poll_folder(cfg, f, _listing(names), T0 + dt.timedelta(minutes=39))
    assert st["status"] == "downloaded" and "gaps" not in st and not alerts


def test_change_after_download_alerts_and_refetches_only_if_undelivered(tmp_path, alerts, monkeypatch):
    cfg = _cfg(tmp_path)
    monkeypatch.setattr(sp, "fetch_mrks", lambda c, f, l: {"DJI_20261129133527_0002_D.MRK": 10})
    monkeypatch.setattr(sp, "download", lambda c, f, l: None)
    names = _names("20261129133527", 10) + ["DJI_20261129133527_0002_D.MRK", "DJI_20261129133527_0002_D.OBS"]
    f = "261129_professor_sz_rtk"
    sp.poll_folder(cfg, f, _listing(names), T0)
    assert sp.poll_folder(cfg, f, _listing(names), T0 + dt.timedelta(minutes=20))["status"] == "downloaded"
    more = names + ["DJI_20261129140044_0001_V.JPG"]
    st = sp.poll_folder(cfg, f, _listing(more), T0 + dt.timedelta(minutes=30))
    assert st["status"] == "uploading" and len(alerts) == 1
    # delivered: alert, but the state stays put
    sp.poll_folder(cfg, f, _listing(more), T0 + dt.timedelta(minutes=60))
    st = sp.read_state(cfg, f)
    st["delivered"] = "x"
    st["status"] = "downloaded"
    sp.write_state(cfg, f, st)
    st = sp.poll_folder(cfg, f, _listing(more + ["late.txt"]), T0 + dt.timedelta(minutes=70))
    assert st["status"] == "downloaded" and len(alerts) == 2 and "changed after download" in alerts[1]


def test_unknown_site_and_ground_flights_are_ignored(tmp_path, alerts):
    cfg = _cfg(tmp_path)
    assert sp.poll_folder(cfg, "261018_widow_full_rtk", {"a.JPG": 1}, T0)["status"] == "ignored"
    assert sp.poll_folder(cfg, "261129_bethel_sz_rtk", {"a.JPG": 1}, T0)["status"] == "ignored"
    assert sp.poll_folder(cfg, "notes", {"a.txt": 1}, T0)["status"] == "ignored"


# --------- Raw difference ---------

X0, Y0 = 424500.0, 4389200.0


def _raster(path, arr, x0, y0, res, crs="EPSG:6342", nodata=-10000.0):
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                       dtype="float32", crs=crs, nodata=nodata, transform=from_origin(x0, y0, res, res)) as d:
        d.write(np.where(np.isnan(arr), nodata, arr).astype("float32"), 1)
    return path


def _planes(tmp_path, n=200, res=0.5, dsm_crs="EPSG:326" + "13"):   # ODM's label
    """DEM: a 2 % ramp. DSM: the same ramp + 1 m, 3 cm-offset grid, labelled 32613 as ODM does,
    one corner 0.4 m BELOW the ground (a negative that must survive) and a hole."""
    yy, xx = np.mgrid[0:n, 0:n]
    dem = (3600 + 0.02 * xx * res).astype("float32")
    _raster(tmp_path / "dem.tif", dem, X0, Y0, res)
    m = n - 40
    x0, y0 = X0 + 5.03, Y0 - 5.03
    ys, xs = np.mgrid[0:m, 0:m]
    dsm = (3600 + 0.02 * (xs * res + 5.03 + res / 2 - res / 2) + 1.0).astype("float32")
    dsm[:20, :20] -= 1.4
    dsm[60:70, 60:70] = np.nan
    _raster(tmp_path / "dsm.tif", dsm, x0, y0, res, crs=dsm_crs, nodata=-9999.0)
    return tmp_path / "dem.tif", tmp_path / "dsm.tif"


def test_raw_difference_keeps_negatives_and_uses_dem_grid(tmp_path):
    dem, dsm = _planes(tmp_path)
    st = sp.raw_difference(dsm, dem, tmp_path / "hs.tif", strip_rows=37)   # odd strips: seams must not show
    with rasterio.open(tmp_path / "hs.tif") as h, rasterio.open(dem) as d:
        assert h.crs.to_epsg() == 6342
        assert h.res == d.res
        # on the DEM's grid: origin offset is a whole number of DEM cells
        assert ((h.transform.c - d.transform.c) / d.res[0]) % 1 == pytest.approx(0, abs=1e-6)
        a = h.read(1, masked=True)
        assert "ellipsoidal" in h.tags()["VERTICAL_REFERENCE"]
    v = a.compressed()
    core = a[25:-25, 25:-25].compressed()
    assert np.median(core) == pytest.approx(1.0, abs=0.02)
    assert (v < -0.3).sum() > 200                  # the corner below ground is kept, not clamped
    assert a.mask.any()                            # the hole stays nodata, nothing filled
    assert st["negative_fraction"] > 0 and st["p50_m"] == pytest.approx(1.0, abs=0.05)


def test_raw_difference_refuses_a_foreign_crs(tmp_path):
    dem, dsm = _planes(tmp_path, dsm_crs="EPSG:4326")
    with pytest.raises(ValueError, match="not a UTM zone 13N"):
        sp.raw_difference(dsm, dem, tmp_path / "hs.tif")


# --------- Deliver ---------

def _kml(path, x0, y0, x1, y1):
    t = Transformer.from_crs("EPSG:6342", "EPSG:4326", always_xy=True)
    pts = [t.transform(x, y) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0))]
    coords = " ".join(f"{lon},{lat},0" for lon, lat in pts)
    path.write_text('<?xml version="1.0"?><kml xmlns="http://www.opengis.net/kml/2.2">'
                    f"<Placemark><Polygon><outerBoundaryIs><LinearRing><coordinates>{coords}"
                    "</coordinates></LinearRing></outerBoundaryIs></Polygon></Placemark></kml>")
    return path


def _deliver_setup(tmp_path, qa_status="pass"):
    dem, dsm = _planes(tmp_path)
    slopes = {}
    for name, site in (("Professor_PTC", "professor"), ("Widow", "widow")):
        d = tmp_path / name
        d.mkdir()
        kml = _kml(d / "b.kml", X0 + 10, Y0 - 10, X0 + 80, Y0 - 80)
        toml = d / "slope_config.toml"
        toml.write_text(f'[slope]\nname = "{name}"\n\n[paths]\nproject_dir = "{tmp_path}"\n'
                        f'survey_dir = "{d / "surveys"}"\ndem = "{dem}"\nboundary_kml = "{kml}"\n'
                        f'output_dir = "{d / "out"}"\nslope_dir = "{d / "work"}"\n\n[surveys]\nmarkers = true\n')
        slopes[name] = {"toml": toml, "site": site, "group": "profwidow"}
    qa = tmp_path / "qa.json"
    qa.write_text(json.dumps({"status": qa_status, "flight_id": "profwidow/20261129_1335",
                              "final_dsm": str(dsm), "shift_applied": {"source": "gnss", "enu_m": [0, 0, 0]},
                              "checks": [{"name": "images_aligned_ratio", "pass": True},
                                         {"name": "gnss_shift_iqr_up_m", "pass": qa_status == "pass"},
                                         {"name": "structure_residual_up_m", "pass": True},
                                         {"name": "structure_residual_horizontal_m", "pass": True},
                                         {"name": "negative_fraction", "pass": False}]}))
    return _cfg(tmp_path, slopes), dsm, qa


D = dt.date(2026, 11, 29)


def test_deliver_writes_tif_then_ready_for_every_path(tmp_path):
    cfg, dsm, qa = _deliver_setup(tmp_path)
    assert sp.deliver(cfg, D, "profwidow", dsm, qa) == 0
    for name in ("Professor_PTC", "Widow"):
        sd = tmp_path / name / "surveys"
        tif, ready = sd / f"261129_{name}_snowHeight.tif", sd / f"261129_{name}_snowHeight.READY"
        assert tif.exists() and ready.exists()
        body = json.loads(ready.read_text())
        assert body["tif_sha256"] == sp.sha256(tif)
        assert body["qa"]["status"] == "pass" and body["survey_check"]["result"] == "PASS"
        assert body["path"] == name and body["forced_on_hold"] is None
        assert not list(sd.glob(".*partial"))
        # the chain sees it as a READY survey
        import survey_markers as sm
        from config import ProjectConfig
        assert [d for d, _ in sm.survey_tifs(ProjectConfig.from_toml(cfg["slopes"][name]["toml"]))] == [D]


def test_deliver_refuses_on_qa_hold_unless_forced(tmp_path):
    cfg, dsm, qa = _deliver_setup(tmp_path, qa_status="hold")
    assert sp.deliver(cfg, D, "profwidow", dsm, qa) == 5
    assert not list((tmp_path / "Widow").glob("surveys/*"))
    assert sp.deliver(cfg, D, "profwidow", dsm, qa, force_hold="shallow snow over talus, checked by Ron") == 0
    body = json.loads((tmp_path / "Widow/surveys/261129_Widow_snowHeight.READY").read_text())
    assert body["forced_on_hold"].startswith("shallow snow")
    assert body["qa"]["failed_dsm_checks"] == ["gnss_shift_iqr_up_m"]


def test_dem_dependent_checks_do_not_gate_a_combined_job(tmp_path):
    """qa.json's negative_fraction was taken against Professor's DEM only: it is
    reported, but the per-path gate is survey_check on the raw difference."""
    cfg, dsm, qa = _deliver_setup(tmp_path)
    q = json.loads(qa.read_text())
    q["status"] = "hold"                  # held on negative_fraction alone
    qa.write_text(json.dumps(q))
    assert sp.deliver(cfg, D, "profwidow", None, qa) == 0      # --dsm from final_dsm
    body = json.loads((tmp_path / "Widow/surveys/261129_Widow_snowHeight.READY").read_text())
    assert body["dsm"] == str(dsm) and body["qa"]["failed_checks"] == ["negative_fraction"]


def test_deliver_refuses_out_of_order_for_the_whole_group(tmp_path):
    cfg, dsm, qa = _deliver_setup(tmp_path)
    sd = tmp_path / "Widow" / "surveys"
    sd.mkdir(parents=True)
    (sd / "261201_Widow_snowHeight.tif").write_bytes(b"x")
    (sd / "261201_Widow_snowHeight.DONE").write_text("{}")
    assert sp.deliver(cfg, D, "profwidow", dsm, qa) == 2
    # nothing delivered to Professor either: a group goes together
    assert not (tmp_path / "Professor_PTC" / "surveys").exists() or \
        not list((tmp_path / "Professor_PTC" / "surveys").glob("*_snowHeight.*"))


def test_deliver_refuses_a_second_survey_for_the_same_date(tmp_path):
    cfg, dsm, qa = _deliver_setup(tmp_path)
    assert sp.deliver(cfg, D, "profwidow", dsm, qa) == 0
    assert sp.deliver(cfg, D, "profwidow", dsm, qa) == 2


def test_load_config_reads_the_repo_producer_toml():
    cfg = sp.load_config(REPO / "slopes" / "survey_producer.toml")
    assert {n: s["site"] for n, s in cfg["slopes"].items()} == \
        {"Professor_PTC": "professor", "Widow": "widow", "Sisters": "sisters"}
    assert sp.group_slopes(cfg, "profwidow") == ["Professor_PTC", "Widow"]
    assert sp.group_slopes(cfg, "sisters") == ["Sisters"]


def test_first_sight_counts_quiet_from_the_newest_s3_object(tmp_path, alerts, monkeypatch):
    cfg = _cfg(tmp_path)
    monkeypatch.setattr(sp, "fetch_mrks", lambda c, f, l: {"DJI_20261129133527_0002_D.MRK": 10})
    monkeypatch.setattr(sp, "download", lambda c, f, l: None)
    names = _names("20261129133527", 10) + ["DJI_20261129133527_0002_D.MRK", "DJI_20261129133527_0002_D.OBS"]
    st = sp.poll_folder(cfg, "261129_professor_sz_rtk", _listing(names), T0,
                        latest=T0 - dt.timedelta(hours=3))
    assert st["status"] == "downloaded"
    st = sp.poll_folder(cfg, "261130_professor_sz_rtk", _listing(names), T0,
                        latest=T0 - dt.timedelta(minutes=5))          # still arriving
    assert st["status"] == "uploading"


def test_upload_done_object_skips_the_quiet_wait_but_not_the_check(tmp_path, alerts, monkeypatch):
    cfg = _cfg(tmp_path)
    monkeypatch.setattr(sp, "fetch_mrks", lambda c, f, l: {"DJI_20261129133527_0002_D.MRK": 10})
    monkeypatch.setattr(sp, "download", lambda c, f, l: None)
    names = _names("20261129133527", 10) + ["DJI_20261129133527_0002_D.MRK", "DJI_20261129133527_0002_D.OBS"]
    assert sp.poll_folder(cfg, "261129_professor_sz_rtk", _listing(names + [sp.UPLOAD_DONE]),
                          T0)["status"] == "downloaded"
    st = sp.poll_folder(cfg, "261129_widow_sz_rtk", _listing(names[:5] + names[10:] + [sp.UPLOAD_DONE]), T0)
    assert st["status"] == "uploading" and "incomplete_since" in st          # MRK 10 lines, 5 photos


# --------- Process: group selection ---------

def _pcfg(tmp_path):
    slopes = {"Professor_PTC": {"toml": tmp_path / "p.toml", "site": "professor", "group": "profwidow"},
              "Widow": {"toml": tmp_path / "w.toml", "site": "widow", "group": "profwidow"},
              "Sisters": {"toml": tmp_path / "s.toml", "site": "sisters", "group": "sisters"}}
    cfg = _cfg(tmp_path, slopes)
    cfg["process"] = {"group_wait_minutes": 60}
    return cfg


def _flight(cfg, folder, status="downloaded", at=T0 - dt.timedelta(hours=2)):
    date, site = folder[:6], folder.split("_")[1]
    st = {"folder": folder, "status": status, "site": site,
          "date": dt.datetime.strptime(date, "%y%m%d").date().isoformat(),
          "downloaded_at": sp._iso(at)}
    sp.write_state(cfg, folder, st)


def test_groups_combine_sites_and_wait_for_every_member(tmp_path):
    cfg = _pcfg(tmp_path)
    _flight(cfg, "261129_professor_sz_rtk")
    _flight(cfg, "261129_widow_sz_rtk", status="uploading")
    g, why = sp.next_group(cfg, T0)
    assert g is None and "261129_widow_sz_rtk" in why
    _flight(cfg, "261129_widow_sz_rtk", at=T0 - dt.timedelta(minutes=30))
    g, why = sp.next_group(cfg, T0)
    assert g is None and "after the last download" in why
    g, _ = sp.next_group(cfg, T0 + dt.timedelta(minutes=31))
    assert g["id"] == "261129_profwidow" and g["flights"] == ["261129_professor_sz_rtk", "261129_widow_sz_rtk"]


def test_order_blocks_per_path_not_across_paths(tmp_path):
    cfg = _pcfg(tmp_path)
    _flight(cfg, "261129_professor_sz_rtk")
    _flight(cfg, "261129_widow_sz_rtk", status="uploading")       # Prof+Widow not ready
    _flight(cfg, "261129_sisters_sz_rtk")
    _flight(cfg, "261201_professor_sz_rtk")
    _flight(cfg, "261201_widow_sz_rtk")
    g, _ = sp.next_group(cfg, T0)
    assert g["id"] == "261129_sisters"                            # no path in common: goes ahead
    sp.write_group(cfg, "261129_sisters", {**g, "status": "delivered"})
    g, why = sp.next_group(cfg, T0)
    assert g is None and "older survey" in why                    # 261201 waits for 261129 profwidow


def test_hold_blocks_newer_until_resolved_and_one_job_at_a_time(tmp_path):
    cfg = _pcfg(tmp_path)
    _flight(cfg, "261129_sisters_sz_rtk")
    _flight(cfg, "261201_sisters_sz_rtk")
    sp.write_group(cfg, "261129_sisters", {"id": "261129_sisters", "status": "hold", "flights": []})
    g, why = sp.next_group(cfg, T0)
    assert g is None and "hold" in why
    assert sp.resolve(cfg, "261129_sisters", skip="GNSS bad on 11/29, Ron") == 0
    g, _ = sp.next_group(cfg, T0)
    assert g["id"] == "261201_sisters"
    sp.write_group(cfg, "261201_sisters", {**g, "status": "processing", "pid": os.getpid()})
    _flight(cfg, "261129_professor_sz_rtk")
    assert sp.next_group(cfg, T0)[0] is None                      # one ODM job on the host


def test_a_dead_runner_becomes_failed_and_alerts(tmp_path, alerts):
    cfg = _pcfg(tmp_path)
    _flight(cfg, "261129_sisters_sz_rtk")
    sp.write_group(cfg, "261129_sisters", {"id": "261129_sisters", "group": "sisters", "status": "processing",
                                           "pid": 2 ** 22 + 12345, "flights": []})
    g, why = sp.next_group(cfg, T0)
    assert g is None and "failed" in why and alerts and "died" in alerts[0]


@pytest.mark.parametrize("hhmm, night", [("20:59", False), ("21:00", True), ("02:00", True),
                                         ("04:59", True), ("05:00", False), ("14:00", False)])
def test_night_window_is_local_time(tmp_path, hhmm, night):
    from zoneinfo import ZoneInfo
    cfg = _pcfg(tmp_path)
    t = dt.datetime.combine(dt.date(2026, 11, 30), dt.time.fromisoformat(hhmm),
                            tzinfo=ZoneInfo("America/Denver"))
    assert sp._in_night(cfg, t.astimezone(UTC)) is night


def test_process_flight_command(tmp_path):
    cfg = sp.load_config(REPO / "slopes" / "survey_producer.toml")
    g = {"id": "261129_sisters", "date": "2026-11-29", "group": "sisters", "flights": ["x"]}
    inp = {"flight": Path("/f"), "ground": Path("/g.vrt"), "polygon": Path("/p.geojson"),
           "structures": cfg["slopes"]["Sisters"]["structures"]}
    cmd = sp.process_flight_cmd(cfg, g, inp, Path("/w"))
    s = " ".join(cmd)
    assert "--select b --select-set min_views=12 min_directions=3" in s
    assert "--snow-off /g.vrt --polygon /p.geojson --no-gcps --no-upload" in s
    assert "--structures /home/avachain/data/static/Sisters/structures/structures.csv" in s
    assert "--flight-id sisters/20261129" in s
    inp["structures"] = None
    assert "--no-structures" in sp.process_flight_cmd(cfg, g, inp, Path("/w"))


def test_run_group_end_to_end_with_a_stand_in_process_flight(tmp_path, alerts, monkeypatch):
    """build_inputs (symlinks, ground VRT, path polygons) -> process_flight -> deliver."""
    cfg, dsm, _ = _deliver_setup(tmp_path)
    uas = tmp_path / "uas"
    (uas / ".venv" / "bin").mkdir(parents=True)
    (uas / ".venv" / "bin" / "python").symlink_to(sys.executable)
    (uas / "scripts").mkdir()
    (uas / "scripts" / "process_flight.py").write_text(f'''
import json, shutil, sys
from pathlib import Path
a = sys.argv
work = Path(a[a.index("--work") + 1]); work.mkdir(parents=True, exist_ok=True)
flight = Path(a[a.index("--flight") + 1])
assert sorted(p.name for p in (flight / "images").iterdir()) == ["DJI_20261129133527_0001_V.JPG",
                                                                 "DJI_20261129134826_0001_V.JPG"]
assert sorted(p.name for p in (flight / "gnss").iterdir()) == ["DJI_20261129133527_0002_D.MRK",
                                                               "DJI_20261129134826_0002_D.MRK"]
assert a[a.index("--snow-off") + 1].endswith("ground.vrt")
poly = json.loads(Path(a[a.index("--polygon") + 1]).read_text())
assert sorted(f["properties"]["path"] for f in poly["features"]) == ["Professor_PTC", "Widow"]
assert "--no-structures" in a
shutil.copy("{dsm}", work / "dsm.tif")
(work / "qa.json").write_text(json.dumps({{"status": "hold", "final_dsm": str(work / "dsm.tif"),
    "shift_applied": {{"source": "structures", "enu_m": [0, 0, 0]}},
    "checks": [{{"name": "images_aligned_ratio", "pass": True}}, {{"name": "negative_fraction", "pass": False}}]}}))
sys.exit(5)
''')
    cfg["paths"].update(uas_pipeline=str(uas), nodeodm_lock=str(tmp_path / "nodeodm.lock"))
    cfg["process"] = {"rtklib_bin": "/nonexistent"}
    cfg["_path"] = tmp_path / "producer.toml"
    cfg["s3"]["dsm_prefix"] = "avachain/dsm"
    sent = []
    monkeypatch.setattr(sp, "_aws", lambda c, *a, **k: sent.append(a) or "")
    for folder, ts in (("261129_professor_sz_rtk", "20261129133527"), ("261129_widow_sz_rtk", "20261129134826")):
        d = sp.flight_dir(cfg, folder)
        (d / "images").mkdir(parents=True)
        (d / "gnss").mkdir()
        (d / "images" / f"DJI_{ts}_0001_V.JPG").write_bytes(b"jpg")
        (d / "gnss" / f"DJI_{ts}_0002_D.MRK").write_text("1\n")
        (d / "gnss" / "ppk_file_name.pbk").write_text("x")      # in both folders: not linked
        sp.write_state(cfg, folder, {"folder": folder, "status": "downloaded", "site": folder.split("_")[1],
                                     "date": "2026-11-29", "downloaded_at": sp._iso(T0 - dt.timedelta(hours=2))})
    assert sp.process(cfg, now=T0, launch=False) == 0
    g = sp.read_group(cfg, "261129_profwidow")
    assert g["status"] == "processing"
    assert sp.run_group(cfg, "261129_profwidow") == 0
    g = sp.read_group(cfg, "261129_profwidow")
    assert g["status"] == "delivered" and g["process_flight_rc"] == 5      # held only on a DEM check
    for name in ("Professor_PTC", "Widow"):
        body = json.loads((tmp_path / name / "surveys" / f"261129_{name}_snowHeight.READY").read_text())
        assert body["source_copy"]["dsm_sha256"] == sp.sha256(dsm)
        assert set(body["flights"]) == {"261129_professor_sz_rtk", "261129_widow_sz_rtk"}
    assert sp.read_state(cfg, "261129_widow_sz_rtk")["delivered"]
    assert not alerts
    # run_group's own write of the group state keeps deliver's DSM upload record
    assert g["dsm_upload"]["ok"] and set(g["dsm_upload"]["paths"]) == {"Professor_PTC", "Widow"}
    assert sorted(a[3] for a in sent if a[:2] == ("s3", "cp")) == [
                                         "s3://b/avachain/dsm/professor/261129_professor_sz_odm_dsm.tiff",
                                         "s3://b/avachain/dsm/widow/261129_widow_sz_odm_dsm.tiff"]


def test_review_dates_process_but_never_deliver(tmp_path, alerts, monkeypatch):
    cfg = _pcfg(tmp_path)
    cfg["process"]["review_dates"] = ["2026-11-29"]
    cfg["paths"].update(nodeodm_lock=str(tmp_path / "lock"), uas_pipeline=str(tmp_path))
    cfg["_path"] = tmp_path / "p.toml"
    gid = "261129_sisters"
    work = sp.group_dir(cfg, gid) / "work"
    work.mkdir(parents=True)
    (work / "qa.json").write_text(json.dumps({"status": "pass", "checks": [{"name": "x", "pass": True}]}))
    sp.write_group(cfg, gid, {"id": gid, "date": "2026-11-29", "group": "sisters", "flights": [], "log": "l"})
    monkeypatch.setattr(sp, "build_inputs", lambda c, g: {"structures": None, "flight": "f", "ground": "g",
                                                         "polygon": "p"})
    monkeypatch.setattr(sp.subprocess, "run", lambda *a, **k: type("R", (), {"returncode": 0})())
    monkeypatch.setattr(sp, "deliver", lambda *a, **k: pytest.fail("delivered a review date"))
    assert sp.run_group(cfg, gid) == 5
    g = sp.read_group(cfg, gid)
    assert g["status"] == "hold" and "review_dates" in g["reason"] and "held for review" in alerts[0]


# --------- Cleanup ---------

def _cleanup_setup(tmp_path):
    cfg, dsm, qa = _deliver_setup(tmp_path)
    gid = "261129_profwidow"
    work = sp.group_dir(cfg, gid) / "work"
    for d in ("odm/odm_dem", "odm/odm_orthophoto", "odm/odm_report", "odm/odm_texturing",
              "odm/entwine_pointcloud", "products", "images_selected", "gnss"):
        (work / d).mkdir(parents=True)
    for f in ("odm/odm_dem/dsm.tif", "odm/odm_dem/dsm_gnss_shifted.tif", "odm/odm_orthophoto/o.tif",
              "odm/odm_report/stats.json", "odm/odm_texturing/t.obj", "products/snow_height_5cm.tif",
              "gnss/gnss_shift.json"):
        (work / f).write_bytes(b"x" * 1000)
    (work / "qa.json").write_text(json.dumps({"final_dsm": str(work / "odm/odm_dem/dsm_gnss_shifted.tif")}))
    flights = ["261129_professor_sz_rtk", "261129_widow_sz_rtk"]
    for f in flights:
        d = sp.flight_dir(cfg, f)
        (d / "images").mkdir(parents=True)
        (d / "gnss").mkdir()
        (d / "images" / "DJI_1_V.JPG").write_bytes(b"j" * 5000)
        (d / "gnss" / "DJI_1_D.MRK").write_text("1\n")
    g = {"id": gid, "date": "2026-11-29", "group": "profwidow", "flights": flights, "status": "delivered",
         "started": sp._iso(T0)}
    sp.write_group(cfg, gid, g)
    return cfg, g, work


def _done(tmp_path, name, mtime):
    sd = tmp_path / name / "surveys"
    sd.mkdir(parents=True, exist_ok=True)
    m = sd / f"261129_{name}_snowHeight.DONE"
    m.write_text("{}")
    os.utime(m, (mtime.timestamp(), mtime.timestamp()))


def test_cleanup_waits_for_done_on_every_path_plus_seven_days(tmp_path):
    cfg, g, _ = _cleanup_setup(tmp_path)
    due, why = sp.cleanup_due(cfg, g, T0 + dt.timedelta(days=30))
    assert not due and "not DONE" in why
    _done(tmp_path, "Professor_PTC", T0)
    assert not sp.cleanup_due(cfg, g, T0 + dt.timedelta(days=30))[0]       # Widow still running
    _done(tmp_path, "Widow", T0 + dt.timedelta(days=1))
    assert not sp.cleanup_due(cfg, g, T0 + dt.timedelta(days=7, hours=23))[0]
    assert sp.cleanup_due(cfg, g, T0 + dt.timedelta(days=8))[0]
    for status in ("hold", "failed", "processing"):
        assert not sp.cleanup_due(cfg, {**g, "status": status}, T0 + dt.timedelta(days=99))[0]


def test_cleanup_keeps_final_dsm_ortho_report_gnss_and_deliveries(tmp_path):
    cfg, g, work = _cleanup_setup(tmp_path)
    for name in ("Professor_PTC", "Widow"):
        _done(tmp_path, name, T0)
    deliv = sp.work_dir(cfg) / "deliveries" / "261129_profwidow" / "source"
    deliv.mkdir(parents=True)
    (deliv / "dsm.tif").write_bytes(b"d")
    assert sp.cleanup(cfg, now=T0 + dt.timedelta(days=6)) == 0
    assert (sp.flight_dir(cfg, g["flights"][0]) / "images").exists()        # not yet
    sp.cleanup(cfg, now=T0 + dt.timedelta(days=8))
    for f in g["flights"]:
        assert not (sp.flight_dir(cfg, f) / "images").exists()
        assert (sp.flight_dir(cfg, f) / "gnss" / "DJI_1_D.MRK").exists()
    kept = {p.relative_to(work).as_posix() for p in work.rglob("*") if p.is_file()}
    assert kept == {"qa.json", "odm/odm_dem/dsm_gnss_shifted.tif", "odm/odm_orthophoto/o.tif",
                    "odm/odm_report/stats.json", "gnss/gnss_shift.json"}
    assert (deliv / "dsm.tif").exists()
    st = sp.read_group(cfg, g["id"])
    assert st["cleaned"] and st["cleaned_bytes"] == 2 * 5000 + 3 * 1000


def test_cleanup_dry_run_deletes_nothing(tmp_path):
    cfg, g, work = _cleanup_setup(tmp_path)
    for name in ("Professor_PTC", "Widow"):
        _done(tmp_path, name, T0)
    sp.cleanup(cfg, now=T0 + dt.timedelta(days=8), dry_run=True)
    assert (work / "odm/odm_texturing/t.obj").exists() and "cleaned" not in sp.read_group(cfg, g["id"])


@pytest.mark.parametrize("qa, held", [
    ({"shift_applied": {"source": "gnss"}, "checks": []}, True),                    # GNSS alone
    ({"shift_applied": {"source": "gnss"}, "checks": [
        {"name": "structure_residual_up_m", "pass": True},
        {"name": "structure_residual_horizontal_m", "pass": False}]}, True),        # check failed
    ({"shift_applied": {"source": "gnss"}, "checks": [
        {"name": "structure_residual_up_m", "pass": True},
        {"name": "structure_residual_horizontal_m", "pass": True}]}, False),        # confirmed
    ({"shift_applied": {"source": "structures"}, "checks": []}, False),
    ({"shift_applied": {"source": None}, "checks": [{"name": "gcps_used", "pass": True}]}, False),
    ({"shift_applied": {"source": None}, "checks": []}, True),                     # raw RTK offset
    ({"checks": [{"name": "structures_used", "pass": True},                         # pre-f2c900b qa.json
                 {"name": "structure_plane_residual_m", "pass": True}]}, False),
    ({"shift_applied": {"source": None}, "checks": [{"name": "structures_used", "pass": True},
                 {"name": "structure_plane_residual_m", "pass": True}]}, True),     # new qa: trust the key
])
def test_gnss_shift_needs_a_cross_check(qa, held):
    """uas_work 2026-11-30: EC01 PPK on 11/24 was 5.6 m off vertically with IQR U 0.31 m."""
    assert (sp.crosscheck_problem(qa) is not None) is held


def test_deliver_holds_an_unconfirmed_gnss_shift(tmp_path):
    cfg, dsm, qa = _deliver_setup(tmp_path)
    q = json.loads(qa.read_text())
    q["checks"] = [c for c in q["checks"] if not c["name"].startswith("structure_")]
    qa.write_text(json.dumps(q))
    assert sp.deliver(cfg, D, "profwidow", dsm, qa) == 5
    assert not (tmp_path / "Widow" / "surveys").exists()


def test_hand_delivery_records_the_group_so_process_skips_it(tmp_path):
    cfg, dsm, qa = _deliver_setup(tmp_path)
    assert sp.deliver(cfg, D, "profwidow", dsm, qa, flights=["261129_professor_sz_rtk"]) == 0
    g = sp.read_group(cfg, "261129_profwidow")
    assert g["status"] == "delivered" and g["flights"] == ["261129_professor_sz_rtk"]


# --------- RTK base frame (Ron, 2026-12-01) ---------
#
# From 11/29 the RTK base sits on a surveyed point whose coordinates are ITRF at
# the current epoch: the DSM is off from NAD83(2011) by the frame difference only.

RTK_BASE = {"from_date": "2026-11-29", "frame_epsg": 7912, "max_structure_diff_m": 0.5}


def test_frame_shift_is_the_itrf_nad83_difference_at_loveland():
    """11/29: Sisters structures -1.12/+0.44/-0.75, Prof/Widow PPK -1.35/+0.46/-0.56 and -1.42/+0.38/-0.68."""
    e, n, u = sp.frame_shift_enu(X0, Y0, 7912, D)
    assert e == pytest.approx(-1.36, abs=0.03)
    assert n == pytest.approx(0.50, abs=0.03)
    assert u == pytest.approx(-0.84, abs=0.03)
    # time-dependent: the plate moves ~2 cm/yr against ITRF, so a decade apart differs
    e10, n10, _ = sp.frame_shift_enu(X0, Y0, 7912, dt.date(2016, 11, 29))
    assert 0.05 < np.hypot(e - e10, n - n10) < 0.5


def test_rtk_base_applies_from_its_date_and_skips_the_cors_ppk(tmp_path):
    cfg = sp.load_config(REPO / "slopes" / "survey_producer.toml")
    assert sp.rtk_base(cfg, "profwidow", "2026-11-29")["frame_epsg"] == 7912
    assert sp.rtk_base(cfg, "sisters", "2026-11-24") is None            # self-surveyed base that day
    inp = {"flight": Path("/f"), "ground": Path("/g.vrt"), "polygon": Path("/p.geojson"), "structures": None}
    g = {"id": "x", "date": "2026-11-29", "group": "profwidow", "flights": []}
    assert "--no-gnss-shift" in sp.process_flight_cmd(cfg, g, inp, Path("/w"))
    g.update(date="2026-11-24", group="sisters")
    assert "--no-gnss-shift" not in sp.process_flight_cmd(cfg, g, inp, Path("/w"))


def test_translate_dsm_moves_the_grid_and_the_values(tmp_path):
    _, dsm = _planes(tmp_path)
    sp.translate_dsm(dsm, tmp_path / "t.tif", [-1.36, 0.5, -0.84])
    with rasterio.open(dsm) as a, rasterio.open(tmp_path / "t.tif") as b:
        assert b.transform.c == pytest.approx(a.transform.c + 1.36)
        assert b.transform.f == pytest.approx(a.transform.f - 0.5)
        assert b.crs == a.crs and b.nodata == a.nodata
        va, vb = a.read(1), b.read(1)
        ok = va != a.nodata
        assert np.allclose(vb[ok], va[ok] + 0.84, atol=1e-3)
        assert (vb[~ok] == b.nodata).all()                   # holes stay holes


def _poly(tmp_path):
    p = tmp_path / "paths.geojson"
    p.write_text(json.dumps({"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {},
                 "geometry": {"type": "Polygon", "coordinates": [[[X0, Y0], [X0 + 50, Y0], [X0 + 50, Y0 - 50],
                                                                   [X0, Y0 - 50], [X0, Y0]]]}}]}))
    return p


def test_apply_frame_shift_structures_are_checked_not_replaced(tmp_path):
    qa = {"shift_applied": {"source": "structures"}, "structures": {"shift_enu_m": [-1.118, 0.435, -0.746]},
          "checks": []}
    fs, chk = sp.apply_frame_shift(RTK_BASE, qa, _poly(tmp_path), D, tmp_path)
    assert fs is None and chk["ok"] and max(abs(v) for v in chk["diff_m"]) < 0.3
    qa["structures"]["shift_enu_m"] = [-0.46, 0.42, -0.44]               # 11/24, self-surveyed base
    _, chk = sp.apply_frame_shift(RTK_BASE, qa, _poly(tmp_path), D, tmp_path)
    assert not chk["ok"]


def test_apply_frame_shift_translates_an_unshifted_dsm_only(tmp_path):
    _, dsm = _planes(tmp_path)
    qa = {"final_dsm": str(dsm), "shift_applied": {"source": None, "enu_m": None},
          "checks": [{"name": "gcps_used", "pass": False}]}
    fs, chk = sp.apply_frame_shift(RTK_BASE, qa, _poly(tmp_path), D, tmp_path)
    assert chk is None and fs["source"] == "rtk_base_frame" and Path(fs["dsm"]).exists()
    assert fs["from_dsm"] == str(dsm) and fs["enu_m"][2] == pytest.approx(-0.84, abs=0.03)
    qa["checks"] = [{"name": "gcps_used", "pass": True}]                  # GCPs georeference it
    assert sp.apply_frame_shift(RTK_BASE, qa, _poly(tmp_path), D, tmp_path) == (None, None)


def test_frame_shift_replaces_gcps_and_gnss_in_the_gate_but_nothing_else():
    qa = {"shift_applied": {"source": None}, "checks": [
        {"name": "gcps_used", "pass": False}, {"name": "gnss_shift", "pass": False},
        {"name": "path_polygon_coverage", "pass": False}, {"name": "negative_fraction", "pass": False}]}
    fs = {"source": "rtk_base_frame"}
    assert sp.crosscheck_problem(qa) and sp.crosscheck_problem(qa, fs) is None
    assert sp.dsm_checks_failed(qa) == ["gcps_used", "gnss_shift"]
    assert sp.dsm_checks_failed(qa, fs) == []
    qa["checks"].append({"name": "reprojection_error_px", "pass": False})
    assert sp.dsm_checks_failed(qa, fs) == ["reprojection_error_px"]


def test_deliver_with_a_frame_shift_records_it(tmp_path):
    cfg, dsm, qa = _deliver_setup(tmp_path)
    q = json.loads(qa.read_text())
    q["shift_applied"] = {"source": None, "enu_m": None}
    q["checks"] = [{"name": "images_aligned_ratio", "pass": True}, {"name": "gcps_used", "pass": False}]
    qa.write_text(json.dumps(q))
    assert sp.deliver(cfg, D, "profwidow", dsm, qa) == 5                  # raw RTK offset: held
    fs, _ = sp.apply_frame_shift(RTK_BASE, q, _poly(tmp_path), D, tmp_path)
    assert sp.deliver(cfg, D, "profwidow", Path(fs["dsm"]), qa, frame_shift=fs) == 0
    body = json.loads((tmp_path / "Widow" / "surveys" / "261129_Widow_snowHeight.READY").read_text())
    assert body["frame_shift"]["enu_m"] == fs["enu_m"] and body["forced_on_hold"] is None
    # DSM = DEM + 1 m on a 2 % ramp in x: +0.84 m up, and 1.36 m east puts lower ground under it
    assert body["snow_height"]["p50_m"] == pytest.approx(1.0 + 0.84 - 0.02 * 1.36, abs=0.03)
    assert sp.read_group(cfg, "261129_profwidow")["frame_shift"]["dsm"] == fs["dsm"]


def test_run_group_with_rtk_base_delivers_the_frame_shifted_dsm(tmp_path, alerts):
    """Professor/Widow from 11/29: no GCPs, no structures, CORS PPK skipped -> frame shift, delivered."""
    cfg, dsm, _ = _deliver_setup(tmp_path)
    uas = tmp_path / "uas"
    (uas / ".venv" / "bin").mkdir(parents=True)
    (uas / ".venv" / "bin" / "python").symlink_to(sys.executable)
    (uas / "scripts").mkdir()
    (uas / "scripts" / "process_flight.py").write_text(f'''
import json, shutil, sys
from pathlib import Path
a = sys.argv
assert "--no-gnss-shift" in a and "--no-structures" in a
work = Path(a[a.index("--work") + 1]); work.mkdir(parents=True, exist_ok=True)
shutil.copy("{dsm}", work / "dsm.tif")
(work / "qa.json").write_text(json.dumps({{"status": "hold", "final_dsm": str(work / "dsm.tif"),
    "shift_applied": {{"source": None, "enu_m": None}},
    "checks": [{{"name": "images_aligned_ratio", "pass": True}}, {{"name": "gcps_used", "pass": False}},
               {{"name": "path_polygon_coverage", "pass": False}}]}}))
sys.exit(5)
''')
    cfg["paths"].update(uas_pipeline=str(uas), nodeodm_lock=str(tmp_path / "nodeodm.lock"))
    cfg["process"] = {"rtklib_bin": "/nonexistent"}
    cfg["rtk_base"] = {"profwidow": dict(RTK_BASE)}
    cfg["_path"] = tmp_path / "producer.toml"
    for folder in ("261129_professor_sz_rtk", "261129_widow_sz_rtk"):
        d = sp.flight_dir(cfg, folder)
        (d / "images").mkdir(parents=True)
        (d / "gnss").mkdir()
        sp.write_state(cfg, folder, {"folder": folder, "status": "downloaded", "site": folder.split("_")[1],
                                     "date": "2026-11-29", "downloaded_at": sp._iso(T0 - dt.timedelta(hours=2))})
    assert sp.process(cfg, now=T0, launch=False) == 0
    assert sp.run_group(cfg, "261129_profwidow") == 0
    g = sp.read_group(cfg, "261129_profwidow")
    assert g["status"] == "delivered" and g["frame_shift"]["source"] == "rtk_base_frame"
    body = json.loads((tmp_path / "Professor_PTC" / "surveys" / "261129_Professor_PTC_snowHeight.READY").read_text())
    assert body["dsm"].endswith("dsm_frame_shifted.tif") and body["frame_shift"]["enu_m"] == g["frame_shift"]["enu_m"]
    assert body["snow_height"]["p50_m"] == pytest.approx(1.0 + 0.84 - 0.02 * 1.36, abs=0.03)
    assert not alerts


@pytest.mark.parametrize("structures, held", [
    ([-1.04, 1.19, -0.736], True),         # 12-03 Sisters, 4 structures: N +0.68 m off the frame
    ([-1.118, 0.435, -0.746], False),      # 11/29 Sisters, 7 structures: within 0.5 m
])
def test_run_group_holds_when_structures_disagree_with_the_frame(tmp_path, alerts, monkeypatch,
                                                                 structures, held):
    """Ron, 2026-12-03: a structures-vs-frame mismatch held, not delivered on the structures
    (12-03 was, and read ~0 m of snow where the frame gave +0.52 m)."""
    cfg = _pcfg(tmp_path)
    cfg["rtk_base"] = {"sisters": dict(RTK_BASE)}
    cfg["paths"].update(nodeodm_lock=str(tmp_path / "lock"), uas_pipeline=str(tmp_path))
    cfg["_path"] = tmp_path / "p.toml"
    gid = "261203_sisters"
    work = sp.group_dir(cfg, gid) / "work"
    work.mkdir(parents=True)
    (work / "qa.json").write_text(json.dumps({
        "status": "hold", "final_dsm": str(work / "dsm_structure_shifted.tif"),
        "shift_applied": {"source": "structures", "enu_m": structures},
        "structures": {"shift_enu_m": structures, "applied": True},
        "checks": [{"name": "structures_used", "pass": True}, {"name": "negative_fraction", "pass": False}]}))
    sp.write_group(cfg, gid, {"id": gid, "date": "2026-12-03", "group": "sisters", "flights": [], "log": "l"})
    poly = _poly(tmp_path)
    monkeypatch.setattr(sp, "build_inputs", lambda c, g: {"structures": {"csv": "s", "ref": "r"},
                                                         "flight": tmp_path, "ground": "g", "polygon": poly})
    monkeypatch.setattr(sp.subprocess, "run", lambda *a, **k: type("R", (), {"returncode": 5})())
    delivered = []
    monkeypatch.setattr(sp, "deliver", lambda *a, **k: delivered.append(a) or 0)
    rc = sp.run_group(cfg, gid)
    g = sp.read_group(cfg, gid)
    assert g["frame_check"]["ok"] is (not held)
    if held:
        assert rc == 5 and not delivered
        assert g["status"] == "hold" and "structures disagree with the RTK base frame" in g["reason"]
        assert len(alerts) == 1 and "on HOLD" in alerts[0]
    else:
        assert rc == 0 and len(delivered) == 1 and g["status"] == "delivered" and not alerts


# --------- GCP targets on snow flights, record only (Ron, 2026-12-01) ---------

def test_load_gcp_csv_averages_occupations(tmp_path):
    p = tmp_path / "g.csv"
    p.write_text("OBJECTID,Layer,gcp_id,X,Y,Elevation\n1,L,PW-01,100.0,200.0,3600.00\n"
                 "2,L,PW-01,100.2,200.0,3600.02\n3,L, PW-02 ,300.0,400.0,3700.0\n")
    g = sp.load_gcp_csv(p)
    assert set(g) == {"PW-01", "PW-02"}
    assert g["PW-01"] == pytest.approx((100.1, 200.0, 3600.01))


def test_dsm_minus_gcps_median_in_radius_and_skips_off_grid(tmp_path):
    arr = np.full((40, 40), 3600.0, dtype="float32")
    arr[18:22, 18:22] = 3600.5                       # a boulder under the target
    dsm = _raster(tmp_path / "d.tif", arr, 1000.0, 2000.0, 0.05, crs="EPSG:326" + "13")
    cx, cy = 1000.0 + 20 * 0.05, 2000.0 - 20 * 0.05
    dz = sp.dsm_minus_gcps(dsm, {"A": (cx, cy, 3600.3), "FLAT": (1000.3, 1999.7, 3600.1),
                                 "OFF": (5000.0, 5000.0, 0.0)}, radius_m=0.05)
    assert dz["A"] == pytest.approx(0.2, abs=1e-3)   # median of the boulder top, not the flat
    assert dz["FLAT"] == pytest.approx(-0.1, abs=1e-3)
    assert "OFF" not in dz


def _run_group_env(tmp_path, finder_rc, finder_status):
    """_deliver_setup + a stand-in process_flight (copies the DSM) and find_gcps."""
    cfg, dsm, _ = _deliver_setup(tmp_path)
    uas = tmp_path / "uas"
    (uas / ".venv" / "bin").mkdir(parents=True)
    (uas / ".venv" / "bin" / "python").symlink_to(sys.executable)
    (uas / "scripts").mkdir()
    (uas / "scripts" / "process_flight.py").write_text(f'''
import json, shutil, sys
from pathlib import Path
a = sys.argv
work = Path(a[a.index("--work") + 1]); work.mkdir(parents=True, exist_ok=True)
shutil.copy("{dsm}", work / "dsm.tif")
(work / "qa.json").write_text(json.dumps({{"status": "pass", "final_dsm": str(work / "dsm.tif"),
    "shift_applied": {{"source": "structures", "enu_m": [0, 0, 0]}},
    "checks": [{{"name": "images_aligned_ratio", "pass": True}}]}}))
''')
    (uas / "scripts" / "find_gcps.py").write_text(f'''
import json, sys
from pathlib import Path
a = sys.argv
assert Path(a[a.index("--images") + 1]).name == "images"
out = Path(a[a.index("--out") + 1]); out.mkdir(parents=True, exist_ok=True)
(out / "gcp_report.json").write_text(json.dumps({{"status": {json.dumps(finder_status)}}}))
sys.exit({finder_rc})
''')
    gcsv = tmp_path / "gcps.csv"
    # the stand-in DSM is 3601 + 0.02 (x - X0) inside its extent
    gcsv.write_text(f"gcp_id,X,Y,Elevation\nPW-01,{X0 + 30},{Y0 - 30},{3601 + 0.6 - 0.2}\n"
                    f"PW-02,{X0 + 40},{Y0 - 40},{3601 + 0.8 + 0.1}\nPW-03,{X0 + 50},{Y0 - 50},3000\n")
    cfg["paths"].update(uas_pipeline=str(uas), nodeodm_lock=str(tmp_path / "nodeodm.lock"))
    cfg["process"] = {"rtklib_bin": "/nonexistent"}
    cfg["gcp_check"] = {"profwidow": {"csv": str(gcsv), "radius_m": 0.25}}
    cfg["_path"] = tmp_path / "producer.toml"
    for folder, ts in (("261129_professor_sz_rtk", "20261129133527"), ("261129_widow_sz_rtk", "20261129134826")):
        d = sp.flight_dir(cfg, folder)
        (d / "images").mkdir(parents=True)
        (d / "gnss").mkdir()
        (d / "images" / f"DJI_{ts}_0001_V.JPG").write_bytes(b"jpg")
        (d / "gnss" / f"DJI_{ts}_0002_D.MRK").write_text("1\n")
        sp.write_state(cfg, folder, {"folder": folder, "status": "downloaded", "site": folder.split("_")[1],
                                     "date": "2026-11-29", "downloaded_at": sp._iso(T0 - dt.timedelta(hours=2))})
    assert sp.process(cfg, now=T0, launch=False) == 0
    return cfg


def test_gcp_targets_are_recorded_never_alerted(tmp_path, alerts):
    """Exit 4 (review) still records; only 'ok' targets count; a 0.2 m reading is
    stored, not alerted, and the survey is delivered as usual."""
    cfg = _run_group_env(tmp_path, 4, {"PW-01": "ok", "PW-02": {"state": "ok"}, "PW-03": "inconsistent",
                                       "PW-04": "not-found"})
    assert sp.run_group(cfg, "261129_profwidow") == 0
    g = sp.read_group(cfg, "261129_profwidow")
    assert g["status"] == "delivered"
    ck = g["gcp_check"]
    assert ck["mode"] == "record_only" and ck["finder_exit"] == 4
    assert ck["found"] == ["PW-01", "PW-02"] and ck["n"] == 2
    assert ck["dz_m"]["PW-01"] == pytest.approx(0.2, abs=0.02)
    assert ck["dz_m"]["PW-02"] == pytest.approx(-0.1, abs=0.02)
    assert "ok" not in ck and "tolerance_m" not in ck
    body = json.loads((tmp_path / "Widow" / "surveys" / "261129_Widow_snowHeight.READY").read_text())
    assert body["gcp_checkpoints"]["dz_m"] == ck["dz_m"]
    assert not alerts


def test_a_failing_finder_never_stops_a_delivery(tmp_path, alerts):
    cfg = _run_group_env(tmp_path, 1, {})
    assert sp.run_group(cfg, "261129_profwidow") == 0
    g = sp.read_group(cfg, "261129_profwidow")
    assert g["status"] == "delivered"
    assert "find_gcps exit 1" in g["gcp_check"]["error"]
    assert not alerts


def test_groups_without_gcp_check_skip_the_finder(tmp_path, alerts):
    cfg = _run_group_env(tmp_path, 0, {"PW-01": "ok"})
    cfg.pop("gcp_check")
    assert sp.run_group(cfg, "261129_profwidow") == 0
    assert "gcp_check" not in sp.read_group(cfg, "261129_profwidow")


def test_repo_toml_gcp_check_is_record_only():
    cfg = sp.load_config(REPO / "slopes" / "survey_producer.toml")
    for group in ("profwidow", "sisters"):
        c = cfg["gcp_check"][group]
        assert c["csv"].startswith("/home/avachain/data/static/")
        assert not {"max_median_dz_m", "min_points", "alert"} & set(c)


# --------- Change since the previous survey (Ron, 2026-12-08) ---------
# 12-07 Widow: a failed ODM reconstruction was delivered (p10 +1.85 m only
# warned) and reached SNOWPACK. survey_check's change check now runs here too.

def _previous_widow(tmp_path, hs_value: float):
    """A DONE Widow survey on 11-20, on the DEM grid, reading `hs_value` everywhere."""
    import survey_markers as sm
    sd = tmp_path / "Widow" / "surveys"
    sd.mkdir(parents=True, exist_ok=True)
    tif = _raster(sd / "261120_Widow_snowHeight.tif", np.full((200, 200), hs_value, "float32"),
                  X0, Y0, 0.5)
    sm.marker_path(tif, "DONE").write_text("{}")
    return tif


def test_deliver_refuses_a_change_the_weather_cannot_explain(tmp_path):
    cfg, dsm, qa = _deliver_setup(tmp_path)
    _previous_widow(tmp_path, -4.0)          # new reads ~+1 m: +5 m everywhere, no station change
    assert sp.deliver(cfg, D, "profwidow", dsm, qa) == 2
    assert not list((tmp_path / "Widow" / "surveys").glob("261129_*"))
    assert not (tmp_path / "Professor_PTC" / "surveys").exists() or \
        not list((tmp_path / "Professor_PTC" / "surveys").glob("261129_*"))    # a group goes together
    rep = (sp.work_dir(cfg) / "deliveries" / "261129_profwidow" / "Widow_survey_check.txt").read_text()
    assert rep.startswith("Widow survey 2026-11-29") and ": FAIL" in rep.splitlines()[0]
    assert "does not match the weather" in rep


def test_force_check_delivers_and_leaves_an_accept_for_the_chain(tmp_path):
    cfg, dsm, qa = _deliver_setup(tmp_path)
    _previous_widow(tmp_path, -4.0)
    assert sp.deliver(cfg, D, "profwidow", dsm, qa, force_check="slope-wide avalanche, Ron") == 0
    sd = tmp_path / "Widow" / "surveys"
    assert (sd / "261129_Widow_snowHeight.ACCEPT").read_text().startswith("slope-wide avalanche")
    body = json.loads((sd / "261129_Widow_snowHeight.READY").read_text())
    assert body["accepted_change"].startswith("slope-wide") and body["survey_check"]["result"] == "WARN"
    # Professor had no change problem: the reason was not given for it
    pd_ = tmp_path / "Professor_PTC" / "surveys"
    assert (pd_ / "261129_Professor_PTC_snowHeight.READY").exists()
    assert not (pd_ / "261129_Professor_PTC_snowHeight.ACCEPT").exists()
    assert json.loads((pd_ / "261129_Professor_PTC_snowHeight.READY").read_text())["accepted_change"] is None


def test_deliver_passes_a_consistent_change(tmp_path):
    cfg, dsm, qa = _deliver_setup(tmp_path)
    _previous_widow(tmp_path, 0.9)           # +0.1 m: fine
    assert sp.deliver(cfg, D, "profwidow", dsm, qa) == 0
    body = json.loads((tmp_path / "Widow/surveys/261129_Widow_snowHeight.READY").read_text())
    assert body["survey_check"]["result"] == "PASS"
    assert body["survey_check"]["pair"]["previous_date"] == "2026-11-20"


def test_run_group_hold_mail_carries_the_survey_check_report(tmp_path, monkeypatch):
    bodies = []
    monkeypatch.setattr(sp, "_alert", lambda cfg, site, subj, body: bodies.append((subj, body)))
    cfg = _pcfg(tmp_path)
    cfg["rtk_base"] = {"sisters": dict(RTK_BASE)}
    cfg["paths"].update(nodeodm_lock=str(tmp_path / "lock"), uas_pipeline=str(tmp_path))
    cfg["_path"] = tmp_path / "p.toml"
    gid = "261203_sisters"
    work = sp.group_dir(cfg, gid) / "work"
    work.mkdir(parents=True)
    s = [-1.118, 0.435, -0.746]                  # agrees with the frame: no frame hold
    (work / "qa.json").write_text(json.dumps({
        "status": "hold", "final_dsm": str(work / "dsm.tif"),
        "shift_applied": {"source": "structures", "enu_m": s},
        "structures": {"shift_enu_m": s, "applied": True},
        "checks": [{"name": "structures_used", "pass": True}]}))
    sp.write_group(cfg, gid, {"id": gid, "date": "2026-12-03", "group": "sisters", "flights": [], "log": "l"})
    monkeypatch.setattr(sp, "build_inputs", lambda c, g: {"structures": {"csv": "s", "ref": "r"},
                                                         "flight": tmp_path, "ground": "g",
                                                         "polygon": _poly(tmp_path)})
    monkeypatch.setattr(sp.subprocess, "run", lambda *a, **k: type("R", (), {"returncode": 0})())

    def refused(*a, **k):
        d = sp.work_dir(cfg) / "deliveries" / gid
        d.mkdir(parents=True, exist_ok=True)
        (d / "Sisters_survey_check.txt").write_text(
            "Sisters survey 2026-12-03 (x.tif): FAIL\nNOT PROCESSED\nWhy:\n  - does not match the weather\n")
        return 2
    monkeypatch.setattr(sp, "deliver", refused)
    assert sp.run_group(cfg, gid) == 5
    g = sp.read_group(cfg, gid)
    assert g["status"] == "hold" and g["reason"] == "survey_check FAILED for Sisters"
    (subj, body), = bodies
    assert "survey check FAILED (Sisters)" in subj
    assert "does not match the weather" in body and '--force-check "reason"' in body


# --------- DSM upload to S3, one folder per slope (Ron, 2026-12-11) ---------

def test_path_dsm_relabels_6342_and_keeps_every_value(tmp_path):
    _, dsm = _planes(tmp_path)
    info = sp.path_dsm(dsm, tmp_path / "out.tif", strip_rows=33)
    with rasterio.open(dsm) as a, rasterio.open(tmp_path / "out.tif") as b:
        assert a.crs.to_epsg() == 32613 and b.crs.to_epsg() == 6342
        assert b.transform == a.transform and b.nodata == a.nodata
        assert np.array_equal(a.read(1), b.read(1))
        assert "ellipsoidal" in b.tags()["VERTICAL_REFERENCE"]
    assert info["shape"] == [160, 160]


def test_path_dsm_refuses_a_foreign_crs_and_an_empty_cut(tmp_path):
    _, dsm = _planes(tmp_path, dsm_crs="EPSG:4326")
    with pytest.raises(ValueError, match="not a UTM zone 13N"):
        sp.path_dsm(dsm, tmp_path / "o.tif")
    _, dsm = _planes(tmp_path)
    with pytest.raises(ValueError, match="does not cover"):
        sp.path_dsm(dsm, tmp_path / "o.tif", bounds=(0, 0, 10, 10))


def test_dsm_key_one_folder_per_site():
    cfg = {"s3": {"dsm_prefix": "avachain/dsm/"}}
    assert sp.dsm_key(cfg, D, "widow", ["261129_professor_sz_rtk", "261129_widow_full_rtk"]) == \
        "avachain/dsm/widow/261129_widow_full_odm_dsm.tiff"
    # a site without its own flight in the group (Widow from the Professor flight)
    assert sp.dsm_key(cfg, D, "widow", ["261129_professor_sz_rtk"]) == \
        "avachain/dsm/widow/261129_widow_sz_odm_dsm.tiff"


def test_combined_group_is_cut_to_each_path_dem(tmp_path, monkeypatch):
    cfg, dsm, _ = _deliver_setup(tmp_path)
    cfg["s3"]["dsm_prefix"] = "avachain/dsm"
    # Widow's DEM: the western 30 m of the DSM only
    wdem = _raster(tmp_path / "wdem.tif", np.full((200, 60), 3600, "float32"), X0, Y0, 0.5)
    t = cfg["slopes"]["Widow"]["toml"]
    t.write_text(t.read_text().replace(f'dem = "{tmp_path / "dem.tif"}"', f'dem = "{wdem}"'))
    sent = []
    monkeypatch.setattr(sp, "_aws", lambda c, *a, **k: sent.append(a) or "")
    rec = sp.upload_dsm(cfg, D, "profwidow", dsm, ["261129_professor_sz_rtk"])
    heads = [a for a in sent if a[:2] == ("s3api", "head-object")]
    sent = [a for a in sent if a[:2] != ("s3api", "head-object")]
    assert len(heads) == 2 and len(sent) == 2 and all(a[:2] == ("s3", "cp") for a in sent)
    w, p = rec["Widow"], rec["Professor_PTC"]
    assert w["cut_to_dem"] and w["bounds"][2] <= X0 + 30 + 0.5 and w["shape"][1] < p["shape"][1]
    assert w["s3"] == "s3://b/avachain/dsm/widow/261129_widow_sz_odm_dsm.tiff"
    assert f"sha256={w['sha256']}" in sent[[a[3] for a in sent].index(w["s3"])][-1]
    assert not list((tmp_path / "work/deliveries/261129_profwidow/dsm_upload").iterdir())   # staged files gone


def test_single_path_group_uploads_the_dsm_whole(tmp_path, monkeypatch):
    cfg, dsm, _ = _deliver_setup(tmp_path)
    cfg["s3"]["dsm_prefix"] = "avachain/dsm"
    cfg["slopes"]["Widow"]["group"] = "widow"
    monkeypatch.setattr(sp, "_aws", lambda c, *a, **k: "")
    rec = sp.upload_dsm(cfg, D, "widow", dsm, ["261129_widow_sz_rtk"])
    assert not rec["Widow"]["cut_to_dem"] and rec["Widow"]["shape"] == [160, 160]


def test_a_failed_upload_alerts_but_keeps_the_delivery(tmp_path, monkeypatch, alerts):
    cfg, dsm, qa = _deliver_setup(tmp_path)
    cfg["s3"]["dsm_prefix"] = "avachain/dsm"
    cfg["_path"] = tmp_path / "producer.toml"

    def boom(c, *a, **k):
        raise RuntimeError("aws s3 cp failed (1): AccessDenied")
    monkeypatch.setattr(sp, "_aws", boom)
    assert sp.deliver(cfg, D, "profwidow", dsm, qa) == 0
    assert (tmp_path / "Widow/surveys/261129_Widow_snowHeight.READY").exists()
    g = sp.read_group(cfg, "261129_profwidow")
    assert g["status"] == "delivered" and not g["dsm_upload"]["ok"] and "AccessDenied" in g["dsm_upload"]["error"]
    assert alerts == ["261129_profwidow DSM upload to S3 FAILED"]
    assert not list((tmp_path / "work/deliveries/261129_profwidow/dsm_upload").iterdir())


def test_no_dsm_prefix_uploads_nothing(tmp_path, monkeypatch):
    cfg, dsm, qa = _deliver_setup(tmp_path)
    monkeypatch.setattr(sp, "_aws", lambda *a, **k: pytest.fail("uploaded without [s3] dsm_prefix"))
    assert sp.deliver(cfg, D, "profwidow", dsm, qa) == 0
    assert "dsm_upload" not in sp.read_group(cfg, "261129_profwidow")


def test_upload_dsm_cmd_only_for_a_delivered_group(tmp_path, monkeypatch):
    cfg, dsm, qa = _deliver_setup(tmp_path)
    cfg["s3"]["dsm_prefix"] = "avachain/dsm"
    sent = []
    monkeypatch.setattr(sp, "_aws", lambda c, *a, **k: sent.append(a) or "")
    assert sp.upload_dsm_cmd(cfg, D, "profwidow", None) == 2                # never delivered
    sp.write_group(cfg, "261129_profwidow", {"id": "261129_profwidow", "status": "hold"})
    assert sp.upload_dsm_cmd(cfg, D, "profwidow", None) == 2
    assert not sent
    cfg2 = dict(cfg, s3={k: v for k, v in cfg["s3"].items() if k != "dsm_prefix"})
    assert sp.deliver(cfg2, D, "profwidow", dsm, qa) == 0                   # delivered, no upload
    assert sp.upload_dsm_cmd(cfg, D, "profwidow", None) == 0                # DSM from source/
    assert len([a for a in sent if a[:2] == ("s3", "cp")]) == 2
    assert sp.read_group(cfg, "261129_profwidow")["dsm_upload"]["ok"]


# --------- Val's S3 tips (2026-12-14): COG, no silent overwrite, real dry run ---------

class _FakeS3:
    """_aws stand-in: head-object answers from self.objects, cp stores the sha256 metadata."""
    def __init__(self, objects=None):
        self.objects, self.calls = dict(objects or {}), []

    def __call__(self, cfg, *a, **k):
        self.calls.append(a)
        if a[:2] == ("s3api", "head-object"):
            key = a[a.index("--key") + 1]
            if key not in self.objects:
                raise RuntimeError("aws s3api head-object … failed (254): An error occurred (404) "
                                   "when calling the HeadObject operation: Not Found")
            return json.dumps({"ContentLength": 7, "LastModified": "2026-12-01T21:49:11+00:00",
                               "VersionId": "v1", "Metadata": self.objects[key]})
        if a[:2] == ("s3", "cp") and "--dryrun" not in a:
            meta = dict(kv.split("=", 1) for kv in a[a.index("--metadata") + 1].split(","))
            self.objects[a[3].split("/", 3)[3]] = meta
        return ""

    def cps(self, dryrun=False):
        return [a for a in self.calls if a[:2] == ("s3", "cp") and (("--dryrun" in a) == dryrun)]


def test_uploaded_dsm_is_a_cog_with_every_value(tmp_path):
    _, dsm = _planes(tmp_path)
    info = sp.path_dsm(dsm, tmp_path / "out.tif", strip_rows=33)
    assert info["format"] == "COG" and not list(tmp_path.glob("*.part.tif"))
    with rasterio.open(dsm) as a, rasterio.open(tmp_path / "out.tif") as b:
        assert b.tags(ns="IMAGE_STRUCTURE").get("LAYOUT") == "COG"
        assert b.crs.to_epsg() == 6342 and b.transform == a.transform and b.nodata == a.nodata
        assert np.array_equal(a.read(1), b.read(1))
        assert "ellipsoidal" in b.tags()["VERTICAL_REFERENCE"]


def test_the_same_dsm_is_not_sent_twice(tmp_path, monkeypatch):
    cfg, dsm, _ = _deliver_setup(tmp_path)
    cfg["s3"]["dsm_prefix"] = "avachain/dsm"
    s3 = _FakeS3()
    monkeypatch.setattr(sp, "_aws", s3)
    sp.upload_dsm(cfg, D, "profwidow", dsm, ["261129_professor_sz_rtk"])
    assert len(s3.cps()) == 2
    rec = sp.upload_dsm(cfg, D, "profwidow", dsm, ["261129_professor_sz_rtk"])
    assert len(s3.cps()) == 2 and all(r["already_there"] and "uploaded" not in r for r in rec.values())


def test_a_different_dsm_at_the_key_is_refused_unless_overwrite(tmp_path, monkeypatch, alerts):
    cfg, dsm, qa = _deliver_setup(tmp_path)
    cfg["s3"]["dsm_prefix"] = "avachain/dsm"
    cfg["_path"] = tmp_path / "producer.toml"
    s3 = _FakeS3({"avachain/dsm/widow/261129_widow_sz_odm_dsm.tiff": {"sha256": "0" * 64}})
    monkeypatch.setattr(sp, "_aws", s3)
    assert sp.deliver(cfg, D, "profwidow", dsm, qa) == 0             # the survey is still delivered
    g = sp.read_group(cfg, "261129_profwidow")
    assert not g["dsm_upload"]["ok"] and "already exists with other content" in g["dsm_upload"]["error"]
    assert alerts == ["261129_profwidow DSM upload to S3 FAILED"]
    assert not any("widow/" in a[3] for a in s3.cps())
    assert not list((tmp_path / "work/deliveries/261129_profwidow/dsm_upload").iterdir())
    assert sp.upload_dsm_cmd(cfg, D, "profwidow", None, dry_run=True) == 1    # the dry run sees it too
    assert sp.upload_dsm_cmd(cfg, D, "profwidow", None, overwrite=True) == 0
    w = sp.read_group(cfg, "261129_profwidow")["dsm_upload"]["paths"]["Widow"]
    assert w["replaced"]["sha256"] == "0" * 64 and w["replaced"]["version_id"] == "v1"


def test_dry_run_checks_the_key_and_asks_aws_for_a_dryrun_only(tmp_path, monkeypatch):
    cfg, dsm, _ = _deliver_setup(tmp_path)
    cfg["s3"]["dsm_prefix"] = "avachain/dsm"
    s3 = _FakeS3()
    monkeypatch.setattr(sp, "_aws", s3)
    rec = sp.upload_dsm(cfg, D, "profwidow", dsm, ["261129_professor_sz_rtk"], dry_run=True)
    assert not s3.cps() and len(s3.cps(dryrun=True)) == 2 and not s3.objects
    assert all("uploaded" not in r for r in rec.values())
    assert not list((tmp_path / "work/deliveries/261129_profwidow/dsm_upload").iterdir())


def test_a_head_error_other_than_404_is_not_read_as_absent(tmp_path, monkeypatch):
    cfg = {"s3": {"bucket": "b", "region": "us-west-2"}}

    def denied(c, *a, **k):
        raise RuntimeError("aws s3api head-object … failed (254): An error occurred (403) Forbidden")
    monkeypatch.setattr(sp, "_aws", denied)
    with pytest.raises(RuntimeError, match="403"):
        sp.s3_head(cfg, "avachain/dsm/x.tiff")


def test_upload_only_the_named_path_with_the_same_cut(tmp_path, monkeypatch):
    """--path Widow: Professor's (held) DSM stays off S3; Widow's file is the
    one a whole-group upload would send (2026-12-14, 261212)."""
    cfg, dsm, qa = _deliver_setup(tmp_path)
    wdem = _raster(tmp_path / "wdem.tif", np.full((200, 60), 3600, "float32"), X0, Y0, 0.5)
    t = cfg["slopes"]["Widow"]["toml"]
    t.write_text(t.read_text().replace(f'dem = "{tmp_path / "dem.tif"}"', f'dem = "{wdem}"'))
    assert sp.deliver(cfg, D, "profwidow", dsm, qa) == 0                   # no dsm_prefix yet
    cfg["s3"]["dsm_prefix"] = "avachain/dsm"
    whole = _FakeS3()
    monkeypatch.setattr(sp, "_aws", whole)
    full = sp.upload_dsm(cfg, D, "profwidow", dsm, ["261129_professor_sz_rtk"])
    s3 = _FakeS3()
    monkeypatch.setattr(sp, "_aws", s3)
    assert sp.upload_dsm_cmd(cfg, D, "profwidow", None, paths=["Widow"]) == 0
    assert [a[3] for a in s3.cps()] == ["s3://b/avachain/dsm/widow/261129_widow_sz_odm_dsm.tiff"]
    rec = sp.read_group(cfg, "261129_profwidow")["dsm_upload"]
    assert set(rec["paths"]) == {"Widow"} and rec["only_paths"] == ["Widow"]
    assert rec["paths"]["Widow"]["sha256"] == full["Widow"]["sha256"] and rec["paths"]["Widow"]["cut_to_dem"]
    assert sp.upload_dsm_cmd(cfg, D, "profwidow", None, paths=["Sisters"]) == 2
    assert len(s3.cps()) == 1
