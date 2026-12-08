"""
tests/test_survey_check.py — the survey vertical-frame check (survey_check.py).

Snow height is snow DSM − ground DEM. The DEM series is NAD83(2011)
ellipsoidal; at Little Professor GEOID18 N = −12.42 m, so a survey with a
geoid applied reads ~12.4 m of snow everywhere, and nothing downstream would
stop it. These pin the verdicts on synthetic surveys and that the operational
script stops a FAIL at Step 0, marked FAILED, before any state changes.
"""
from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src" / "avachain"))

import survey_check as sc                       # noqa: E402
import survey_markers as sm                     # noqa: E402

X0, Y0, RES, N = 424500.0, 4389200.0, 0.5, 200   # 100 x 100 m at 0.5 m, EPSG:6342
D1 = dt.date(2026, 11, 20)


def _kml(path: Path, x0, y0, x1, y1) -> Path:
    t = Transformer.from_crs("EPSG:6342", "EPSG:4326", always_xy=True)
    pts = [t.transform(x, y) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0))]
    coords = " ".join(f"{lon},{lat},0" for lon, lat in pts)
    path.write_text('<?xml version="1.0"?><kml xmlns="http://www.opengis.net/kml/2.2">'
                    f"<Placemark><Polygon><outerBoundaryIs><LinearRing><coordinates>{coords}"
                    "</coordinates></LinearRing></outerBoundaryIs></Polygon></Placemark></kml>")
    return path


def _hs(dz: float = 0.0, seed: int = 0) -> np.ndarray:
    """A plausible survey: a quarter of the slope scoured near bare, the rest
    0.5-2 m, like 2025-26 (p10 -0.57..+0.68 m)."""
    rng = np.random.default_rng(seed)
    hs = rng.uniform(0.5, 2.0, (N, N))
    hs[: N // 4] = rng.normal(0.0, 0.15, (N // 4, N))
    return (hs + dz).astype("float32")


def _survey(path: Path, hs: np.ndarray, nodata=-9999.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=hs.shape[0], width=hs.shape[1],
                       count=1, dtype="float32", crs="EPSG:6342", nodata=nodata,
                       transform=from_origin(X0, Y0, RES, RES)) as d:
        d.write(np.where(np.isnan(hs), nodata, hs).astype("float32"), 1)
    return path


@pytest.fixture
def boundary(tmp_path):
    return _kml(tmp_path / "boundary.kml", X0 + 10, Y0 - 10, X0 + 90, Y0 - 90)


@pytest.mark.parametrize("dz, verdict", [
    (0.0, "PASS"),
    (sc.GEOID_N_M * -1, "FAIL"),     # geoid applied to the snow DSM only
    (sc.GEOID_N_M, "FAIL"),          # geoid applied to the ground only
    (2.0, "WARN"),                   # no near-bare ground
])
def test_verdicts(tmp_path, boundary, dz, verdict):
    st = sc.survey_stats(_survey(tmp_path / "s.tif", _hs(dz)), boundary)
    assert st["cover"] == pytest.approx(1.0)
    v, msgs = sc.judge(st)
    assert v == verdict, st
    if verdict == "FAIL":
        assert "vertical frames" in msgs[0]


def test_negative_tail_does_not_trip(tmp_path, boundary):
    # Last season's rasters have minima of -11 to -18 m (edges, trees); a few
    # such cells must not look like a frame mix.
    hs = _hs()
    hs[100:104, 50:150] = -15.0          # 2 % of the slope
    st = sc.survey_stats(_survey(tmp_path / "s.tif", hs), boundary)
    assert sc.judge(st)[0] == "PASS"


def test_survey_missing_most_of_the_slope_fails(tmp_path, boundary):
    hs = _hs()
    hs[:, : int(N * 0.6)] = np.nan
    st = sc.survey_stats(_survey(tmp_path / "s.tif", hs), boundary)
    v, msgs = sc.judge(st)
    assert v == "FAIL" and "covers" in msgs[0]


def test_cli_exit_codes(tmp_path, boundary):
    toml = _toml(tmp_path, boundary)
    for dz, rc in ((0.0, 0), (2.0, 3), (12.42, 1)):
        s = _survey(tmp_path / f"s{dz}.tif", _hs(dz))
        assert sc.main(["--toml", str(toml), "--survey", str(s)]) == rc


def _toml(tmp_path: Path, boundary: Path) -> Path:
    p = tmp_path / "slope_config.toml"
    p.write_text(f'[slope]\nname = "Professor_PTC"\n\n'
                 f'[paths]\nproject_dir = "{tmp_path}"\nsurvey_dir = "surveys"\n'
                 f'output_dir = "out"\nslope_dir = "work"\nboundary_kml = "{boundary}"\n\n'
                 f'[surveys]\nmarkers = true\n')
    return p


class TestOperationalStep0:
    """The rendered run_<slope>.sh: claim, then Step 0 as rendered, then a
    stand-in for Step 1 that leaves a trace if reached."""

    def _script(self, tmp_path, boundary) -> Path:
        import importlib.util
        spec = importlib.util.spec_from_file_location("install_mod_check", REPO / "install.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with open(REPO / "slopes" / "little_prof" / "slope_config.toml", "rb") as fh:
            sh = mod._render_run_operational(tomllib.load(fh))
        head = sh[:sh.index("exec > >(tee")]
        step0 = sh[sh.index("# Step 0:"):sh.index("# Step 0b:")]     # Step 0b fetches station data
        head = head.replace('PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"',
                            f'PROJECT_DIR="{REPO}"')
        head = "\n".join(f"TOML={_toml(tmp_path, boundary)}" if l.startswith("TOML=") else l
                         for l in head.splitlines())
        tail = ('SURVEY_DATE=$CLAIMED\nALERT="echo ALERT-SENT"\n' + step0
                + f'touch {tmp_path}/step1_reached\n')
        p = tmp_path / "run.sh"
        p.write_text(head + "\n" + tail)
        return p

    def _deliver(self, tmp_path, dz):
        tif = _survey(tmp_path / "surveys" / f"{D1:%y%m%d}_Professor_PTC_snowHeight.tif",
                      _hs(dz))
        sm.marker_path(tif, "READY").write_text("")
        return tif

    def _run(self, script):
        return subprocess.run(["bash", str(script)], capture_output=True, text=True)

    def test_frame_mix_fails_at_step0_before_any_state_change(self, tmp_path, boundary):
        tif = self._deliver(tmp_path, 12.42)
        r = self._run(self._script(tmp_path, boundary))
        assert r.returncode == 1, r.stdout + r.stderr
        assert not (tmp_path / "step1_reached").exists()
        assert sm.state_of(tif) == "FAILED"
        rec = json.loads(sm.marker_path(tif, "FAILED").read_text())
        assert rec["failed_step"] == "Step 0: Survey check"

    def test_warn_alerts_and_continues(self, tmp_path, boundary):
        tif = self._deliver(tmp_path, 2.0)
        r = self._run(self._script(tmp_path, boundary))
        assert r.returncode == 0, r.stdout + r.stderr
        assert "ALERT-SENT" in r.stdout and (tmp_path / "step1_reached").exists()
        assert sm.state_of(tif) == "DONE"

    def test_change_fail_stops_at_step0_and_mails_the_report(self, tmp_path, boundary):
        prev = _survey(tmp_path / "surveys" / f"{D0:%y%m%d}_Professor_PTC_snowHeight.tif", _hs())
        sm.marker_path(prev, "DONE").write_text("{}")
        tif = self._deliver_hs(tmp_path, _broken(0.7, 5.0))
        r = self._run(self._script(tmp_path, boundary))
        assert r.returncode == 1, r.stdout + r.stderr
        assert not (tmp_path / "step1_reached").exists()
        assert sm.state_of(tif) == "FAILED"
        assert "ALERT-SENT --subject survey 2026-11-20 NOT PROCESSED: survey check FAILED" in r.stdout
        assert "does not match the weather" in r.stdout and ".ACCEPT" in r.stdout

    def _deliver_hs(self, tmp_path, hs):
        tif = _survey(tmp_path / "surveys" / f"{D1:%y%m%d}_Professor_PTC_snowHeight.tif", hs)
        sm.marker_path(tif, "READY").write_text("")
        return tif

    def test_good_survey_passes_quietly(self, tmp_path, boundary):
        tif = self._deliver(tmp_path, 0.0)
        r = self._run(self._script(tmp_path, boundary))
        assert r.returncode == 0, r.stdout + r.stderr
        assert "ALERT-SENT" not in r.stdout and (tmp_path / "step1_reached").exists()
        assert sm.state_of(tif) == "DONE"
        rep = json.loads(next((tmp_path / "out").rglob(f"survey_check_{D1}.json")).read_text())
        assert rep["verdict"] == "PASS"


# ---------------------------------------------------------------------------
# Change since the previous survey (Ron, 2026-12-08). 12-07 Widow was a failed
# ODM reconstruction: p10 +1.85 m only warned, and +4.6 m of median change
# (68 % of 10 m blocks > 3 m off a station change of -0.01 m) reached SNOWPACK.

import pandas as pd                             # noqa: E402

D0 = dt.date(2026, 11, 12)


def _wx(dhs_cm: float = 0.0, until=None) -> pd.Series:
    """Hourly station HS (cm), stepping by dhs_cm between the two flights."""
    t = pd.date_range("2026-11-01", until or "2026-11-25", freq="h")
    hs = pd.Series(50.0, index=t)
    hs[t > pd.Timestamp(D0) + pd.Timedelta(hours=20)] = 50.0 + dhs_cm
    return hs


def _pair_setup(tmp_path, boundary, new_hs, prev_hs=None):
    """A previous DONE survey (D0) and a new one (D1) in the TOML's survey_dir."""
    toml = _toml(tmp_path, boundary)
    prev = _survey(tmp_path / "surveys" / f"{D0:%y%m%d}_Professor_PTC_snowHeight.tif",
                   _hs() if prev_hs is None else prev_hs)
    sm.marker_path(prev, "DONE").write_text("{}")
    new = _survey(tmp_path / "surveys" / f"{D1:%y%m%d}_Professor_PTC_snowHeight.tif", new_hs)
    from config import ProjectConfig
    return ProjectConfig.from_toml(toml), new


def _broken(frac: float, dz: float, seed=1) -> np.ndarray:
    """The previous survey with a patchy +dz over `frac` of the rows: a failed
    reconstruction leaves blobs of surface metres off, not a uniform shift."""
    hs = _hs()
    hs[N - int(N * frac):] += dz
    return hs


class TestChangeSincePrevious:
    def test_failed_reconstruction_fails(self, tmp_path, boundary):
        cfg, new = _pair_setup(tmp_path, boundary, _broken(0.7, 5.0))
        st = sc.check(cfg, new, D1, wx_hs_cm=_wx(-1.0))
        assert st["verdict"] == "FAIL", st
        assert "does not match the weather" in st["messages"][-1]
        assert st["pair"]["blocks_off_frac"] > sc.PAIR_FAIL_FRAC

    def test_failed_reconstruction_with_bare_patches_still_fails(self, tmp_path, boundary):
        # p10 stays near 0 (the level check passes): only the change check sees it
        cfg, new = _pair_setup(tmp_path, boundary, _broken(0.5, 8.0))
        st = sc.survey_stats(new, boundary)
        assert sc.judge(st)[0] == "PASS"
        assert sc.check(cfg, new, D1, wx_hs_cm=_wx(0.0))["verdict"] == "FAIL"

    def test_storm_the_station_saw_passes(self, tmp_path, boundary):
        # +1.2 m everywhere, and the station measured +1.2 m: weather, not error
        cfg, new = _pair_setup(tmp_path, boundary, _hs() + 1.2)
        st = sc.check(cfg, new, D1, wx_hs_cm=_wx(120.0))
        assert st["verdict"] == "PASS", st
        assert st["pair"]["median_vs_station_m"] == pytest.approx(0.0, abs=0.1)

    def test_same_storm_without_station_warns_not_fails(self, tmp_path, boundary):
        cfg, new = _pair_setup(tmp_path, boundary, _hs() + 2.0)
        st = sc.check(cfg, new, D1, wx_hs_cm=_wx(0.0, until="2026-11-15"))   # record ends early
        assert st["pair"]["station_dhs_m"] is None
        assert st["verdict"] == "WARN", st

    def test_wind_loading_like_2025_26_passes(self, tmp_path, boundary):
        # 17 % of blocks > 3 m off (2025-12-31 -> 2026-01-06, the worst real pair)
        cfg, new = _pair_setup(tmp_path, boundary, _broken(0.17, 3.6))
        assert sc.check(cfg, new, D1, wx_hs_cm=_wx(0.0))["verdict"] == "PASS"

    def test_accept_file_turns_change_fail_into_warn(self, tmp_path, boundary):
        cfg, new = _pair_setup(tmp_path, boundary, _broken(0.7, 5.0))
        reason = sc.accept_reason(new.parent, new.name)
        assert reason is None
        new.with_suffix(".ACCEPT").write_text("large avalanche, Ron")
        st = sc.check(cfg, new, D1, wx_hs_cm=_wx(0.0),
                      accept=sc.accept_reason(new.parent, new.name))
        assert st["verdict"] == "WARN" and "accepted: large avalanche" in st["messages"][-1]

    def test_accept_never_overrides_a_frame_fail(self, tmp_path, boundary):
        cfg, new = _pair_setup(tmp_path, boundary, _hs(12.42))
        st = sc.check(cfg, new, D1, wx_hs_cm=_wx(0.0), accept="anything")
        assert st["verdict"] == "FAIL" and "vertical frames" in st["messages"][0]

    def test_first_survey_of_the_season_is_not_paired(self, tmp_path, boundary):
        toml = _toml(tmp_path, boundary)
        new = _survey(tmp_path / "surveys" / f"{D1:%y%m%d}_Professor_PTC_snowHeight.tif", _hs())
        from config import ProjectConfig
        st = sc.check(ProjectConfig.from_toml(toml), new, D1, wx_hs_cm=_wx(0.0))
        assert st["verdict"] == "PASS" and "skipped" in st["pair"]

    def test_failed_previous_survey_is_not_the_reference(self, tmp_path, boundary):
        # a held (FAILED) survey between the two must not be what we compare with
        cfg, new = _pair_setup(tmp_path, boundary, _hs())
        bad = _survey(tmp_path / "surveys" / "261115_Professor_PTC_snowHeight.tif", _hs(9.0))
        sm.marker_path(bad, "FAILED").write_text("{}")
        st = sc.check(cfg, new, D1, wx_hs_cm=_wx(0.0))
        assert st["pair"]["previous_date"] == D0.isoformat() and st["verdict"] == "PASS"

    def test_report_text_says_what_and_what_to_do(self, tmp_path, boundary):
        cfg, new = _pair_setup(tmp_path, boundary, _broken(0.7, 5.0))
        st = sc.check(cfg, new, D1, wx_hs_cm=_wx(0.0))
        ready = {"flights": {"f1": {}}, "dsm": "/x/dsm.tif",
                 "qa": {"status": "hold", "failed_checks": ["negative_fraction"],
                        "alignment": {"images_submitted": 154, "images_reconstructed": 154},
                        "final_dsm": "/x/odm/odm_dem/dsm.tif"}}
        t = sc.report_text(st, "Widow", D1, ready)
        for want in ("NOT PROCESSED", "station HS change", "blocks more than 3 m",
                     "negative_fraction", "odm_orthophoto.tif", ".ACCEPT", ".READY"):
            assert want in t, (want, t)
