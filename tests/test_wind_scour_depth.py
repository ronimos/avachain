"""Wind scour: when it happened and how much it took.

The first widespread wind-scour period (Little Professor, 2026-12-19 to
12-26) was dated to mid-period, two days before its storm. The snow of that
storm then made the window "contaminated", and the reinit removed the slab
thickness or 80 % of HS (median 1.50 m on 4969 clusters) where the surveys
showed a median 0.22 m loss.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "avachain"))

import forcing_pipeline as fp
import reinitialize_snowpack as rs

T0, T1 = pd.Timestamp("2026-12-19T18:00"), pd.Timestamp("2026-12-26T18:00")


def _wx(storms, base=5.0):
    """Hourly VW over the period; storms = [(start, end, m/s)], end excluded."""
    t = pd.date_range(T0, T1, freq="h")
    vw = pd.Series(base, index=t)
    for a, b, v in storms:
        vw.loc[pd.Timestamp(a):pd.Timestamp(b) - pd.Timedelta(hours=1)] = v
    return pd.DataFrame({"VW": vw})


class TestScourTime:
    def test_end_of_the_strongest_storm(self):
        wx = _wx([("2026-12-21T12:00", "2026-12-22T00:00", 16),
                  ("2026-12-24T00:00", "2026-12-24T18:00", 22)])
        assert fp.wind_scour_time(wx, T0, T1) == pd.Timestamp("2026-12-24T18:00")

    def test_calm_period_has_no_storm(self):
        assert fp.wind_scour_time(_wx([]), T0, T1) is None

    def test_before_the_survey_and_on_the_profile_grid(self):
        # Blowing at the flight: a restart is still needed before the survey.
        t = fp.wind_scour_time(_wx([("2026-12-26T00:00", "2026-12-26T18:00", 20)]), T0, T1)
        assert T0 < t < T1
        assert t.hour % 6 == 0

    def test_missing_wind_is_no_wind(self):
        wx = _wx([("2026-12-24T00:00", "2026-12-24T18:00", 22)])
        wx.loc["2026-12-20", "VW"] = np.nan
        assert fp.wind_scour_time(wx, T0, T1) == pd.Timestamp("2026-12-24T18:00")


def test_target_takes_off_only_a_station_gain():
    assert rs.survey_cut_target(1.5, 0.2) == pytest.approx(1.3)
    assert rs.survey_cut_target(1.5, -0.2) == 1.5
    assert rs.survey_cut_target(1.5, float("nan")) == 1.5
    assert rs.survey_cut_target(0.1, 0.2) == 0.0


# --- run_reinit on a two-cluster slope --------------------------------------

EVENT = "2026-12-24T18:00:00"
SNO = """SMET 1.1 ASCII
[HEADER]
station_id       = {name}
ProfileDate      = {event}
HS_Last          = 2.000000
SlopeAngle       = 0.00
nSoilLayerData   = 0
nSnowLayerData   = 8
fields           = timestamp Layer_Thick  T  Vol_Frac_I  Vol_Frac_W  Vol_Frac_V  Vol_Frac_S Rho_S Conduc_S HeatCapac_S  rg  rb  dd  sp  mk mass_hoar ne CDot metamo
[DATA]
"""
ROW = "2026-12-0{i}T00:00:00 0.250000 265.0 0.3 0.0 0.7 0.0 0.0 0.0 0.0 0.5 0.3 0.0 0.5 0 0.0 1 0.0 0.0\n"


@pytest.fixture
def slope(tmp_path, monkeypatch):
    import rasterio
    from rasterio.transform import from_origin
    for d in ("sno", "smet", "analysis", "res"):
        (tmp_path / d).mkdir()
    dem = np.full((4, 8), 3700, np.float32)
    with rasterio.open(tmp_path / "dem.tif", "w", driver="GTiff", height=4, width=8,
                       count=1, dtype="float32", crs="EPSG:6342",
                       transform=from_origin(424000, 4389000, 1, 1)) as d:
        d.write(dem, 1)
    cmap = np.ones((4, 8), int)
    cmap[:, 4:] = 2
    np.save(tmp_path / "analysis" / "cluster_map.npy", cmap)
    hs = np.full((4, 8), 1.6)
    hs[:, 4:] = np.nan                                   # cluster 2: no survey
    np.save(tmp_path / "res" / "hs_2026-12-26.npy", hs)
    for c in (1, 2):
        n = f"cluster_{c:04d}"
        (tmp_path / "sno" / f"{n}_{n}.sno").write_text(
            SNO.format(name=n, event=EVENT) + "".join(ROW.format(i=i + 1) for i in range(8)))
    # The station gains 20 cm between the event and the flight.
    wx = pd.DataFrame({"HS": [50.0, 70.0]},
                      index=pd.to_datetime([EVENT, "2026-12-26T18:00:00"]))
    monkeypatch.setattr("pipeline_io.load_weather", lambda cfg: wx)
    monkeypatch.setattr("snowpack_analysis.geojson_to_mask",
                        lambda *a: np.ones((4, 8), bool))
    return SimpleNamespace(
        pro_dir=tmp_path / "sno", smet_dir=tmp_path / "smet",
        analysis_dir=tmp_path / "analysis", resampled_dir=tmp_path / "res",
        dem_1m_path=tmp_path / "dem.tif", flight_hour_utc=18,
        cluster_map_path=tmp_path / "analysis" / "cluster_map.npy")


def _run(cfg, label):
    (cfg.analysis_dir / "avalanche_events.json").write_text(
        json.dumps({"2026-12-19__2026-12-26": {"label": label}}))
    r = rs.run_reinit(cfg, date_before="2026-12-19", date_after="2026-12-26",
                      event_date="2026-12-24", event_time="18:00:00",
                      snapshot_date="2026-12-24", release_geojson="x")
    return {s["cid"]: s for s in r["stats"]}


@pytest.mark.parametrize("label", ["wind_scour", "avalanche"])
def test_a_cut_goes_to_the_survey_less_new_snow(slope, label):
    s = _run(slope, label)
    assert set(s) == {1}                                 # 2 has no survey: untouched
    assert s[1]["scour_source"] == "survey_HS"
    assert s[1]["hs_after_m"] == pytest.approx(1.4)      # 1.6 surveyed - 0.2 new


def test_no_label_in_a_contaminated_window_unchanged(slope):
    s = _run(slope, None)
    assert {k: v["scour_source"] for k, v in s.items()} == {1: "HS×0.80", 2: "HS×0.80"}


@pytest.mark.parametrize("label", ["wind_scour", "avalanche"])
def test_no_survey_grid_cuts_nothing(slope, label):
    (slope.resampled_dir / "hs_2026-12-26.npy").unlink()
    assert _run(slope, label) == {}


@pytest.mark.parametrize("earlier_run", [False, True])
def test_a_reinit_that_cuts_nothing_still_writes_its_stats(slope, earlier_run):
    """Professor 2026-12-12 on a copy (2026-12-31): the survey was left out, no
    cluster had a survey HS, nothing was cut and no stats were written, so the
    survey cycle stopped with FileNotFoundError in check_scour_held. The empty
    list also replaces stats an earlier run left for the same date."""
    import snowpack_cycle as sc
    stats = slope.analysis_dir / "reinit_stats_2026-12-24.json"
    if earlier_run:
        stats.write_text(json.dumps([{"cid": 1, "hs_after_m": 0.5}]))
    (slope.resampled_dir / "hs_2026-12-26.npy").unlink()
    assert _run(slope, "wind_scour") == {}
    ev = sc.Event(pd.Timestamp(EVENT), "2026-12-19__2026-12-26", None)
    assert sc.check_scour_held(slope, ev) == {"clusters": 0, "max_deposition_m": 0.0}
    assert sc._scoured_cids(slope, [ev]) == set()


def test_a_reinit_that_never_ran_is_still_an_error(slope):
    import snowpack_cycle as sc
    ev = sc.Event(pd.Timestamp(EVENT), "2026-12-19__2026-12-26", None)
    with pytest.raises(FileNotFoundError):
        sc.check_scour_held(slope, ev)
