"""One CAIC report marks one survey period.

Until 2026-12-29 step_avalanche gave every period each report within +-3 days
of it: one D1 on Sisters (observed 2026-12-19 12:00) made 12-15 -> 12-19,
12-19 -> 12-22 and 12-22 -> 12-26 avalanches, and snow was cut in all three.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from rasterio.crs import CRS
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "avachain"))

import avalanche                                                # noqa: E402
import fetch_avalanche_obs as fo                                # noqa: E402
import forcing_pipeline as fp                                   # noqa: E402
import snowpack_io                                              # noqa: E402
from config import ProjectConfig                                # noqa: E402

DATES = ["2026-12-15", "2026-12-19", "2026-12-22", "2026-12-26"]
PAIRS = [f"{a}__{b}" for a, b in zip(DATES, DATES[1:])]


def _labels(tmp_path, monkeypatch, observed_at, known=None, field="label"):
    toml = tmp_path / "slope_config.toml"
    toml.write_text('[slope]\nname = "s"\n[paths]\n'
                    f'project_dir = "{tmp_path}"\noutput_dir = "out"\n'
                    'boundary_kml = "none.kml"\navalanche_events = "ev.json"\n')
    cfg = ProjectConfig.from_toml(toml)
    cfg.ensure_dirs()
    if known:
        cfg.avalanche_events_path.write_text(json.dumps(known))
    cfg.resampled_dir.mkdir(parents=True, exist_ok=True)
    for i, d in enumerate(DATES):              # a corner loses snow every period
        hs = np.full((10, 10), 2.0)
        hs[:3, :3] -= 0.5 * i
        np.save(cfg.resampled_dir / f"hs_{d}.npy", hs)
    meta = [{"pair_id": p, "date_a": p[:10], "date_b": p[12:], "stn_dhs": 0.0}
            for p in PAIRS]
    dem = (np.zeros((10, 10)), from_origin(424000, 4389000, 1, 1), CRS.from_epsg(6342))
    monkeypatch.delenv("AVACHAIN_AS_OF", raising=False)
    monkeypatch.setattr(fp, "load_dem", lambda c: dem)
    monkeypatch.setattr(fp, "load_transport_meta", lambda c: meta)
    monkeypatch.setattr(fp, "plot_avalanche_results", lambda *a, **k: None)
    monkeypatch.setattr(fp, "_mask_to_geojson_wgs84", lambda *a, **k: None)
    monkeypatch.setattr(snowpack_io, "kml_to_mask", lambda *a, **k: np.ones((10, 10), bool))
    monkeypatch.setattr(avalanche, "delineate_crown", lambda *a, **k: [])
    monkeypatch.setattr(fo, "fetch_observations",
                        lambda a, b: [{"id": str(i), "observed_at": t}
                                      for i, t in enumerate(observed_at)])
    fp.step_avalanche(cfg)
    ev = json.loads(cfg.avalanche_events_path.read_text())
    return {e["period"]: e[field] for e in ev}


@pytest.mark.parametrize("when, hit", [
    ("2026-12-19T12:00:00.000Z", 0),    # flight day, before the 18 UTC flight
    ("2026-12-19T20:00:00.000Z", 1),    # flight day, after it
    ("2026-12-24T09:00:00.000Z", 2),
])
def test_one_report_marks_one_period(tmp_path, monkeypatch, when, hit):
    got = _labels(tmp_path, monkeypatch, [when])
    assert got == {p: ("avalanche" if i == hit else "wind_scour")
                   for i, p in enumerate(PAIRS)}


def test_a_report_outside_every_period_marks_none(tmp_path, monkeypatch):
    got = _labels(tmp_path, monkeypatch,
                  ["2026-12-13T12:00:00Z", "2026-12-28T12:00:00Z"])
    assert set(got.values()) == {"wind_scour"}


def test_a_hand_entered_event_holds_without_a_report(tmp_path, monkeypatch):
    """Highway mitigation is not in the CAIC feed: it is entered by hand."""
    got = _labels(tmp_path, monkeypatch, [],
                  known=[{"period": PAIRS[1], "label": "avalanche",
                          "timestamp": "2026-12-22T12:00:00Z"}])
    assert got == {PAIRS[0]: "wind_scour", PAIRS[1]: "avalanche", PAIRS[2]: "wind_scour"}


def test_a_reported_avalanche_takes_the_report_date(tmp_path, monkeypatch):
    got = _labels(tmp_path, monkeypatch, ["2026-12-23T19:00:00Z"], field="timestamp")
    assert got[PAIRS[2]] == "2026-12-23T18:00:00Z"       # mid-period is 12-24T12
    assert got[PAIRS[0]] == "2026-12-17T12:00:00Z"       # no report: as before


def _rep(t, d=None):
    return {"date_parsed": pd.Timestamp(t).to_pydatetime(), "d_size": d}


@pytest.mark.parametrize("when, want", [
    ("2026-12-16T19:00", "2026-12-16T18:00"),
    ("2026-12-12T19:00", "2026-12-13T00:00"),            # just after the first flight
    ("2026-12-19T17:00", "2026-12-19T12:00"),            # just before the second
])
def test_report_time_sits_on_the_grid_inside_the_period(when, want):
    t0, t1 = pd.Timestamp("2026-12-12T18:00"), pd.Timestamp("2026-12-19T18:00")
    assert fp.report_time([_rep(when)], t0, t1) == pd.Timestamp(want)


def test_the_largest_report_dates_the_period():
    t0, t1 = pd.Timestamp("2026-12-12T18:00"), pd.Timestamp("2026-12-19T18:00")
    r = [_rep("2026-12-14T06:00", "D1"), _rep("2026-12-16T06:00", "D2"), _rep("2026-12-17T06:00", "D2")]
    assert fp.report_time(r, t0, t1) == pd.Timestamp("2026-12-16T06:00")
    assert fp.report_time([], t0, t1) is None
