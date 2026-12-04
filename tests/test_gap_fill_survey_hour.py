"""gap_fill when the station record stops short of the survey hour (2026-12-03).

The 12-03 Sisters survey run failed at Step 2 with KeyError
Timestamp('2026-12-03 18:00:00'): the period's grids are keyed by the
station's hours, and the weather cache ended at 04:00 UTC (the morning's
nightly fetch), because the survey run fetched station data only at Step 2c.

Pinned here:
- a short gap (station dropout, or a survey landing within hours of its
  flight) holds the last grid to the survey hour, so the period's grids still
  end exactly at the survey;
- a long gap fails with the reason, not a KeyError;
- the survey run fetches station data before resample/transport/gap-fill
  (test_generated_scripts).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src" / "avachain"))

import forcing_pipeline as fp                                   # noqa: E402
from config import ProjectConfig                                # noqa: E402

T1 = pd.Timestamp("2026-12-03 18:00")


def _setup(tmp_path, monkeypatch, wx_end):
    p = tmp_path / "slope_config.toml"
    p.write_text('[slope]\nname = "t"\n[paths]\noutput_dir = "%s"\nsurvey_dir = "%s"\n'
                 % (tmp_path / "out", tmp_path / "surveys"))
    cfg = ProjectConfig.from_toml(p)
    cfg.ensure_dirs()
    shape = (4, 5)
    np.save(cfg.resampled_dir / "hs_2026-11-29.npy", np.full(shape, 0.7))
    np.save(cfg.resampled_dir / "hs_2026-12-03.npy", np.full(shape, 0.6))
    pair = "2026-11-29__2026-12-03"
    np.save(cfg.analysis_dir / f"transport_smooth_{pair}.npy", np.zeros(shape))
    idx = pd.date_range("2026-11-29 00:00", wx_end, freq="h")
    wx = pd.DataFrame({"HS": np.linspace(70, 60, len(idx)), "VW": 3.0}, index=idx)
    monkeypatch.setattr(fp, "load_dem", lambda c: (np.zeros(shape), None, None))
    monkeypatch.setattr(fp, "load_transport_meta", lambda c: [
        {"pair_id": pair, "date_a": "2026-11-29", "date_b": "2026-12-03"}])
    monkeypatch.setattr(fp, "load_weather", lambda c: wx)
    monkeypatch.setattr(fp, "plot_gap_fill_validation", lambda m, c: None)
    return cfg, pair


def test_complete_station_record_ends_at_the_survey_hour(tmp_path, monkeypatch):
    cfg, pair = _setup(tmp_path, monkeypatch, "2026-12-04 02:00")
    fp.step_gap_fill(cfg)
    ts = np.load(cfg.grids_dir / f"hourly_{pair}.npz")["timestamps"]
    assert ts[-1] == str(T1)


def test_short_gap_holds_the_last_grid_to_the_survey_hour(tmp_path, monkeypatch, capsys):
    cfg, pair = _setup(tmp_path, monkeypatch, "2026-12-03 16:00")      # 2 h short
    fp.step_gap_fill(cfg)
    out = np.load(cfg.grids_dir / f"hourly_{pair}.npz")
    ts = list(out["timestamps"])
    assert ts[-1] == str(T1)
    assert "2026-12-03 17:00:00" in ts                                   # hourly, no hole
    i16 = ts.index("2026-12-03 16:00:00")
    np.testing.assert_array_equal(out["grids"][-1], out["grids"][i16])   # held, not invented
    assert "held at" in capsys.readouterr().out


def test_long_gap_fails_with_the_reason(tmp_path, monkeypatch):
    cfg, _ = _setup(tmp_path, monkeypatch, "2026-12-03 04:00")          # the 12-03 case: 14 h short
    with pytest.raises(fp.StationGapError, match=r"ends at 2026-12-03 04:00.*14 h before.*aws_ingest"):
        fp.step_gap_fill(cfg)
