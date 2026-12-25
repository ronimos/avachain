"""Station outages filled from WRF and a SNOTEL (station_fill; Ron, 2026-12-16).

12-15 22 UTC: both A-Basin stations went silent. Sisters (shortwave from
A-Basin only) wrote ISWR = -999 and SNOWPACK stopped in every cluster;
Professor_PTC and Widow got no rows at all."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "avachain"))

import aws_ingest  # noqa: E402
import smet_append  # noqa: E402
import station_fill as sf  # noqa: E402
from smet_writer import StationConfig, convert_caic_frame, station_config_from_cfg  # noqa: E402
from test_aws_ingest_live import SUMMIT_COLS, BASE_COLS, _cfg, _csv_frame, _raw  # noqa: E402

import sqlalchemy as sa

ST = StationConfig("TOP", "Top", 39.64, -105.87, 3798.0)
TIMES = pd.date_range("2026-01-10 01:00", "2026-01-16 00:00", freq="h")
T0 = pd.Timestamp("2026-01-13 22:00")                # last hour before the outage
TABLE = {"temp": "obsWX", "dewp": "obsWX", "rh": "obsWX", "wspd": "obsWX", "wdir": "obsWX",
         "gust": "obsWX", "swin": "obsSolar", "depth": "obsSnow", "pcpac": "obsHydro"}


def _db(silent: dict, snotel=None):
    """SQLite CAIC database; silent = {station: first missing hour}."""
    raw = _raw(TIMES)
    if snotel is not None:
        raw["SNO"] = pd.DataFrame({"depth": snotel.to_numpy(float)}, index=snotel.index)
    eng = sa.create_engine("sqlite://")
    for t in ("obsWX", "obsSolar", "obsSnow", "obsHydro", "obsBattery"):
        rows = []
        for sid, df in raw.items():
            sub = df[[c for c in df.columns if TABLE.get(c) == t]].copy()
            if sid in silent:
                sub = sub[sub.index < silent[sid]]
            sub.insert(0, "staname", sid)
            rows.append(sub)
        out = pd.concat(rows).reset_index(names="time")
        out["time"] = out["time"].dt.strftime("%Y-%m-%d %H:%M:%S")
        out.to_sql(t, eng, index=False)
    return eng, raw


def _wrf(path: Path, ta=-12.0, end="2026-01-18 00:00"):
    """6-hourly WRF file: slope-projected ISWR is wrong on purpose."""
    t = pd.date_range("2026-01-05", end, freq="6h")
    rows = ["SMET 1.1 ASCII", "[HEADER]", "station_id = w", "altitude = 3535", "nodata = -999",
            "fields = timestamp TA RH VW DW ISWR ISWR_h", "[DATA]"]
    cz = sf.cos_zenith(t, 39.64, -105.87)
    for ts, c in zip(t, cz):
        rows.append(f"{ts:%Y-%m-%dT%H:%M} {ta} 80 5 {350 if ts.hour % 12 else 10} 999 {0.6 * 1361 * c:.2f}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows) + "\n")
    return path


@pytest.fixture
def slope(tmp_path, monkeypatch):
    monkeypatch.delenv("AVACHAIN_AS_OF", raising=False)
    cfg = _cfg()
    cfg.slope_name, cfg.toml_path, cfg.weather_cache_dir = "S", tmp_path / "no.toml", tmp_path / "wx"
    cfg.wrf_smet_file = _wrf(tmp_path / "fcst/2026/zoneA/1111/11112_res.smet")
    cfg.station_fill = {"hs_station": "SNO", "max_hours": 48}
    sent = []
    import alerts
    monkeypatch.setattr(alerts, "send", lambda *a, **k: sent.append(a[1:]) or True)
    cfg.sent = sent
    full = _csv_frame(_raw(TIMES))
    seed = convert_caic_frame(full[full.index <= T0 - pd.Timedelta(hours=30)],
                              station=station_config_from_cfg(cfg, "summit"))
    seed = seed.reset_index().rename(columns={"time": "timestamp"})
    seed["timestamp"] = pd.to_datetime(seed["timestamp"], utc=True)
    aws_ingest._write_cache("TOP", seed, cfg.weather_cache_dir)
    return cfg


def _fetch(cfg, eng, until):
    aws_ingest.fetch_and_cache(cfg, until=pd.Timestamp(until, tz="UTC"), engine=eng)
    df = aws_ingest.load_cache("TOP", cfg.weather_cache_dir).set_index("timestamp")
    return df.tz_localize(None)


def _snotel(levels):
    return pd.Series(levels, index=TIMES, dtype=float)      # tenths of an inch


H = pd.Timedelta(hours=1)
GONE = {"TOP": T0 + H, "LOW": T0 + H}


def test_no_outage_is_identical_with_and_without_the_section(slope):
    eng, _ = _db({})
    with_fill = _fetch(slope, eng, "2026-01-14 05:00")
    seeded = with_fill[with_fill.index <= T0 - 30 * H]
    aws_ingest._write_cache("TOP", seeded.tz_localize("UTC").reset_index(), slope.weather_cache_dir)
    slope.station_fill = {}
    pd.testing.assert_frame_equal(with_fill, _fetch(slope, eng, "2026-01-14 05:00"))
    assert sf.FILL_COL not in with_fill and slope.sent == []


def test_both_stations_silent_fills_weather_and_height(slope):
    sno = _snotel(400.0)
    sno[sno.index > T0 + 2 * H] += 50            # 5 inches of snow during the outage
    eng, _ = _db(GONE, sno)
    df = _fetch(slope, eng, "2026-01-14 20:00")
    gap = df[df.index > T0]
    assert len(gap) == 22 and not gap[["TA", "RH", "VW", "DW", "ISWR", "ILWR", "HS"]].isna().any().any()
    assert np.allclose(gap.TA, -12) and np.allclose(gap.VW, 5)
    # the change, on the A-Basin level: never the SNOTEL's own level
    assert gap.HS.iloc[-1] == pytest.approx(df.HS[T0] + 12.7)
    assert set(gap[sf.FILL_COL]) == {"TA RH VW DW ISWR HS"}
    assert df.loc[:T0, sf.FILL_COL].isna().all()


def test_shortwave_is_horizontal_and_follows_the_sun(slope):
    eng, _ = _db(GONE, _snotel(400.0))
    g = _fetch(slope, eng, "2026-01-14 23:00").loc[T0 + H:]
    want = 0.6 * 1361 * sf.cos_zenith(g.index - pd.Timedelta(minutes=30), 39.64, -105.87)
    assert np.allclose(g.ISWR, want, atol=1.0)
    assert (g.ISWR[g.index.hour == 8] == 0).all() and g.ISWR.max() < 500


def test_only_the_missing_channel_is_filled(slope):
    """Sisters 12-15: the summit reports, the shortwave station does not."""
    slope.stations = [
        {"role": "summit", "sql_id": "TOP", "sql_columns": [c for c in SUMMIT_COLS if c != "swin"]},
        {"role": "base", "sql_id": "LOW", "sql_columns": BASE_COLS},
        {"role": "radiation", "sql_id": "SUN", "sql_columns": ["swin"]}]
    slope.station_fill = {}
    eng, raw = _db({})
    import sql_util
    orig = sql_util.get_weather_from_sql_db

    def get(sid, a, b=None, engine=None):
        if sid != "SUN":
            return orig(sid, a, b, engine=engine)
        d = orig("TOP", a, b, engine=engine)
        return d[d.index <= T0]
    sql_util.get_weather_from_sql_db = get
    try:
        bad = _fetch(slope, eng, "2026-01-14 05:00")
        assert bad.ISWR.loc[T0 + H:].isna().all()           # the failure: -999 rows
        slope.station_fill = {"max_hours": 48}
        df = _fetch(slope, eng, "2026-01-14 05:00")
    finally:
        sql_util.get_weather_from_sql_db = orig
    g = df.loc[T0 + H:]
    assert set(g[sf.FILL_COL]) == {"ISWR"} and g.ISWR.notna().all() and g.ILWR.notna().all()
    for c in ("TA", "RH", "VW", "DW", "HS"):
        pd.testing.assert_series_equal(g[c], bad[c].loc[T0 + H:])


def test_late_transmission_is_held_not_filled(slope):
    eng, _ = _db(GONE, _snotel(400.0))
    df = _fetch(slope, eng, T0 + 3 * H)
    assert df.index.max() == T0 and sf.FILL_COL not in df and slope.sent == []


def test_fill_stops_at_the_cap_and_holds(slope):
    slope.station_fill["max_hours"] = 12
    eng, _ = _db(GONE, _snotel(400.0))
    df = _fetch(slope, eng, "2026-01-14 20:00")
    assert df.index.max() == T0 + 12 * H
    assert "held" in slope.sent[-1][0]
    # and a later fetch does not move past it
    assert _fetch(slope, eng, "2026-01-15 05:00").index.max() == T0 + 12 * H
    assert len(slope.sent) == 1


def test_observations_that_arrive_late_replace_the_fill(slope):
    _fetch(slope, _db(GONE, _snotel(400.0))[0], "2026-01-15 05:00")
    df = _fetch(slope, _db({}, _snotel(400.0))[0], "2026-01-16 00:00")
    assert sf.FILL_COL not in df
    full = convert_caic_frame(_csv_frame(_raw(TIMES)), station=ST)
    assert np.allclose(df.TA.loc[T0 + H:], full.TA.loc[T0 + H:])


def test_unreadable_wrf_keeps_earlier_fill_and_never_writes_nodata(slope):
    eng, _ = _db(GONE, _snotel(400.0))
    a = _fetch(slope, eng, "2026-01-14 05:00")
    Path(slope.wrf_smet_file).unlink()
    b = _fetch(slope, eng, "2026-01-14 10:00")
    pd.testing.assert_frame_equal(a, b)
    assert not b[list(sf.REQUIRED)].isna().any().any()


def test_wrf_that_ends_early_holds_there(slope):
    _wrf(Path(slope.wrf_smet_file), end="2026-01-14 06:00")
    df = _fetch(slope, _db(GONE, _snotel(400.0))[0], "2026-01-14 20:00")
    assert df.index.max() == pd.Timestamp("2026-01-14 06:00")


def test_one_hour_spike_is_no_snowfall(slope):
    sno = _snotel(400.0)
    sno[T0 + 8 * H] += 30                                   # 3 inch bounce
    df = _fetch(slope, _db(GONE, sno)[0], "2026-01-14 20:00")
    assert np.allclose(df.HS.loc[T0:].diff().dropna(), 0)


def test_height_corrects_itself_when_the_station_returns(slope, tmp_path):
    """5 in at the SNOTEL, 2 in at A-Basin: the cluster ends on A-Basin's 2."""
    sno = _snotel(400.0)
    sno[sno.index > T0 + 2 * H] += 50
    eng, raw = _db(GONE, sno)
    filled = _fetch(slope, eng, "2026-01-14 12:00").HS.loc[T0:]
    back = filled.iloc[0] + 5.08
    s = pd.concat([filled, pd.Series([back], index=[filled.index[-1] + H])])
    out = smet_append._propagate_hs_station_only(float(filled.iloc[0]), s)
    assert out.iloc[-2] == pytest.approx(filled.iloc[0] + 12.7)
    assert out.iloc[-1] == pytest.approx(back)


def test_alert_once_per_outage(slope):
    eng, _ = _db(GONE, _snotel(400.0))
    for t in ("2026-01-14 05:00", "2026-01-14 10:00"):
        _fetch(slope, eng, t)
    assert len(slope.sent) == 1 and "WRF and SNO" in slope.sent[0][0]


def test_report_caveat_names_the_sources_and_expires(slope):
    assert sf.report_caveat(slope) is None
    _fetch(slope, _db(GONE, _snotel(400.0))[0], "2026-01-14 05:00")
    c = sf.report_caveat(slope, now=pd.Timestamp("2026-01-14 06:00"))
    assert "7 hours" in c and "WRF" in c and "SNO SNOTEL" in c
    assert sf.report_caveat(slope, now=pd.Timestamp("2026-01-25")) is None


def test_shared_cell_is_the_same_file_for_two_slopes(tmp_path):
    for n in ("3333/33331", "3333/33332", "4444/44443"):
        _wrf(tmp_path / f"fcst/2026/zoneA/{n}_res.smet")
    s = {"wrf_zone": "zoneA", "wrf_grid_id": "3333"}
    own = tmp_path / "fcst/2026/zoneA"
    got = {sf.wrf_path(SimpleNamespace(wrf_smet_file=own / f), s)
           for f in ("3333/33332_res.smet", "4444/44443_res.smet")}
    assert got == {own / "3333/33331_res.smet"}


def test_live_slopes_sharing_a_station_share_the_fill():
    import tomllib
    root = Path(__file__).resolve().parents[1] / "slopes"
    p, w = (tomllib.loads((root / s / "slope_config.toml").read_text())["station_fill"]
            for s in ("Professor_PTC", "Widow"))
    assert p == w and p["hs_station"] == "GZPC2"


def test_bad_values_are_missing_on_every_fetch():
    # Ron, 2026-12-25: CAABM HS 0.0 at 12-17T18, between 50.0 and 52.3 cm. A
    # refetch (refetch_since) or a season re-ingest must not bring it back.
    idx = pd.date_range("2026-12-17 16:00", periods=4, freq="h", name="time")
    new = pd.DataFrame({"HS": [50.0, 50.0, 0.0, 52.3], "TA": [-9.0] * 4}, index=idx)
    out = sf.drop_bad(new, {"bad_values": ["HS 2026-12-17T18:00"]})
    assert np.isnan(out.loc["2026-12-17 18:00", "HS"])
    assert out["HS"].notna().sum() == 3 and out["TA"].notna().all()
    assert new.loc["2026-12-17 18:00", "HS"] == 0.0           # input untouched
    assert sf.drop_bad(new, {}).equals(new)


@pytest.mark.parametrize("entry", ["HS", "HS 2026-12-17T18:30", "XX 2026-12-17T18:00",
                                   "HS 2026-12-17T18:00+00:00", "HS 17/12 18h"])
def test_a_malformed_bad_value_stops_the_ingest(entry):
    idx = pd.date_range("2026-12-17 16:00", periods=2, freq="h", name="time")
    with pytest.raises(ValueError):
        sf.drop_bad(pd.DataFrame({"HS": [1.0, 2.0]}, index=idx), {"bad_values": [entry]})


def test_live_professor_and_widow_mark_the_12_17_height():
    import tomllib
    root = Path(__file__).resolve().parents[1] / "slopes"
    for s in ("Professor_PTC", "Widow"):
        f = tomllib.loads((root / s / "slope_config.toml").read_text())["station_fill"]
        assert ("HS", pd.Timestamp("2026-12-17T18:00")) in sf.bad_values(f)


def test_a_bad_value_stays_missing_in_the_cache_after_a_refetch(slope):
    eng, _ = _db({})
    bad = T0 - 5 * H
    slope.station_fill = dict(slope.station_fill, bad_values=[f"HS {bad:%Y-%m-%dT%H:%M}"])
    for until in ("2026-01-14 05:00", "2026-01-14 08:00"):     # the second refetches the hour
        df = _fetch(slope, eng, until)
        assert np.isnan(df.loc[bad, "HS"]) and df.loc[bad, ["TA", "RH", "ISWR"]].notna().all()
        assert df.loc[bad - H:bad + H, "HS"].notna().sum() == 2
        assert sf.FILL_COL not in df                   # one hour: not an outage, not filled
