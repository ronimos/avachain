"""
Shared I/O helpers for the distributed SNOWPACK forcing pipeline.

Centralises the repeated patterns for loading the reference DEM,
transport metadata, survey grids, and weather data so that each
pipeline step does not have to re-implement them.
"""

import datetime
import json
import re
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import rasterio

from config import ProjectConfig, replay_as_of
from smet_writer import load_and_convert, station_config_from_cfg


# =====================================================================
# Survey discovery
# =====================================================================

def parse_survey_date(filename: str) -> datetime.date:
    """Extract date from survey filename like '260114_Professor_PTC_snowHeight.tif'."""
    match = re.match(r'^(\d{6})', filename)
    if not match:
        raise ValueError(f"Cannot parse date from: {filename}")
    ds = match.group(1)
    return datetime.date(2000 + int(ds[:2]), int(ds[2:4]), int(ds[4:6]))


def discover_surveys(cfg: ProjectConfig, as_of=None) -> list:
    """Find all survey files and return sorted (date, path) list.

    Surveys dated after `as_of` (default: the replay clock $AVACHAIN_AS_OF, else
    no cutoff) are hidden. This is the single seam that keeps a replay from
    seeing the future: step_transport, step_avalanche and fetch_avalanche_obs
    each re-glob independently, so gating here covers all of them at once.

    With cfg.survey_markers, only RUNNING and DONE surveys count
    (survey_markers.py): a bare TIF may still be copying, READY is not yet
    taken in, FAILED never completed.
    """
    survey_files = sorted(cfg.survey_dir.glob(cfg.survey_glob))
    if cfg.survey_markers:
        from survey_markers import VISIBLE, state_of
        skipped = [f for f in survey_files if state_of(f) not in VISIBLE]
        survey_files = [f for f in survey_files if f not in skipped]
        if skipped:
            print(f"Survey markers: ignoring {len(skipped)} survey(s) not RUNNING/DONE")
    surveys = [(parse_survey_date(f.name), f) for f in survey_files]
    surveys.sort(key=lambda x: x[0])

    # Season window: last season's rasters stay in survey_dir as history but
    # must not pair with this season's first survey (a March -> November
    # "pair" would put the whole summer into one transport field).
    lo, hi = cfg.season_start, cfg.season_end
    if lo is not None or hi is not None:
        out = [d for d, _ in surveys
               if (lo is not None and d < lo) or (hi is not None and d > hi)]
        surveys = [(d, f) for d, f in surveys
                   if not ((lo is not None and d < lo) or (hi is not None and d > hi))]
        if out:
            print(f"Season {lo or '..'} -> {hi or '..'}: ignoring {len(out)} "
                  f"survey(s) outside it")

    cutoff = replay_as_of(as_of)
    if cutoff is not None:
        hidden = [d for d, _ in surveys if d > cutoff.date()]
        surveys = [(d, f) for d, f in surveys if d <= cutoff.date()]
        print(f"Replay cutoff {cutoff.date().isoformat()}: "
              f"hiding {len(hidden)} survey(s) after it")

    print(f"Found {len(surveys)} surveys:")
    for d, f in surveys:
        print(f"  {d.isoformat()}  {f.name}")
    return surveys


# =====================================================================
# DEM
# =====================================================================

def load_dem(cfg: ProjectConfig) -> Tuple[np.ndarray, object, object]:
    """
    Load the 1m reference DEM.

    Returns
    -------
    dem : 2D float32 array with nodata → NaN
    transform : rasterio Affine transform
    crs : rasterio CRS
    """
    ref_dem_path = cfg.resampled_dir / "dem_1m.tif"
    if not ref_dem_path.exists():
        raise FileNotFoundError(
            f"Reference DEM not found at {ref_dem_path}. Run 'resample' first.")
    with rasterio.open(str(ref_dem_path)) as src:
        dem = src.read(1).astype(np.float32)
        dem[dem == src.nodata] = np.nan
        transform = src.transform
        crs = src.crs
    return dem, transform, crs


# =====================================================================
# Survey grids
# =====================================================================

def load_survey_grids(cfg: ProjectConfig,
                      surveys: list) -> dict:
    """
    Load resampled survey HS grids.

    Parameters
    ----------
    surveys : list of (date, path) from discover_surveys()

    Returns
    -------
    dict mapping datetime.date → 2D float32 HS array

    Raises
    ------
    FileNotFoundError if any expected .npy file is missing.
    """
    grids = {}
    missing = []
    for date, _ in surveys:
        npy = cfg.resampled_dir / f"hs_{date.isoformat()}.npy"
        if npy.exists():
            grids[date] = np.load(str(npy))
        else:
            missing.append(str(npy))

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} survey grid(s) not found — run 'resample' first:\n"
            + "\n".join(f"  {p}" for p in missing))
    return grids


# =====================================================================
# Transport metadata
# =====================================================================

def load_transport_meta(cfg: ProjectConfig) -> list:
    """
    Load transport_metadata.json produced by step_transport.

    Returns
    -------
    list of period dicts

    Raises
    ------
    FileNotFoundError if file does not exist.
    """
    meta_path = cfg.analysis_dir / "transport_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Transport metadata not found at {meta_path}. Run 'transport' first.")
    with open(str(meta_path)) as f:
        return json.load(f)


# =====================================================================
# Weather
# =====================================================================

def load_weather(cfg: ProjectConfig) -> pd.DataFrame:
    """Station weather, converted, hourly, UTC.

    [weather] source = "csv" converts the archived CAIC CSV; "cache" reads
    the station cache aws_ingest keeps current, which holds exactly
    load_and_convert's output (aws_ingest.seed_cache_from_csv), so the two
    give the same frame for the same hours. A live season has no CSV.
    """
    if cfg.weather_source == "cache":
        return _load_weather_cache(cfg)
    wx = load_and_convert(str(cfg.weather_csv), tz_output="UTC",
                          station=station_config_from_cfg(cfg, "summit"))
    print(f"Weather: {wx.index[0]} → {wx.index[-1]}, {len(wx)} hours")
    return wx


def _load_weather_cache(cfg: ProjectConfig) -> pd.DataFrame:
    """The summit station's cache (<weather_cache_dir>/<summit_id>.parquet)
    in load_and_convert's layout: a tz-naive UTC index named 'time'."""
    p = cfg.weather_cache_dir / f"{cfg.summit_id}.parquet"
    if not p.exists():
        raise FileNotFoundError(
            f"[weather] source = \"cache\" but {p} does not exist. Fill it with "
            f"`aws_ingest.py --toml <slope_config.toml> --since <season_start>`")
    df = pd.read_parquet(p)
    t = pd.to_datetime(df.pop("timestamp"), utc=True).dt.tz_localize(None)
    df = df.drop(columns="FILL", errors="ignore")       # station_fill.FILL_COL: provenance
    wx = df.set_index(pd.DatetimeIndex(t, name="time")).sort_index()
    wx = wx[~wx.index.duplicated(keep="last")]
    print(f"Weather (cache {p.name}): {wx.index[0]} → {wx.index[-1]}, {len(wx)} hours")
    return wx


def station_hs_at(wx: pd.DataFrame, date: datetime.date,
                  hour_utc: int = 18) -> float:
    """
    Get station HS (in meters) at survey flight time.

    Falls back to the nearest value within a 6-hour window if
    the exact timestamp is missing.
    """
    ts = pd.Timestamp(datetime.datetime.combine(date, datetime.time(hour_utc)))
    val = wx['HS'].asof(ts)
    if pd.isna(val):
        window = wx['HS'].loc[ts - pd.Timedelta(hours=6): ts + pd.Timedelta(hours=6)]
        if len(window) > 0:
            val = window.iloc[len(window) // 2]
    if pd.isna(val):
        print(f"  WARNING: No station HS available for {date}")
        return np.nan
    return val / 100.0  # cm → m

