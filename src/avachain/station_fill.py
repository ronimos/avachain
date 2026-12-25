"""station_fill.py — fill a station outage in the weather cache.

Ron, 2026-12-16: when the weather stations stop reporting, use the WRF for
the weather and a SNOTEL for the snow height CHANGES. On 2026-12-15 both
A-Basin stations (CAABT, CAABM) went silent at 22 UTC. Sisters takes only its
shortwave from CAABT, so its rows went on with ISWR = -999 and SNOWPACK
stopped in all 5095 clusters. Professor_PTC and Widow got no rows at all, and
their observed run was held at the last good WRF tick.

aws_ingest.fetch_and_cache calls fill_frame on each fetched window. A slope
opts in with [station_fill] in its TOML; without it nothing here runs.

    [station_fill]
    hs_station  = "GZPC2"     # SNOTEL for HS changes; omit = HS is not filled
    wrf_zone    = "zone055"   # WRF cell; omit = the slope's own [wrf] cell
    wrf_grid_id = "077963"
    max_hours   = 48          # longest fill per channel (default)
    bad_values  = ["HS 2026-12-17T18:00"]   # readings known bad (UTC hour)

Two slopes that share a station cache (Professor_PTC and Widow: CAABT) must
name the same cell and SNOTEL, or each would overwrite the other's fill.

What is filled, per channel and only where it is missing:
  TA RH VW DW  WRF, hourly from its 6 h rows (nwp_ingest's interpolation). No
               lapse correction: the cell reads the same as CAABT (bias ~0,
               MAE 1.3 degC, 2026-11-07..12-15), though its grid altitude is
               263 m lower.
  ISWR         WRF ISWR_h (horizontal, what a station measures; its ISWR is
               projected on a 38 deg slope), turned into a transmissivity on
               each tick with the sun up and spread by the hourly sun angle.
               Against CAABT: MAE 91-98 W/m2 (linear: ~145), bias +50..60.
  ILWR         our own parameterisation, from the filled TA, RH and ISWR.
  HS           the last station level + the SNOTEL's change since then. The
               levels differ between sites, so only changes are used, and a
               level is written: when the station returns, the difference to
               it corrects the series instead of counting snow twice.
               The SNOTEL is first smoothed with a trailing 5 h median: it
               reads whole inches and bounces (176 hourly steps >= 1 inch
               since 11-07 against CAABM's 19), and SNOWPACK only ever ADDS
               snow to reach the forcing. At 5 h the 48 h peak gain has no
               bias (-0.01 cm; raw +0.40) and the 48 h MAE is 1.8 cm.
               Trailing, so a later hour never changes a filled one.

Rules:
  - A gap of MIN_GAP_H or less is not filled: it is a late transmission.
    At the end of the record such rows are held back until the data arrive,
    because smet_append never rewrites an appended row.
  - At most max_hours per channel. Rows past that still missing a required
    channel are held back, so T_stable stays at the last usable hour.
  - bad_values (Ron, 2026-12-25): station readings known to be wrong, as
    "CHANNEL YYYY-MM-DDTHH:MM" (UTC). They are set missing on every fetch,
    before the fill, so a refetch or a season re-ingest never brings them
    back. First entry: CAABM HS 0.0 at 2026-12-17T18:00, its first reading
    after the A-Basin outage, between 50.0 and 52.3 cm.
  - The FILL column names the filled channels of each row. It exists only in a
    cache that holds filled rows. Filled rows are fetched again every time
    (refetch_since), so observations the database receives late replace them.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FILL_COL = "FILL"
WRF_CHANNELS = ("TA", "RH", "VW", "DW", "ISWR")
REQUIRED = ("TA", "RH", "VW", "ISWR")        # SNOWPACK stops without these
MIN_GAP_H = 3
MAX_FILL_H = 48
HS_SMOOTH_H = 5
REFETCH_DAYS = 14
REPORT_DAYS = 7              # the report mentions a fill this long after it
SOLAR_CONSTANT = 1361.0
MIN_COS_Z = 0.15             # below this a tick says nothing about cloud


def settings(cfg) -> dict | None:
    """[station_fill], or None when the slope does not use it."""
    s = getattr(cfg, "station_fill", None)
    return dict(s) if s else None


def bad_values(s: dict) -> list[tuple[str, pd.Timestamp]]:
    """[station_fill] bad_values as (channel, naive UTC hour). A malformed
    entry raises, so a typo stops the ingest instead of marking nothing."""
    out = []
    for e in s.get("bad_values", ()):
        try:
            ch, t = e.split()
            out.append((ch, pd.Timestamp(t)))
        except ValueError as exc:
            raise ValueError(f"[station_fill] bad_values entry {e!r}: "
                             f"want 'CHANNEL YYYY-MM-DDTHH:MM' (UTC)") from exc
        if out[-1][1].tzinfo is not None or out[-1][1] != out[-1][1].floor("h"):
            raise ValueError(f"[station_fill] bad_values entry {e!r}: a whole UTC hour, no zone")
    return out


def drop_bad(new: pd.DataFrame, s: dict) -> pd.DataFrame:
    """Set the bad_values readings missing in a converted window (tz-naive UTC
    index, smet_writer.convert_caic_frame output)."""
    new = new.copy()
    for ch, t in bad_values(s):
        if ch not in new.columns:
            raise ValueError(f"[station_fill] bad_values: no channel {ch!r} "
                             f"(have {', '.join(map(str, new.columns))})")
        if t in new.index:
            new.loc[t, ch] = np.nan
    return new


def wrf_path(cfg, s: dict) -> Path | None:
    """The WRF file the fill reads: the named cell in the slope's season tree,
    else the slope's own file."""
    own = Path(cfg.wrf_smet_file) if getattr(cfg, "wrf_smet_file", None) else None
    if s.get("wrf_smet_file"):
        return Path(s["wrf_smet_file"])
    if not (s.get("wrf_zone") and s.get("wrf_grid_id")):
        return own
    if own is None:
        return None
    cell = own.parents[2] / s["wrf_zone"] / str(s["wrf_grid_id"])
    # Aspect variants differ in the slope-projected fields only; ISWR_h, TA,
    # RH and wind are the cell's. Take the first by name so every slope that
    # shares a station cache reads the same one.
    files = sorted(cell.glob(f"{s['wrf_grid_id']}?_res.smet"))
    return files[0] if files else cell / f"{s['wrf_grid_id']}1_res.smet"


def _runs(missing: pd.Series) -> list[tuple[int, int]]:
    """[start, stop) positions of each run of True."""
    m = np.concatenate([[False], missing.to_numpy(bool), [False]]).astype(int)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def cos_zenith(idx: pd.DatetimeIndex, lat: float, lon: float) -> np.ndarray:
    """cos(solar zenith) at UTC times, with the equation of time; 0 at night."""
    doy = idx.dayofyear.to_numpy()
    hr = idx.hour.to_numpy() + idx.minute.to_numpy() / 60.0
    b = 2 * np.pi * (doy - 81) / 364
    eot_min = 9.87 * np.sin(2 * b) - 7.53 * np.cos(b) - 1.5 * np.sin(b)
    dec = np.radians(23.45) * np.sin(2 * np.pi * (284 + doy) / 365)
    ha = np.radians(15 * (hr + lon / 15 + eot_min / 60 - 12))
    phi = np.radians(lat)
    return np.clip(np.sin(phi) * np.sin(dec)
                   + np.cos(phi) * np.cos(dec) * np.cos(ha), 0, None)


def wrf_hourly(path: Path, start: pd.Timestamp, end: pd.Timestamp,
               lat: float, lon: float) -> pd.DataFrame:
    """Hourly TA RH VW DW ISWR from the WRF file on [start, end], tz-naive UTC.
    Hours the file does not reach are absent."""
    from nwp_ingest import _resample_to_hourly
    from smet_writer import read_smet
    _, w = read_smet(str(path))
    w.index = pd.DatetimeIndex(w.index)
    if w.index.tz is not None:
        w.index = w.index.tz_convert("UTC").tz_localize(None)
    pad = pd.Timedelta(hours=24)                 # a daytime tick on either side
    w = w[(w.index >= start - pad) & (w.index <= end + pad)]
    if w.empty:
        return pd.DataFrame()
    met = w[["TA", "RH", "VW", "DW"]].tz_localize("UTC")
    out = _resample_to_hourly(met).tz_localize(None)
    cz = cos_zenith(w.index, lat, lon)
    k = (w["ISWR_h"] / (SOLAR_CONSTANT * np.maximum(cz, 1e-6))).where(cz > MIN_COS_Z).clip(0, 1)
    k = k.reindex(out.index.union(w.index)).interpolate("time").reindex(out.index).bfill().ffill()
    # the station's hourly value is the mean of the hour that ends on the stamp
    out["ISWR"] = k * SOLAR_CONSTANT * cos_zenith(out.index - pd.Timedelta(minutes=30), lat, lon)
    return out[(out.index >= start) & (out.index <= end)]


def hs_from_changes(base: pd.Series, snotel: pd.Series, i0: int, i1: int) -> pd.Series | None:
    """base[i0:i1] from the level at i0-1 plus the smoothed SNOTEL change since."""
    if i0 == 0:
        return None                               # no station level to start from
    s = snotel.reindex(base.index).rolling(HS_SMOOTH_H, min_periods=1).median().ffill(limit=MIN_GAP_H)
    t0 = i0 - 1
    if pd.isna(s.iloc[t0]):
        return None
    return (base.iloc[t0] + s.iloc[i0:i1] - s.iloc[t0]).clip(lower=0.0)


def refetch_since(cached: pd.DataFrame, since: pd.Timestamp) -> pd.Timestamp:
    """`since`, moved back before the oldest filled row of the last
    REFETCH_DAYS, so an observation that arrived late replaces the fill."""
    if FILL_COL not in cached.columns:
        return since
    f = cached.loc[cached[FILL_COL].notna(), "timestamp"]
    f = f[f > cached["timestamp"].max() - pd.Timedelta(days=REFETCH_DAYS)]
    return since if f.empty else min(since, f.min() - pd.Timedelta(hours=1))


def fill_frame(new: pd.DataFrame, until: pd.Timestamp, s: dict, *, station,
               wrf_loader, hs_loader) -> tuple[pd.DataFrame, dict]:
    """Fill one converted window.

    @param new: smet_writer.convert_caic_frame output (tz-naive UTC index)
    @param until: the last hour asked for (tz-naive UTC)
    @param station: smet_writer.StationConfig, for the sun and ILWR
    @param wrf_loader: (start, end) -> hourly frame (wrf_hourly); may raise
    @param hs_loader: (start, end) -> SNOTEL HS in cm, or None; may raise
    @returns: (frame, info). The frame has FILL_COL only when a cell was
        filled. info: filled {channel: (first, last, hours)}, gap_start,
        held_from (first hour held back, or None), problems [str].
    """
    max_h = int(s.get("max_hours", MAX_FILL_H))
    info = {"filled": {}, "gap_start": None, "held_from": None, "problems": []}
    orig = new.index
    df = new.reindex(pd.date_range(orig.min(), until, freq="h", name=orig.name)
                     .union(orig)).rename_axis(orig.name)
    marks = {}

    def record(ch, pos):
        marks[ch] = pos
        t = df.index[pos]
        info["filled"][ch] = (t[0], t[-1], len(t))
        info["gap_start"] = t[0] if info["gap_start"] is None else min(info["gap_start"], t[0])

    gaps = {ch: [(a, min(b, a + max_h)) for a, b in _runs(df[ch].isna()) if b - a > MIN_GAP_H]
            for ch in WRF_CHANNELS + ("HS",)}
    if any(gaps[ch] for ch in WRF_CHANNELS):
        a = min(g[0] for ch in WRF_CHANNELS for g in gaps[ch])
        b = max(g[1] for ch in WRF_CHANNELS for g in gaps[ch])
        try:
            w = wrf_loader(df.index[a], df.index[b - 1])
        except Exception as e:
            info["problems"].append(f"WRF not usable: {e}")
            w = pd.DataFrame()
        for ch in WRF_CHANNELS:
            if not gaps[ch] or ch not in w:
                continue
            pos = np.concatenate([np.arange(*g) for g in gaps[ch]])
            v = w[ch].reindex(df.index[pos])
            pos, v = pos[v.notna().to_numpy()], v.dropna()
            if len(pos):
                df.iloc[pos, df.columns.get_loc(ch)] = v.to_numpy()
                record(ch, pos)
    if gaps["HS"] and hs_loader is not None:
        try:
            sn = hs_loader(df.index[0], df.index[-1])
        except Exception as e:
            info["problems"].append(f"snow height station not usable: {e}")
            sn = None
        got = []
        for a, b in gaps["HS"] if sn is not None else []:
            v = hs_from_changes(df["HS"], sn, a, b)
            if v is None or v.notna().sum() == 0:
                info["problems"].append(f"no snow height change from {df.index[a]:%Y-%m-%d %H:%M}")
                continue
            p = np.arange(a, b)[v.notna().to_numpy()]
            df.iloc[p, df.columns.get_loc("HS")] = v.dropna().to_numpy()
            got.append(p)
        if got:
            record("HS", np.concatenate(got))

    radiative = [marks[c] for c in ("TA", "RH", "ISWR") if c in marks]
    if radiative:
        from smet_writer import estimate_ilwr
        pos = np.unique(np.concatenate(radiative))
        il = estimate_ilwr(df["TA"], df["RH"], df["ISWR"], altitude_m=station.altitude_m,
                           latitude=station.latitude, longitude=station.longitude,
                           timestamps=df.index)
        df.iloc[pos, df.columns.get_loc("ILWR")] = il.iloc[pos].to_numpy()

    # Hold back the end of the record from the first hour after the last
    # complete one; drop the hours the stations never had and no fill reached.
    bad = df[list(REQUIRED)].isna().any(axis=1)
    if bad.iloc[-1]:
        i = _runs(bad)[-1][0]
        info["held_from"] = df.index[i]
        df, bad = df.iloc[:i], bad.iloc[:i]
    keep = df.index.isin(orig) | ~bad.to_numpy()
    if marks:
        names = np.full(len(df), None, dtype=object)
        for ch in WRF_CHANNELS + ("HS",):
            for p in marks.get(ch, ()):
                if p < len(df):
                    names[p] = f"{names[p]} {ch}" if names[p] else ch
        df[FILL_COL] = names
    return df[keep], info


def describe(s: dict, info: dict) -> str:
    """One line per channel group, for the log and the alert."""
    out = []
    for ch, (a, b, n) in info["filled"].items():
        src = f"{s.get('hs_station')} changes" if ch == "HS" else "WRF"
        out.append(f"{ch}: {n} h from {src}, {a:%Y-%m-%d %H:%M} to {b:%Y-%m-%d %H:%M} UTC")
    out += info["problems"]
    if info["held_from"] is not None:
        out.append(f"held back from {info['held_from']:%Y-%m-%d %H:%M} UTC "
                   f"(a required channel is missing and not filled)")
    return "\n".join(out)


def alert_once(cfg, s: dict, info: dict, cache_dir: Path) -> bool:
    """Mail once when a fill starts, and once more when an outage outlasts it.

    The stamp is per slope: Professor_PTC and Widow share the station cache,
    but each slope's report is affected. Never raises."""
    if not info["filled"] and not info["problems"]:
        return False
    try:
        last_fill = max((b for _, b, _ in info["filled"].values()), default=None)
        n = max((n for _, _, n in info["filled"].values()), default=0)
        capped = info["held_from"] is not None and n >= int(s.get("max_hours", MAX_FILL_H))
        state = f"{info['gap_start']}|{'held' if capped else 'problem' if info['problems'] else 'filled'}"
        stamp = Path(cache_dir) / f".fill_alert_{cfg.slope_name}"
        if stamp.exists() and stamp.read_text().strip() == state:
            return False
        import alerts
        if capped:
            subject = (f"station outage longer than the fill limit: observed run held "
                       f"at {last_fill:%Y-%m-%d %H:%M} UTC")
        elif info["filled"]:
            subject = "station data missing: filled from WRF" + (
                f" and {s['hs_station']}" if "HS" in info["filled"] else "")
        else:
            subject = "station data missing and NOT filled"
        alerts.send(cfg.toml_path, subject, describe(s, info) + "\n\nFilled hours are "
                    "replaced when the station's own data arrive. Reports say so while "
                    "filled data are in use.")
        stamp.write_text(state + "\n")
        return True
    except Exception as e:
        print(f"    station fill alert failed: {e}")
        return False


def report_caveat(cfg, now=None) -> str | None:
    """The report line for a slope whose last REPORT_DAYS hold filled hours."""
    s = settings(cfg)
    if s is None:
        return None
    p = Path(cfg.weather_cache_dir) / f"{cfg.summit_id}.parquet"
    if not p.exists():
        return None
    df = pd.read_parquet(p)
    if FILL_COL not in df.columns:
        return None
    t = pd.to_datetime(df["timestamp"], utc=True)
    if now is None:
        from config import replay_as_of
        now = replay_as_of() or pd.Timestamp.now(tz="UTC")
    now = pd.Timestamp(now)
    now = now.tz_localize("UTC") if now.tzinfo is None else now
    m = df[FILL_COL].notna() & (t > now - pd.Timedelta(days=REPORT_DAYS)) & (t <= now)
    if not m.any():
        return None
    ch = {c for v in df.loc[m, FILL_COL] for c in v.split()}
    names = [n for k, n in (("TA", "air temperature"), ("RH", "humidity"), ("VW", "wind"),
                            ("ISWR", "shortwave radiation")) if k in ch]
    parts = []
    if names:
        parts.append(f"{', '.join(names)} from the WRF forecast")
    if "HS" in ch:
        parts.append(f"snow height changes from {s.get('hs_station')} SNOTEL")
    return (f"Weather station outage: {int(m.sum())} hours between {t[m].min():%Y-%m-%d %H:%M} "
            f"and {t[m].max():%Y-%m-%d %H:%M} UTC were filled ({'; '.join(parts)}). The snowpack "
            f"for this period is less certain than with station data.")
