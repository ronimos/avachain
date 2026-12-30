#!/usr/bin/env python3
"""
Distributed SNOWPACK forcing generation pipeline.

Workflow:
  1. resample   - Resample all survey GeoTIFFs to 1m reference grid
  2. transport  - Compute transport fields for all consecutive survey pairs
  3. features   - EXPERIMENTAL, not run: terrain features + WindNinja wind fields
  4. train      - EXPERIMENTAL, not run: Random Forest transport model (LOO-CV)
  5. avalanche  - Detect and correct avalanche events in transport fields
  6. cluster    - Build domain mask and cluster cells by HS evolution
  7. gap_fill   - Generate hourly HS grids between all surveys
  8. smet       - Write per-cluster SMET forcing files

Usage:
  python forcing_pipeline.py resample
  python forcing_pipeline.py transport
  python forcing_pipeline.py features
  python forcing_pipeline.py train
  python forcing_pipeline.py avalanche
  python forcing_pipeline.py cluster
  python forcing_pipeline.py gap_fill
  python forcing_pipeline.py smet
  python forcing_pipeline.py all          # run the operational steps in order

features / train / validate and gap_fill --use-model are the WindNinja + RF
transport path. It was tried for between-survey gap fill, performed poorly,
and is not used (Ron, 2026-10-29): 'all' and every run script skip it, and
gap fill uses the smoothed observed transport. Kept for a future revisit
(docs/TODO.md, "Wind loading/scouring in operational HS fill").
  python forcing_pipeline.py validate     # LOO-CV report only (after features, no model saved)

Each step saves intermediate results to outputs/, so you can
restart from any step without recomputing previous ones.
"""

import sys
import argparse
import json
import pickle
import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import rasterio


def _mask_to_geojson_wgs84(mask: np.ndarray, transform, crs, out_path: Path) -> None:
    """Vectorise a boolean raster mask and write as a WGS84 GeoJSON file."""
    import json as _json
    from rasterio.features import shapes as _shapes
    from shapely.geometry import shape, mapping
    from shapely.ops import unary_union
    from pyproj import Transformer as _T

    mask_u8 = mask.astype(np.uint8)
    polygons = [shape(geom) for geom, val in
                _shapes(mask_u8, transform=transform) if val == 1]
    if not polygons:
        return
    merged = unary_union(polygons)

    try:
        from pyproj import CRS as _CRS
        pycrs = _CRS.from_user_input(crs)
        # Compound CRS (e.g. UTM + NAVD88 vertical): take horizontal component
        if pycrs.is_compound and hasattr(pycrs, 'sub_crs_list'):
            src_epsg = next((s.to_epsg() for s in pycrs.sub_crs_list
                             if s.to_epsg()), None)
        else:
            src_epsg = pycrs.to_epsg()
        if src_epsg and src_epsg != 4326:
            tr = _T.from_crs(f'EPSG:{src_epsg}', 'EPSG:4326', always_xy=True)
            from shapely.geometry import Polygon, MultiPolygon

            def _ring(r):
                xs, ys = zip(*r.coords)
                return list(zip(*tr.transform(list(xs), list(ys))))

            def _reproj(poly):
                if poly.geom_type == 'Polygon':
                    return Polygon(_ring(poly.exterior),
                                   [_ring(i) for i in poly.interiors])
                return MultiPolygon([_reproj(p) for p in poly.geoms])

            merged = _reproj(merged)
    except Exception as exc:
        print(f"  WARNING: GeoJSON CRS reprojection failed ({exc})")

    gj = {
        'type': 'FeatureCollection',
        'features': [{
            'type': 'Feature',
            'geometry': mapping(merged),
            'properties': {'source': 'auto_detect'},
        }],
    }
    out_path.write_text(_json.dumps(gj))


from config import ProjectConfig, replay_as_of
from spatial_model import (
    create_reference_dem, load_and_resample, load_and_resample_survey,
    compute_terrain_features, compute_transport_field,
    smooth_field, compute_wind_stats,
    train_transport_model,
    gap_fill_period, gap_fill_station_only, gap_fill_from_bare_ground,
    validate_prediction,
    load_wind_library, interpolate_wind_field,
    resample_wind_to_dem, build_windninja_feature_array,
)
from smet_writer import write_smet, StationConfig
from pipeline_io import (
    discover_surveys, load_dem, load_survey_grids,
    load_transport_meta, load_weather, station_hs_at,
)
from plots import (
    plot_avalanche_results, plot_gap_fill_validation,
    plot_cluster_map, plot_cluster_variability,
)

def predict_transport_wn(model, terrain_features: dict,
                          wn_vel: np.ndarray, wn_ang: np.ndarray,
                          valid_mask: np.ndarray) -> np.ndarray:
    """Predict transport using WindNinja wind fields."""
    X, _ = build_windninja_feature_array(terrain_features, wn_vel,
                                          wn_ang, valid_mask)
    y_pred = model.predict(X)
    transport = np.full(valid_mask.shape, np.nan)
    transport.ravel()[np.where(valid_mask.ravel())[0]] = y_pred
    return transport




# =====================================================================
# Step 1: Resample
# =====================================================================

def blank_forest(hs: np.ndarray, cmap: np.ndarray, start_zone: np.ndarray, max_m: float) -> tuple:
    """Survey heights without the clusters that read forest as snow.

    A cluster is blanked when its mean is over max_m and no cell of it lies in the start
    zone. On Widow ~200 clusters below the start zone read 8-12 m in every survey.
    @returns (hs copy, number of clusters blanked)
    """
    n = int(cmap.max()) + 1
    v = np.isfinite(hs) & (cmap > 0)
    count = np.bincount(cmap[v], minlength=n)
    mean = np.bincount(cmap[v], hs[v], n) / np.maximum(count, 1)
    bad = mean > max_m
    bad[np.unique(cmap[start_zone & (cmap > 0)])] = False
    out = hs.copy()
    out[bad[np.maximum(cmap, 0)] & (cmap > 0)] = np.nan
    return out, int(bad.sum())


def step_resample(cfg: ProjectConfig):
    """Resample bare ground DEM and all surveys to 1m reference grid."""
    cfg.ensure_dirs()
    surveys = discover_surveys(cfg)

    ref_dem_path = cfg.resampled_dir / "dem_1m.tif"

    if not ref_dem_path.exists():
        print(f"\nCreating 1m reference DEM from {cfg.dem_path.name}...")
        create_reference_dem(str(cfg.dem_path), str(ref_dem_path),
                             cfg.target_resolution_m)
    else:
        print(f"Reference DEM exists: {ref_dem_path}")

    for date, path in surveys:
        out_path = cfg.resampled_dir / f"hs_{date.isoformat()}.npy"
        if out_path.exists():
            print(f"  {date}: exists, skipping")
            continue

        print(f"  {date}: resampling {path.name}...")
        resample = (load_and_resample_survey if cfg.clean_survey_pixels
                    else load_and_resample)
        hs = resample(str(path), str(ref_dem_path),
                      clip_min=cfg.min_valid_hs_m,
                      clip_max=cfg.max_valid_hs_m)
        cmap_path = cfg.analysis_dir / "cluster_map.npy"
        if cfg.forest_hs_max_m is not None and cmap_path.exists():
            from snowpack_io import kml_to_mask
            with rasterio.open(ref_dem_path) as src:
                zone = kml_to_mask(cfg.start_zone_kml, src.shape, src.transform)
            hs, n_forest = blank_forest(hs, np.load(cmap_path), zone, cfg.forest_hs_max_m)
            print(f"    forest: {n_forest} clusters over {cfg.forest_hs_max_m:g} m left out")
        valid = np.sum(~np.isnan(hs))
        median = np.nanmedian(hs)
        print(f"    valid: {valid}, median: {median:.3f} m")
        np.save(str(out_path), hs)

    print("\nResample complete.")


# =====================================================================
# Step 2: Compute transport fields
# =====================================================================

def step_transport(cfg: ProjectConfig):
    """Compute transport fields for all consecutive survey pairs."""
    cfg.ensure_dirs()
    surveys = discover_surveys(cfg)
    wx = load_weather(cfg)
    dem, transform, _ = load_dem(cfg)

    grids = load_survey_grids(cfg, surveys)
    transport_data = []
    dates = sorted(grids.keys())

    for i in range(len(dates) - 1):
        d_a, d_b = dates[i], dates[i + 1]
        hs_a, hs_b = grids[d_a], grids[d_b]

        stn_a = station_hs_at(wx, d_a, cfg.flight_hour_utc)
        stn_b = station_hs_at(wx, d_b, cfg.flight_hour_utc)

        has_station = not (np.isnan(stn_a) or np.isnan(stn_b))
        stn_dhs = (stn_b - stn_a) if has_station else np.nan

        valid = ~np.isnan(dem) & ~np.isnan(hs_a) & ~np.isnan(hs_b)

        if has_station:
            transport_raw = compute_transport_field(hs_a, hs_b, stn_a, stn_b, valid)
        else:
            transport_raw = np.full_like(dem, np.nan)
        transport_smooth = smooth_field(transport_raw, cfg.transport_smoothing_window_m)

        t0 = pd.Timestamp(datetime.datetime.combine(d_a, datetime.time(cfg.flight_hour_utc)))
        t1 = pd.Timestamp(datetime.datetime.combine(d_b, datetime.time(cfg.flight_hour_utc)))
        wp = wx.loc[t0:t1]
        wstats = compute_wind_stats(wp)

        pair_id = f"{d_a.isoformat()}__{d_b.isoformat()}"
        np.save(str(cfg.analysis_dir / f"transport_raw_{pair_id}.npy"), transport_raw)
        np.save(str(cfg.analysis_dir / f"transport_smooth_{pair_id}.npy"), transport_smooth)

        transport_data.append({
            'pair_id': pair_id,
            'date_a': d_a.isoformat(),
            'date_b': d_b.isoformat(),
            'stn_hs_a': None if np.isnan(stn_a) else float(stn_a),
            'stn_hs_b': None if np.isnan(stn_b) else float(stn_b),
            'stn_dhs': None if np.isnan(stn_dhs) else float(stn_dhs),
            'transport_median': float(np.nanmedian(transport_raw)) if has_station else None,
            'transport_std': float(np.nanstd(transport_raw)) if has_station else None,
            'n_valid': int(valid.sum()),
            'wind_mean_speed': wstats['mean_speed'] if wstats.get('has_data') else None,
            'wind_mean_dir': wstats['mean_dir'] if wstats.get('has_data') else None,
            'wind_total_energy': wstats['total_wind_energy'] if wstats.get('has_data') else None,
            'n_hours': len(wp),
            'has_weather': has_station and wstats.get('has_data', False),
        })

        if has_station and wstats.get('has_data'):
            print(f"  {pair_id}: stn_dhs={stn_dhs*100:+.1f}cm, "
                  f"transport median={np.nanmedian(transport_raw)*100:+.1f}cm, "
                  f"wind={wstats['mean_speed']:.1f}m/s@{wstats['mean_dir']:.0f}° [OK]")
        else:
            reasons = []
            if not has_station:
                reasons.append("no station HS")
            if not wstats.get('has_data'):
                reasons.append("no wind data")
            print(f"  {pair_id}: INCOMPLETE ({', '.join(reasons)})")

    with open(str(cfg.analysis_dir / "transport_metadata.json"), 'w') as f:
        json.dump(transport_data, f, indent=2)

    print(f"\nTransport fields computed for {len(transport_data)} pairs.")


# =====================================================================
# Step 3: Compute terrain features and WindNinja wind fields
# =====================================================================

def step_features(cfg: ProjectConfig):
    """Compute terrain features and WindNinja wind fields for each survey pair."""
    cfg.ensure_dirs()
    surveys = discover_surveys(cfg)
    wx = load_weather(cfg)
    dem, dem_transform, _ = load_dem(cfg)
    transport_meta = load_transport_meta(cfg)
    grids = load_survey_grids(cfg, surveys)

    wind_lib_dir = cfg.windninja_library_dir
    if not wind_lib_dir.exists():
        raise FileNotFoundError(
            f"Wind library not found at {wind_lib_dir}. "
            f"Run generate_wind_library.sh first.")
    print("Loading WindNinja wind library...")
    wind_library = load_wind_library(str(wind_lib_dir))

    dates = sorted(grids.keys())
    fill_dem = np.where(np.isnan(dem), np.nanmean(dem), dem)

    for i in range(len(dates) - 1):
        d_a = dates[i]
        pair_id = f"{dates[i].isoformat()}__{dates[i+1].isoformat()}"
        feat_path  = cfg.analysis_dir / f"features_{d_a.isoformat()}.pkl"
        wn_vel_path = cfg.analysis_dir / f"wn_vel_{pair_id}.npy"
        wn_ang_path = cfg.analysis_dir / f"wn_ang_{pair_id}.npy"

        hs_a = grids[d_a]
        snow_surface = np.where(~np.isnan(dem) & ~np.isnan(hs_a),
                                dem + hs_a, fill_dem)

        # Terrain features on snow surface DEM
        if feat_path.exists():
            print(f"  Terrain features for {d_a}: cached")
        else:
            print(f"  Computing terrain features for {d_a}...")
            terrain = compute_terrain_features(snow_surface, cfg.target_resolution_m)
            with open(str(feat_path), 'wb') as f:
                pickle.dump(terrain, f)

        # WindNinja interpolated wind field for this period
        if wn_vel_path.exists() and wn_ang_path.exists():
            print(f"  WindNinja fields for {pair_id}: cached")
        else:
            meta = next(m for m in transport_meta if m['pair_id'] == pair_id)
            mean_spd = meta.get('wind_mean_speed') or 5.0
            mean_dir = meta.get('wind_mean_dir') or 270.0

            print(f"  WindNinja interpolation for {pair_id}: "
                  f"{mean_spd:.1f} m/s @ {mean_dir:.0f}deg...")
            vel_raw, ang_raw = interpolate_wind_field(
                wind_library, mean_spd, mean_dir)

            # Get wind transform from first library entry
            first_entry = next(iter(wind_library.values()))
            wind_transform = first_entry['transform']

            vel = resample_wind_to_dem(vel_raw, wind_transform,
                                        dem.shape, dem_transform)
            ang = resample_wind_to_dem(ang_raw, wind_transform,
                                        dem.shape, dem_transform)
            np.save(str(wn_vel_path), vel)
            np.save(str(wn_ang_path), ang)

    print("\nFeature computation complete.")


# =====================================================================
# Step 4: Train model with LOO-CV
# =====================================================================

def _load_period_data(cfg: ProjectConfig,
                      transport_meta: list,
                      dem: np.ndarray) -> tuple:
    """
    Load features, transport fields, and wind stats for all usable periods.

    Returns (period_data, skipped) where period_data is a list of dicts
    and skipped is a list of human-readable skip reasons.
    """
    period_data = []
    skipped = []

    for meta in transport_meta:
        pair_id = meta['pair_id']
        d_a = meta['date_a']

        if not meta.get('has_weather', True):
            skipped.append(f"{pair_id} (no weather data)")
            continue

        wind_speed = meta.get('wind_mean_speed')
        wind_dir = meta.get('wind_mean_dir')
        if wind_speed is None or wind_dir is None:
            skipped.append(f"{pair_id} (missing wind stats)")
            continue

        transport_path = cfg.analysis_dir / f"transport_smooth_{pair_id}.npy"
        if not transport_path.exists():
            skipped.append(f"{pair_id} (transport file missing)")
            continue
        transport = np.load(str(transport_path))

        feat_path = cfg.analysis_dir / f"features_{d_a}.pkl"
        if not feat_path.exists():
            skipped.append(f"{pair_id} (feature file missing)")
            continue
        with open(str(feat_path), 'rb') as f:
            terrain = pickle.load(f)

        wn_vel_path = cfg.analysis_dir / f"wn_vel_{pair_id}.npy"
        wn_ang_path = cfg.analysis_dir / f"wn_ang_{pair_id}.npy"
        if not wn_vel_path.exists() or not wn_ang_path.exists():
            skipped.append(f"{pair_id} (WindNinja fields missing)")
            continue
        wn_vel = np.load(str(wn_vel_path))
        wn_ang = np.load(str(wn_ang_path))

        valid = (~np.isnan(dem) & ~np.isnan(transport) &
                 ~np.isnan(wn_vel) & ~np.isnan(terrain.get('slope', dem)))
        n_valid = int(valid.sum())

        if n_valid < 100:
            skipped.append(f"{pair_id} (only {n_valid} valid cells)")
            continue

        period_data.append({
            'pair_id': pair_id,
            'meta': meta,
            'transport': transport,
            'terrain': terrain,
            'wn_vel': wn_vel,
            'wn_ang': wn_ang,
            'valid': valid,
        })

    return period_data, skipped


def _run_loo_cv(period_data: list) -> list:
    """Run leave-one-out cross-validation. Returns list of per-period metric dicts."""
    cv_results = []
    print("\nLeave-one-out cross-validation:")

    for hold_idx in range(len(period_data)):
        hold = period_data[hold_idx]
        train_periods = [p for i, p in enumerate(period_data) if i != hold_idx]

        X_parts, y_parts = [], []
        for p in train_periods:
            if p['valid'].sum() == 0:
                continue
            X, names = build_windninja_feature_array(p['terrain'], p['wn_vel'],
                                                        p['wn_ang'], p['valid'])
            y = p['transport'].ravel()[np.where(p['valid'].ravel())[0]]
            if len(y) > 0:
                X_parts.append(X)
                y_parts.append(y)

        if len(X_parts) == 0:
            print(f"  {hold['pair_id']}: SKIPPED (no valid training data)")
            cv_results.append({'pair_id': hold['pair_id'],
                               'rmse': np.nan, 'bias': np.nan,
                               'mae': np.nan, 'r': np.nan, 'n': 0})
            continue

        X_train = np.vstack(X_parts)
        y_train = np.concatenate(y_parts)
        model = train_transport_model(X_train, y_train)

        if hold['valid'].sum() == 0:
            print(f"  {hold['pair_id']}: SKIPPED (no valid cells in hold-out)")
            cv_results.append({'pair_id': hold['pair_id'],
                               'rmse': np.nan, 'bias': np.nan,
                               'mae': np.nan, 'r': np.nan, 'n': 0})
            continue

        pred_transport = predict_transport_wn(model, hold['terrain'], hold['wn_vel'],
                                               hold['wn_ang'], hold['valid'])
        metrics = validate_prediction(pred_transport, hold['transport'], hold['valid'])

        cv_results.append({
            'pair_id': hold['pair_id'],
            **{k: float(v) if isinstance(v, (np.floating, float)) else
               int(v) if isinstance(v, (np.integer, int)) else v
               for k, v in metrics.items()},
        })

        print(f"  {hold['pair_id']}: RMSE={metrics['rmse']*100:.1f}cm, "
              f"r={metrics['r']:.3f}, bias={metrics['bias']*100:.1f}cm")

    rmses = [r['rmse'] for r in cv_results if not np.isnan(r['rmse'])]
    rs = [r['r'] for r in cv_results if not np.isnan(r['r'])]
    print(f"\nLOO-CV Summary ({len(rmses)} periods):")
    print(f"  RMSE: mean={np.mean(rmses)*100:.1f}cm, "
          f"median={np.median(rmses)*100:.1f}cm")
    print(f"  r:    mean={np.mean(rs):.3f}, median={np.median(rs):.3f}")

    return cv_results


def step_train(cfg: ProjectConfig):
    """Train Random Forest on all pairs, with leave-one-out CV."""
    cfg.ensure_dirs()
    dem, _, _ = load_dem(cfg)
    transport_meta = load_transport_meta(cfg)

    print("Loading feature data for all periods...")
    period_data, skipped = _load_period_data(cfg, transport_meta, dem)

    if skipped:
        print(f"Skipped {len(skipped)} periods:")
        for s in skipped:
            print(f"    {s}")
    print(f"Using {len(period_data)} periods for training")

    cv_results = _run_loo_cv(period_data)

    with open(str(cfg.analysis_dir / "cv_results.json"), 'w') as f:
        json.dump(cv_results, f, indent=2)

    # Train final model on all data
    print("\nTraining final model on all data...")
    X_all, y_all, names = [], [], None
    for p in period_data:
        X, names = build_windninja_feature_array(p['terrain'], p['wn_vel'],
                                                    p['wn_ang'], p['valid'])
        y = p['transport'].ravel()[np.where(p['valid'].ravel())[0]]
        X_all.append(X)
        y_all.append(y)

    X_all = np.vstack(X_all)
    y_all = np.concatenate(y_all)
    print(f"  Training set: {X_all.shape[0]} samples, {X_all.shape[1]} features")

    final_model = train_transport_model(X_all, y_all)

    print(f"\n  Feature importance:")
    for name, imp in sorted(zip(names, final_model.feature_importances_),
                             key=lambda x: -x[1]):
        print(f"    {name:25s}: {imp:.3f}")

    model_path = cfg.analysis_dir / "transport_model.pkl"
    with open(str(model_path), 'wb') as f:
        pickle.dump({'model': final_model, 'feature_names': names}, f)
    print(f"\nModel saved to {model_path}")


def step_validate(cfg: ProjectConfig):
    """
    Run LOO-CV and print results without training or saving the final model.

    Requires the 'features' step to have been run. Useful for evaluating
    transport model skill without overwriting an existing trained model.
    """
    cfg.ensure_dirs()
    dem, _, _ = load_dem(cfg)
    transport_meta = load_transport_meta(cfg)

    print("Loading feature data for all periods...")
    period_data, skipped = _load_period_data(cfg, transport_meta, dem)

    if skipped:
        print(f"Skipped {len(skipped)} periods:")
        for s in skipped:
            print(f"    {s}")
    print(f"Using {len(period_data)} periods for validation")

    cv_results = _run_loo_cv(period_data)

    with open(str(cfg.analysis_dir / "cv_results.json"), 'w') as f:
        json.dump(cv_results, f, indent=2)
    print(f"\nCV results saved to {cfg.analysis_dir / 'cv_results.json'}")
    print("No model was trained or saved.")


# =====================================================================
# Step 5: Avalanche detection and correction
# =====================================================================

def avalanche_correction_path(cfg, pair_id: str, kind: str):
    """<kind>_<pair_id>.npy ('transport_corrected' or 'avalanche_dhs') if the
    avalanche step marked the period transport_corrected, else None.

    gap_fill used to apply these whenever the file existed. A period
    reclassified as no avalanche keeps its old arrays, so all 22 Little
    Professor periods were applied after Ron confirmed one avalanche. With
    no avalanche_events.json the file's existence still decides.
    """
    path = cfg.analysis_dir / f"{kind}_{pair_id}.npy"
    if not path.exists():
        return None
    meta_path = cfg.analysis_dir / "avalanche_events.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text()).get(pair_id, {})
        if not meta.get("transport_corrected", False):
            return None
    return path


# Drifting threshold at the summit station (m/s, hourly mean) and the share of
# the storm's peak 6 h drift below which the storm is over.
DRIFT_WIND_MS = 8.0
STORM_END_FRAC = 0.10


def wind_scour_time(wx: pd.DataFrame, t0: pd.Timestamp, t1: pd.Timestamp):
    """End of the strongest wind storm between two surveys, or None.

    The scour of an auto-detected wind_scour period was dated to the middle of
    the period. On 2026-12-19 -> 12-26 that was 12-22T12, two days before the
    storm that did it (12-24, 24 m/s), so snow that fell in between counted
    as fallen on the scoured surface. Drift goes as (VW - DRIFT_WIND_MS)^3 per
    hour, summed over 6 h blocks from t0 (SNOWPACK's profile grid, which a
    restart must sit on). The storm is the peak block and those after it
    above STORM_END_FRAC of the peak; the event is its end, at least one
    block before the survey. None without wind above the threshold.
    """
    step = pd.Timedelta(hours=6)
    vw = wx['VW'].loc[t0:t1]
    vw = vw[vw.index < t1]
    drift = ((vw - DRIFT_WIND_MS).clip(lower=0) ** 3).resample(
        step, origin=t0).sum()
    drift = drift[drift.index + 2 * step <= t1]
    if drift.empty or not drift.max() > 0:
        return None
    k = int(np.argmax(drift.values))
    while (k + 1 < len(drift)
           and drift.iloc[k + 1] >= STORM_END_FRAC * drift.max()):
        k += 1
    return drift.index[k] + step


def report_time(reports: list, t0: pd.Timestamp, t1: pd.Timestamp):
    """When a CAIC-reported avalanche ran, on SNOWPACK's 6 h grid, or None.

    The largest report's time (the earliest of equals), taken down to the grid
    a restart must sit on, and kept at least one step inside the period.
    Until 2026-12-29 a reported avalanche was dated mid-period: Widow's D1 of
    12-16 was cut on 12-15.
    """
    from fetch_avalanche_obs import _size_score
    step = pd.Timedelta(hours=6)
    dated = [r for r in reports if r.get('date_parsed')]
    if not dated or t1 - t0 < 2 * step:
        return None
    best = min(dated, key=lambda r: (-_size_score(r), r['date_parsed']))
    t = pd.Timestamp(best['date_parsed']).floor(step)
    return min(max(t, t0 + step), t1 - step)


def classify_period(has_crown: bool, is_known: bool,
                    known_label: str | None = None, caic_hit: bool = False):
    """(label, avalanche_path, reinit_needed) for one survey period.

    A known period keeps the label in the known-events file; one without a
    label is an avalanche, as every known period used to be. Before
    2026-10-27 the label was ignored: every known period became 'avalanche',
    and auto-detected periods are appended to that file, so on Little
    Professor all 22 periods came out 'avalanche' with a reinit (Ron: the
    only avalanche of the season is 2026-01-18). A known non-avalanche is
    neither transport-corrected nor reinitialised, crown or not. Unknown
    periods are unchanged: a crown takes the avalanche path whatever CAIC
    says, and every candidate gets a reinit.
    """
    if is_known:
        label = known_label or 'avalanche'
    else:
        label = 'avalanche' if caic_hit else 'wind_scour'
    manual_non_event = is_known and label != 'avalanche'
    return label, has_crown and not manual_non_event, not manual_non_event


def step_avalanche(cfg: ProjectConfig):
    """
    Classify inter-survey periods and correct transport fields.

    Classification (per start-zone frac_loss + crown detection):
      frac_loss = fraction of start-zone cells with ΔHS < -min_scour_depth_m

      if frac_loss < frac_loss_threshold (0.60) OR crown detected:
          → localized mass removal (avalanche or wind_scour)
          → label: "avalanche" if manual known_events or CAIC API obs match,
                   else "wind_scour"
      else:
          → settlement_melt — no reinit, no transport correction

    For avalanche (crown detected):
        - Correct transport field, save avalanche_dhs, export crown GeoJSON
        - reinit_needed = True, transport_corrected = True

    For wind_scour (no crown, but localized loss):
        - Export loss-cell GeoJSON (for cluster reinit target)
        - reinit_needed = True, transport_corrected = False
        - Transport field is NOT corrected (wind redistribution is real signal)

    Auto-detected events are appended to avalanche_events.json so they
    become known on subsequent runs.
    """
    cfg.ensure_dirs()

    from avalanche import (
        delineate_crown, load_known_events,
        separate_avalanche_from_wind
    )
    from snowpack_io import kml_to_mask
    from datetime import datetime as _dt, timedelta as _td

    dem, transform, crs = load_dem(cfg)
    transport_meta = load_transport_meta(cfg)
    valid_dem = ~np.isnan(dem)

    try:
        wx = load_weather(cfg)           # dates wind-scour periods
    except Exception as exc:
        wx = None
        print(f"  Weather not available ({exc}) — wind scour dated mid-period")

    # Start-zone mask for frac_loss
    start_zone_mask = kml_to_mask(cfg.start_zone_kml, dem.shape, transform)

    # Manual known events (manual label takes precedence over auto-detect)
    known_events = (load_known_events(str(cfg.avalanche_events_path))
                    if cfg.avalanche_events_path.exists() else [])
    known_periods = {ev.get('period') for ev in known_events}
    if known_events:
        print(f"Loaded {len(known_events)} known event(s) from "
              f"{cfg.avalanche_events_path.name}")
    else:
        print("No known events file — all events auto-detected")

    # One-shot CAIC API fetch for the full season date range
    all_caic_obs = []
    caic_by_period = {}
    try:
        from fetch_avalanche_obs import (
            fetch_observations, extract_observation, filter_to_boundary,
            map_to_survey_periods
        )
        all_dates = sorted(
            {m['date_a'] for m in transport_meta} |
            {m['date_b'] for m in transport_meta}
        )
        season_start = (_dt.strptime(all_dates[0],  '%Y-%m-%d')
                        - _td(days=cfg.caic_obs_window_days))
        season_end   = (_dt.strptime(all_dates[-1], '%Y-%m-%d')
                        + _td(days=cfg.caic_obs_window_days))
        # A replay must not see observations reported after its clock.
        _as_of = replay_as_of()
        if _as_of is not None and season_end > _as_of:
            season_end = _as_of
        raw_obs = fetch_observations(season_start, season_end)
        all_caic_obs = [extract_observation(r) for r in raw_obs]
        if cfg.boundary_kml.exists():
            all_caic_obs = filter_to_boundary(
                all_caic_obs, str(cfg.boundary_kml),
                buffer_m=cfg.caic_spatial_buffer_m)
        # One report, one period: the flight-to-flight interval it falls in.
        # Until 2026-12-29 each period took every report within
        # +-caic_obs_window_days, so one D1 on Sisters (12-19) made three
        # periods avalanches, and a Widow D1 of 12-16 landed on 12-19 -> 12-26.
        caic_by_period = map_to_survey_periods(
            all_caic_obs,
            [_dt.strptime(d, '%Y-%m-%d').date() for d in all_dates],
            cfg.flight_hour_utc)
        print(f"CAIC API: {len(all_caic_obs)} observations in study area")
        for _pid, _obs in caic_by_period.items():
            for _o in _obs:
                print(f"  report {_o.get('id')} ({_o.get('date')}) -> {_pid}")
    except Exception as exc:
        print(f"  CAIC API unavailable ({exc}) — auto events labeled 'wind_scour'")

    print(f"\nScanning {len(transport_meta)} periods...")
    period_results = {}
    corrected_periods = {}
    new_auto_events = []

    for meta in transport_meta:
        if not meta.get('has_weather', True):
            continue
        pair_id = meta['pair_id']
        d_a, d_b = meta['date_a'], meta['date_b']
        stn_dhs  = meta.get('stn_dhs') or 0

        hs_a_path = cfg.resampled_dir / f"hs_{d_a}.npy"
        hs_b_path = cfg.resampled_dir / f"hs_{d_b}.npy"
        if not hs_a_path.exists() or not hs_b_path.exists():
            continue

        hs_a = np.clip(np.load(str(hs_a_path)), 0, None)
        hs_b = np.clip(np.load(str(hs_b_path)), 0, None)
        dhs  = hs_b - hs_a

        # --- frac_loss ---
        valid_sz = start_zone_mask & ~np.isnan(hs_a) & ~np.isnan(hs_b)
        n_valid  = int(valid_sz.sum())
        frac_loss = (float(((dhs < -cfg.min_scour_depth_m) & valid_sz).sum()) / n_valid
                     if n_valid > 0 else 0.0)

        # --- Crown detection (always, regardless of frac_loss) ---
        regions   = delineate_crown(hs_a, hs_b, dem, stn_dhs)
        has_crown = bool(regions)

        # --- Classification ---
        is_known      = pair_id in known_periods
        crown_override = has_crown and frac_loss >= cfg.frac_loss_threshold
        is_candidate  = frac_loss < cfg.frac_loss_threshold or has_crown or is_known

        period_results[pair_id] = {
            'regions':   regions,
            'is_known':  is_known,
            'stn_dhs':   stn_dhs,
            'frac_loss': round(frac_loss, 3),
            'has_crown': has_crown,
        }

        if not is_candidate:
            print(f"  {pair_id}: settlement_melt  "
                  f"frac_loss={frac_loss:.2f}")
            continue

        # --- Determine label: known label, else CAIC lookup ---
        period_caic = [] if is_known else caic_by_period.get(pair_id, [])
        known_label = (next(ev for ev in known_events if ev.get('period') == pair_id)
                       .get('label') if is_known else None)
        label, avalanche_path, reinit_needed = classify_period(
            has_crown, is_known, known_label, bool(period_caic))

        override_note = " *** CROWN OVERRIDE (widespread) ***" if crown_override else ""
        known_note    = " *** KNOWN ***" if is_known else ""

        if has_crown:
            r = regions[0]
            print(f"  {pair_id}: {label}  frac_loss={frac_loss:.2f}  "
                  f"{len(regions)} region(s)  largest={r['n_cells']} cells "
                  f"(crown={r['n_crown_cells']}, flank={r['n_flank_cells']})"
                  f"{known_note}{override_note}")
        else:
            print(f"  {pair_id}: {label}  frac_loss={frac_loss:.2f}  "
                  f"no crown (wind_scour inferred){known_note}")

        # --- Mid-period timestamp (fallback for auto events) ---
        if is_known:
            known_ev = next(ev for ev in known_events if ev.get('period') == pair_id)
            event_ts = known_ev.get('timestamp', None)
        else:
            mid = (_dt.strptime(d_a, '%Y-%m-%d') +
                   (_dt.strptime(d_b, '%Y-%m-%d') -
                    _dt.strptime(d_a, '%Y-%m-%d')) / 2)
            event_ts = mid.strftime('%Y-%m-%dT12:00:00Z')
            hour = pd.Timedelta(hours=cfg.flight_hour_utc)
            if period_caic:
                told = report_time(period_caic, pd.Timestamp(d_a) + hour,
                                   pd.Timestamp(d_b) + hour)
                if told is not None:
                    event_ts = told.strftime('%Y-%m-%dT%H:%M:%SZ')
                print(f"    Avalanche dated {event_ts} "
                      f"({'CAIC report' if told is not None else 'mid-period'})")
            elif label == 'wind_scour':
                storm = (wind_scour_time(wx, pd.Timestamp(d_a) + hour,
                                         pd.Timestamp(d_b) + hour)
                         if wx is not None else None)
                if storm is not None:
                    event_ts = storm.strftime('%Y-%m-%dT%H:%M:%SZ')
                print(f"    Scour dated {event_ts} "
                      f"({'end of the strongest wind' if storm is not None else 'mid-period, no wind record'})")

        event_date_str = (pd.Timestamp(event_ts).strftime('%Y%m%d')
                         if event_ts else d_b.replace('-', ''))

        # === AVALANCHE path (crown detected, not labelled otherwise) ===
        if avalanche_path:
            combined_mask = np.zeros(dem.shape, dtype=bool)
            for r in regions:
                combined_mask |= r['mask']

            transport_path = cfg.analysis_dir / f"transport_smooth_{pair_id}.npy"
            if transport_path.exists():
                transport = np.load(str(transport_path))
                avy_dhs, corrected_transport = separate_avalanche_from_wind(
                    transport, combined_mask, valid_dem)
                np.save(str(cfg.analysis_dir / f"transport_corrected_{pair_id}.npy"),
                        corrected_transport)
                np.save(str(cfg.analysis_dir / f"avalanche_dhs_{pair_id}.npy"), avy_dhs)
                print(f"    → Transport corrected, {combined_mask.sum()} cells")

            corrected_periods[pair_id] = {
                'n_regions':           len(regions),
                'total_cells':         int(combined_mask.sum()),
                'total_volume_m3':     float(np.nansum(avy_dhs[combined_mask]))
                                       if transport_path.exists() else 0.0,
                'corrected':           True,
                'transport_corrected': True,
                'reinit_needed':       True,
                'event_timestamp':     event_ts,
                'label':               label,
                'frac_loss':           round(frac_loss, 3),
            }
            event_mask = combined_mask

        # === WIND SCOUR path (no crown, or a known non-avalanche) ===
        else:
            event_mask = (dhs < -cfg.min_scour_depth_m) & valid_sz
            corrected_periods[pair_id] = {
                'n_regions':           0,
                'total_cells':         int(event_mask.sum()),
                'total_volume_m3':     float(np.nansum(dhs[event_mask])),
                'corrected':           False,
                'transport_corrected': False,
                'reinit_needed':       reinit_needed,
                'event_timestamp':     event_ts,
                'label':               label if is_known else 'wind_scour',
                'frac_loss':           round(frac_loss, 3),
            }
            print(f"    → Loss mask: {event_mask.sum()} cells  [no transport correction]")

        # --- Export event GeoJSON (slope-namespaced; never into boundaries_dir,
        # which holds the observed polygons) ---
        cfg.event_masks_dir.mkdir(parents=True, exist_ok=True)
        gj_out = cfg.event_masks_dir / f"avalanche_release_area_{event_date_str}.geojson"
        if not gj_out.exists():
            _mask_to_geojson_wgs84(event_mask, transform, crs, gj_out)
            print(f"    → Event mask exported: {gj_out.name}")

        # --- Auto-append to avalanche_events.json ---
        if not is_known:
            new_auto_events.append({
                'period':    pair_id,
                'timestamp': event_ts,
                'label':     label,
                'size':      'unknown',
                'trigger':   'natural' if label == 'avalanche' else 'auto_detect',
                'source':    'auto_detect' + (' + CAIC API' if period_caic else ''),
                'frac_loss': round(frac_loss, 3),
                'n_regions': len(regions),
                'notes':     (f"Auto-detected. frac_loss={frac_loss:.2f}"
                              + override_note),
            })

    # --- Write outputs/analysis/avalanche_events.json ---
    avy_output = {}
    for pair_id, pr in period_results.items():
        if pair_id in corrected_periods:
            avy_output[pair_id] = corrected_periods[pair_id]
        else:
            avy_output[pair_id] = {
                'n_regions':   0,
                'corrected':   False,
                'reinit_needed': False,
                'frac_loss':   pr['frac_loss'],
                'label':       'settlement_melt',
            }

    with open(str(cfg.analysis_dir / "avalanche_events.json"), 'w') as f:
        json.dump(avy_output, f, indent=2)

    # --- Append new auto-events to data/boundaries/avalanche_events.json ---
    if new_auto_events:
        all_events = list(known_events) + new_auto_events
        with open(str(cfg.avalanche_events_path), 'w') as f:
            json.dump(all_events, f, indent=2)
        print(f"\n{len(new_auto_events)} new event(s) appended to "
              f"{cfg.avalanche_events_path.name}")

    n_corrected = sum(1 for v in avy_output.values() if v.get('corrected'))
    n_reinit    = sum(1 for v in avy_output.values() if v.get('reinit_needed'))
    print(f"\nAvalanche step complete: {n_corrected} transport correction(s), "
          f"{n_reinit} reinit candidate(s)")

    plot_avalanche_results(period_results, corrected_periods, dem, transform, cfg)


# =====================================================================
# Step 6: Build domain mask and cluster cells
# =====================================================================

def step_cluster(cfg: ProjectConfig):
    """Build domain mask from KML boundary, cluster cells by HS evolution."""
    cfg.ensure_dirs()

    from clustering import (
        build_domain_mask, build_survey_hs_matrix, cluster_cells,
        auto_select_n_clusters
    )

    dem, transform, crs = load_dem(cfg)

    print("Building domain mask...")
    domain_mask = build_domain_mask(
        dem, transform, crs,
        kml_path=str(cfg.boundary_kml),
        min_slope_deg=cfg.min_slope_deg,
        resolution=cfg.target_resolution_m,
    )

    mask_path = cfg.analysis_dir / "domain_mask.npy"
    np.save(str(mask_path), domain_mask)
    print(f"  Mask saved: {domain_mask.sum()} cells")

    print("\nClustering cells by HS evolution...")
    survey_grids = {}
    for npy in sorted(cfg.resampled_dir.glob("hs_*.npy")):
        date_str = npy.stem.replace("hs_", "")
        survey_grids[date_str] = np.load(str(npy))

    hs_matrix, cell_idx, survey_dates = build_survey_hs_matrix(
        survey_grids, domain_mask)
    print(f"  HS matrix: {hs_matrix.shape[0]} cells × {hs_matrix.shape[1]} surveys")

    n_clusters = cfg.n_clusters_override or auto_select_n_clusters(
        len(cell_idx), cfg.target_cells_per_cluster)
    cluster_map = cluster_cells(hs_matrix, cell_idx, dem.shape,
                                n_clusters=n_clusters,
                                max_cells_per_cluster=cfg.max_cells_per_cluster,
                                max_cluster_std_m=cfg.max_cluster_std_m,
                                n_pca_components=cfg.n_pca_components,
                                min_cluster_size=cfg.min_cluster_size)

    np.save(str(cfg.analysis_dir / "cluster_map.npy"), cluster_map)

    profile = {
        'driver': 'GTiff', 'dtype': 'int32', 'compress': 'lzw',
        'height': dem.shape[0], 'width': dem.shape[1], 'count': 1,
        'crs': crs, 'transform': transform, 'nodata': 0,
    }
    cluster_tif = cfg.analysis_dir / "cluster_map.tif"
    with rasterio.open(str(cluster_tif), 'w', **profile) as dst:
        dst.write(cluster_map, 1)

    cids = np.unique(cluster_map[cluster_map > 0])
    sizes = [int(np.sum(cluster_map == c)) for c in cids]
    print(f"\n  {len(cids)} clusters saved to {cluster_tif}")
    print(f"  Sizes: min={min(sizes)}, median={np.median(sizes):.0f}, max={max(sizes)}")

    plot_cluster_map(cluster_map, dem, transform, cids, sizes,
                     hs_matrix, cell_idx, survey_dates, cfg)
    plot_cluster_variability(cluster_map, dem, transform, survey_grids, cfg, cids)


# =====================================================================
# Step 7: Gap-fill
# =====================================================================

# A period's grids are keyed by the station's hours (wx.loc[t0:t1]), so they
# end at the survey hour only when the station record reaches it. Up to this
# many hours short (a station dropout, or a survey run that starts within
# hours of its flight) the last grid is held to the survey hour; further, the
# run stops with the reason. 12-03 Sisters stopped on a bare KeyError: the
# cache ended at 04:00 UTC, 14 h before the 18:00 survey, because the survey
# run fetched station data only after gap_fill (now it fetches first).
SURVEY_HOUR_MAX_GAP_H = 3


class StationGapError(RuntimeError):
    """The station record ends too long before a survey hour to gap-fill to it."""


def reach_survey_hour(grids: dict, t1: pd.Timestamp, pair_id: str = "",
                      max_gap_h: int = SURVEY_HOUR_MAX_GAP_H) -> dict:
    """``grids`` ending exactly at the survey hour ``t1``: unchanged when it is
    there; the last grid held hourly up to ``t1`` when the station record ends
    at most ``max_gap_h`` before it; else StationGapError."""
    if t1 in grids:
        return grids
    last = max((t for t in grids if t < t1), default=None)
    if last is None or t1 - last > pd.Timedelta(hours=max_gap_h):
        gap = f"{(t1 - last) / pd.Timedelta(hours=1):.0f} h before" if last is not None else "before"
        raise StationGapError(
            f"{pair_id}: station data ends at {last}, {gap} the survey hour {t1} "
            f"(limit {max_gap_h} h). Fetch station data (aws_ingest.py --toml ...) and rerun; "
            f"if the station is down, the survey has to wait for it.")
    out = dict(grids)
    for t in pd.date_range(last + pd.Timedelta(hours=1), t1, freq="h"):
        out[t] = grids[last]
    print(f"  WARNING: station data ends at {last}, {t1 - last} before the survey hour; "
          f"HS held at the {last} grid up to {t1}")
    return out


def step_gap_fill(cfg: ProjectConfig, use_model: bool = False,
                  station_only: bool = False):
    """Generate hourly HS grids between all surveys."""
    cfg.ensure_dirs()

    dem, _, _ = load_dem(cfg)
    transport_meta = load_transport_meta(cfg)
    wx = load_weather(cfg)

    model = None
    if use_model:
        model_path = cfg.analysis_dir / "transport_model.pkl"
        if model_path.exists():
            with open(str(model_path), 'rb') as f:
                model_data = pickle.load(f)
                model = model_data['model']
            print("Using trained RF model for transport prediction")
        else:
            print("No trained model found, using smoothed observed transport")
            use_model = False

    total_grids = 0
    all_metrics = []

    # Survey validity (survey_validity.py): clusters a survey is biased for
    # are carried forward from their last valid survey instead of being
    # pinned to it, and get no transport (fitted from the biased dHS) in
    # either pair the survey belongs to.
    from survey_validity import (compute_validity, write_validity,
                                 invalid_cells, carry_forward, fill_nodata)
    cluster_map = (np.load(str(cfg.cluster_map_path))
                   if cfg.cluster_map_path.exists() else None)
    validity = {}
    if cluster_map is not None:
        validity = compute_validity(
            {p.stem[3:]: np.load(str(p))
             for p in sorted(cfg.resampled_dir.glob("hs_*.npy"))}, cluster_map)
        write_validity(cfg.analysis_dir, validity)
        n_bad = sum(len(v) for v in validity.values())
        print(f"Survey validity: {n_bad} invalid cluster-surveys over "
              f"{len(validity)} surveys (worst: " + ", ".join(
                  f"{d} {len(v)}" for d, v in sorted(
                      validity.items(), key=lambda kv: -len(kv[1]))[:3]) + ")")
    else:
        print("Survey validity: no cluster map yet, surveys used as is")
    prev_end = None          # (date, predicted grid at that survey)

    if cfg.start_from_bare_ground:
        total_grids += _gap_fill_bare_ground(cfg, wx, cluster_map)

    for meta in transport_meta:
        pair_id = meta['pair_id']
        d_a = datetime.date.fromisoformat(meta['date_a'])
        d_b = datetime.date.fromisoformat(meta['date_b'])

        if not meta.get('has_weather', True):
            print(f"\nSkipping {pair_id}: no weather data coverage")
            continue

        print(f"\nGap-filling {pair_id}...")

        hs_a = np.load(str(cfg.resampled_dir / f"hs_{d_a.isoformat()}.npy"))
        hs_b = np.load(str(cfg.resampled_dir / f"hs_{d_b.isoformat()}.npy"))
        valid = ~np.isnan(dem) & ~np.isnan(hs_a) & ~np.isnan(hs_b)

        if use_model:
            feat_path   = cfg.analysis_dir / f"features_{d_a.isoformat()}.pkl"
            wn_vel_path = cfg.analysis_dir / f"wn_vel_{pair_id}.npy"
            wn_ang_path = cfg.analysis_dir / f"wn_ang_{pair_id}.npy"
            with open(str(feat_path), 'rb') as f:
                terrain = pickle.load(f)
            wn_vel = np.load(str(wn_vel_path))
            wn_ang = np.load(str(wn_ang_path))
            transport = predict_transport_wn(model, terrain, wn_vel, wn_ang, valid)
        else:
            corrected_path = avalanche_correction_path(cfg, pair_id, "transport_corrected")
            smooth_path = cfg.analysis_dir / f"transport_smooth_{pair_id}.npy"
            if corrected_path is not None:
                transport = np.load(str(corrected_path))
                print(f"  Using avalanche-corrected transport")
            else:
                transport = np.load(str(smooth_path))

        t0 = pd.Timestamp(datetime.datetime.combine(d_a, datetime.time(cfg.flight_hour_utc)))
        t1 = pd.Timestamp(datetime.datetime.combine(d_b, datetime.time(cfg.flight_hour_utc)))
        stn_hs = wx.loc[t0:t1, 'HS'] / 100.0  # cm → m
        wind_speed = wx.loc[t0:t1, 'VW']

        if len(stn_hs) < 2:
            print(f"  Insufficient station data ({len(stn_hs)} hours), skipping")
            continue

        inv_a = inv_b = np.zeros(hs_a.shape, dtype=bool)
        if cluster_map is not None:
            inv_a = invalid_cells(cluster_map, validity.get(d_a.isoformat(), []))
            inv_b = invalid_cells(cluster_map, validity.get(d_b.isoformat(), []))
            prev = prev_end[1] if prev_end is not None and prev_end[0] == d_a else None
            hs_a, transport = carry_forward(
                hs_a, None if station_only else transport, inv_a, inv_b, prev)
            if inv_a.any() or inv_b.any():
                print(f"  Invalid survey clusters: {len(validity.get(d_a.isoformat(), []))} "
                      f"at start (carried forward), "
                      f"{len(validity.get(d_b.isoformat(), []))} at end; "
                      f"their transport set to station-only")

        if cluster_map is not None:
            # After `valid` (taken from the raw surveys) and carry_forward.
            hs_a, n_med, n_near = fill_nodata(hs_a, cluster_map)
            if n_med or n_near:
                print(f"  No-data start cells filled: {n_med} with their "
                      f"cluster median, {n_near} from the nearest valid cell")

        if station_only:
            grids = gap_fill_station_only(hs_a, stn_hs, valid)
        else:
            grids = gap_fill_period(hs_a, transport, stn_hs, wind_speed, valid)

        avy_path = avalanche_correction_path(cfg, pair_id, "avalanche_dhs")
        if avy_path is not None:
            from avalanche import apply_avalanche_event
            avy_dhs = np.where(inv_a | inv_b, 0.0, np.load(str(avy_path)))
            event_ts = t0 + (t1 - t0) / 2
            avy_meta_path = cfg.analysis_dir / "avalanche_events.json"
            if avy_meta_path.exists():
                with open(str(avy_meta_path)) as f:
                    avy_meta = json.load(f)
                if pair_id in avy_meta and 'event_timestamp' in avy_meta[pair_id]:
                    loaded_ts = pd.Timestamp(avy_meta[pair_id]['event_timestamp'])
                    event_ts = loaded_ts.tz_localize(None) if loaded_ts.tzinfo else loaded_ts
            grids = apply_avalanche_event(grids, avy_dhs, event_ts, valid)
            # The same HS-loss step is applied for every listed period the
            # events file marks transport_corrected, avalanche or wind_scour;
            # only an avalanche also gets a reinit. "avalanche event" here
            # misread a wind-scour period as an avalanche.
            print(f"  Applied the period's HS-loss correction (avalanche_dhs; "
                  f"avalanche or wind scour, see the events file) at {event_ts}")

        grids = reach_survey_hour(grids, t1, pair_id)
        pred_end = grids[t1]
        prev_end = (d_b, pred_end)
        metrics = validate_prediction(pred_end, hs_b, valid & ~inv_b)
        metrics.update({
            'pair_id': pair_id,
            'date_a': d_a.isoformat(),
            'date_b': d_b.isoformat(),
            'stn_dhs': float(meta.get('stn_dhs', 0) or 0),
            'n_hours': len(grids),
            'pred': pred_end,
            'obs': hs_b,
            'valid': valid & ~inv_b,
        })
        all_metrics.append(metrics)

        print(f"  {len(grids)} hours, endpoint RMSE={metrics['rmse']*100:.1f}cm, "
              f"r={metrics['r']:.3f}")

        out_path = cfg.grids_dir / f"hourly_{pair_id}.npz"
        timestamps = list(grids.keys())
        grid_stack = np.stack([grids[ts] for ts in timestamps])
        np.savez_compressed(str(out_path),
                            grids=grid_stack,
                            timestamps=np.array([str(ts) for ts in timestamps]))
        total_grids += len(grids)
        print(f"  Saved to {out_path}")

    print(f"\nGap-fill complete. {total_grids} total hourly grids.")

    if all_metrics:
        plot_gap_fill_validation(all_metrics, cfg)


BOOTSTRAP_GRID_GLOB = "hourly_*__bootstrap.npz"


def bare_ground_start_ts(cfg: ProjectConfig) -> pd.Timestamp:
    """The first hour of a bare-ground season: season_start, 00:00 UTC."""
    if cfg.season_start is None:
        raise ValueError("[snowpack] season_start is not set in the slope TOML")
    return pd.Timestamp(cfg.season_start)


def _gap_fill_bare_ground(cfg: ProjectConfig, wx: pd.DataFrame,
                          cluster_map) -> int:
    """gap_fill's segment from season_start (bare ground) to the season's
    first survey (spatial_model.gap_fill_from_bare_ground). It replaces the
    station-only grids that season_start.py bootstrap wrote before any
    survey existed. Returns the number of hourly grids written (0 when the
    season has no survey yet).
    """
    from survey_validity import fill_nodata
    t0 = bare_ground_start_ts(cfg)
    surveys = discover_surveys(cfg)
    if not surveys:
        print("\nBare-ground segment: no survey this season yet; "
              "the bootstrap grids stay")
        return 0
    d1 = surveys[0][0]
    t1 = pd.Timestamp(datetime.datetime.combine(d1, datetime.time(cfg.flight_hour_utc)))
    if t1 <= t0:
        raise ValueError(f"first survey {t1} is not after season_start {t0}")
    hs_1 = np.load(str(cfg.resampled_dir / f"hs_{d1.isoformat()}.npy"))
    if cluster_map is not None:
        hs_1, _, _ = fill_nodata(hs_1, cluster_map)
    stn = wx.loc[t0:t1, 'HS'] / 100.0           # cm -> m
    if len(stn) < 2 or stn.index[0] > t0 + pd.Timedelta(hours=1) \
            or stn.index[-1] < t1 - pd.Timedelta(hours=1):
        raise ValueError(f"station HS covers {stn.index.min()} .. {stn.index.max()}, "
                         f"not the bare-ground segment {t0} .. {t1}")
    if stn.iloc[0] > 0.05:
        print(f"  WARNING: station HS is {100 * stn.iloc[0]:.0f} cm at season_start "
              f"{t0}; the segment assumes bare ground there")
    grids, rule = gap_fill_from_bare_ground(hs_1, stn)
    pair_id = f"{t0.date().isoformat()}__{d1.isoformat()}"
    print(f"\nBare-ground segment {pair_id}: {len(grids)} hours, ramp from "
          f"{rule}, station HS {100 * stn.iloc[0]:.0f} -> {100 * stn.iloc[-1]:.0f} cm")
    out_path = cfg.grids_dir / f"hourly_{pair_id}.npz"
    timestamps = list(grids.keys())
    np.savez_compressed(str(out_path),
                        grids=np.stack([grids[ts] for ts in timestamps]),
                        timestamps=np.array([str(ts) for ts in timestamps]))
    print(f"  Saved to {out_path}")
    for stale in cfg.grids_dir.glob(BOOTSTRAP_GRID_GLOB):
        stale.unlink()
        print(f"  Removed the pre-survey bootstrap grids {stale.name}")
    return len(grids)


# =====================================================================
# Step 8: Write SMET files
# =====================================================================

# A refill sample is 6-hourly; this much slack at either end of the SMET
# period is the interpolation reach, not missing coverage.
REFILL_SLACK = pd.Timedelta(hours=6)


class RefillError(RuntimeError):
    """The NWP refill cannot supply the SMET period."""


def refill_source(cfg: ProjectConfig) -> Path:
    """The NWP refill SMET: the slope's WRF-forced SMET for its season.

    It is the same file nwp_ingest reads (config.resolve_wrf_smet), so a
    change in the forecast archive breaks both at once with one thing to fix.
    It used to be data/weather/refill.smet, a hand copy of this file taken
    once (first 805 rows byte-identical; the last 13 were frozen forecast),
    which a new season would silently outrun.
    """
    path = cfg.wrf_smet_file
    if path is None:
        raise RefillError("no [wrf] wrf_smet_file in the slope TOML: the SMET step needs "
                          "the WRF-forced SMET to add the NWP-only fields (run install.py)")
    # The CAIC run deletes and rebuilds this file every morning; wait out the
    # rebuild rather than fail the survey (nwp_ingest.wait_for_wrf).
    from nwp_ingest import wait_for_wrf
    why = wait_for_wrf(Path(path))
    if why is not None:
        raise RefillError(f"WRF refill SMET not usable: {why}. Check [wrf] fcst_base_dir / "
                          f"wrf_zone / wrf_grid_id and the season (from [snowpack] season_start, "
                          f"or [wrf] season)")
    return Path(path)


def check_refill_covers(refill_df: pd.DataFrame, start, end, path) -> None:
    """Refuse a refill that does not span [start, end]: outside its range the
    augmentation writes nodata and gap filling does nothing, and SNOWPACK runs
    on it without complaint."""
    have = (refill_df.index.min(), refill_df.index.max())
    if have[0] > start + REFILL_SLACK or have[1] < end - REFILL_SLACK:
        raise RefillError(f"WRF refill {path} covers {have[0]} .. {have[1]}, "
                          f"but the SMETs run {start} .. {end}")


def step_smet(cfg: ProjectConfig, since: Optional[pd.Timestamp] = None):
    """Generate per-cluster SMET forcing files from hourly grids + saved clusters.

    since: rewrite only the rows from this time on and keep each file's
    earlier rows (smet_writer.build_cluster_smet). A survey tick passes the
    previous survey: rows before it do not change when a new survey
    arrives, and the survey cycle restarts SNOWPACK from it. A file that
    cannot be spliced (missing, different header, rows not reaching
    `since`) is written whole. None writes every file whole.
    """
    cfg.ensure_dirs()
    refill_path = refill_source(cfg)    # fail before the SMETs are written, not after

    from clustering import compute_cluster_representatives

    dem, transform, crs = load_dem(cfg)
    wx = load_weather(cfg)

    fill_dem = np.where(np.isnan(dem), np.nanmean(dem), dem)
    dy, dx = np.gradient(fill_dem, cfg.target_resolution_m)
    slope = np.degrees(np.arctan(np.sqrt(dx**2 + dy**2)))
    aspect = np.degrees(np.arctan2(-dx, dy)) % 360

    cluster_path = cfg.analysis_dir / "cluster_map.npy"
    if not cluster_path.exists():
        print("ERROR: No cluster map found. Run 'cluster' step first.")
        return
    cluster_map = np.load(str(cluster_path))
    cids = np.unique(cluster_map[cluster_map > 0])
    print(f"Loaded cluster map: {len(cids)} clusters")

    print("Loading hourly grids...")
    grid_files = sorted(cfg.grids_dir.glob("hourly_*.npz"))
    if not grid_files:
        print("ERROR: No hourly grid files. Run 'gap_fill' first.")
        return

    all_timestamps = []
    all_grids = []
    seen = set()

    for gf in grid_files:
        data = np.load(str(gf))
        timestamps = [str(ts) for ts in data['timestamps']]
        grids = data['grids']
        for t_idx, ts_str in enumerate(timestamps):
            if ts_str in seen:
                continue
            seen.add(ts_str)
            all_timestamps.append(pd.Timestamp(ts_str))
            all_grids.append(grids[t_idx])

    sort_idx = np.argsort(all_timestamps)
    all_timestamps = [all_timestamps[i] for i in sort_idx]
    grid_stack = np.stack([all_grids[i] for i in sort_idx])
    del all_grids

    print(f"  {len(all_timestamps)} timesteps")

    print("Computing cluster representative HS series...")
    representatives = compute_cluster_representatives(
        cluster_map, grid_stack, all_timestamps)
    del grid_stack

    wx_forcing = wx.reindex(pd.DatetimeIndex(all_timestamps),
                            method='nearest',
                            tolerance=pd.Timedelta(hours=1))

    try:
        from pyproj import Transformer
        transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        has_proj = True
    except ImportError:
        print("  WARNING: pyproj not installed, using UTM coords")
        has_proj = False

    smet_dir = cfg.smet_dir
    smet_dir.mkdir(parents=True, exist_ok=True)

    # --- NWP refill (refill_source; it is required): augmentation and gap
    # fill happen in the same pass, so check its coverage before any write ---
    from smet_writer import read_smet
    refill_header, refill_df = read_smet(str(refill_path))
    check_refill_covers(refill_df, all_timestamps[0], all_timestamps[-1], refill_path)

    tasks = []
    for cid, rep in representatives.items():
        cr, cc = rep['centroid_row'], rep['centroid_col']
        ri = max(0, min(int(round(cr)), dem.shape[0] - 1))
        ci = max(0, min(int(round(cc)), dem.shape[1] - 1))

        cell_easting = transform[2] + cc * transform[0]
        cell_northing = transform[5] + cr * transform[4]
        cell_alt = (float(dem[ri, ci]) if not np.isnan(dem[ri, ci])
                    else float(np.nanmean(dem)))

        if has_proj:
            lon, lat = transformer.transform(cell_easting, cell_northing)
        else:
            lat, lon = cell_northing, cell_easting

        cell_config = StationConfig(
            station_id=f"cluster_{cid:04d}",
            station_name=f"cluster_{cid}_n{rep['n_cells']}",
            latitude=lat,
            longitude=lon,
            altitude_m=cell_alt,
            slope_angle=float(slope[ri, ci]),
            slope_azi=float(aspect[ri, ci]),
            tz_offset=0,
        )
        out_path = smet_dir / f"{cell_config.station_id}.smet"
        tasks.append((str(out_path), cell_config, rep['hs_series'], since))

    # Clusters are independent files, so they write in parallel. fork shares
    # the weather and refill frames with the workers instead of pickling them
    # once per cluster.
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    from config import SMET_WORKERS
    with ProcessPoolExecutor(
            max_workers=SMET_WORKERS, mp_context=mp.get_context('fork'),
            initializer=_init_smet_worker,
            initargs=(wx_forcing, all_timestamps, refill_header, refill_df)) as pool:
        results = list(pool.map(_write_cluster_smet, tasks, chunksize=16))

    sizes = [r['n_cells'] for r in representatives.values()]
    n_domain = int(np.sum(cluster_map > 0))
    n_spliced = sum(r['spliced'] for r in results)
    print(f"\n{len(representatives)} SMET files written to {smet_dir} "
          f"({SMET_WORKERS} workers)")
    if since is not None:
        print(f"  From {since:%Y-%m-%dT%H:%M} only: {n_spliced} spliced, "
              f"{len(results) - n_spliced} written whole")
    print(f"  Coverage: {sum(sizes)} / {n_domain} domain cells")
    print(f"  Cluster sizes: min={min(sizes)}, median={np.median(sizes):.0f}, "
          f"max={max(sizes)}")

    added_fields = next((r['added'] for r in results if r['added']), None)
    print(f"\nAugmented from {refill_path.name}:")
    if added_fields:
        n_augmented = sum(1 for r in results if r['added'])
        print(f"  {n_augmented} files augmented, "
              f"{len(added_fields)} fields added: {', '.join(added_fields)}")
    else:
        print("  No new fields to add (all refill fields already present).")
    print(f"Filled SMET gaps from {refill_path.name} (max 48h):")
    print(f"  Rows inserted: {sum(r['n_rows_inserted'] for r in results)}, "
          f"cells filled: {sum(r['n_rows_filled'] for r in results)}")


_SMET_WORKER: dict = {}


def _init_smet_worker(wx_forcing, timestamps, refill_header, refill_df):
    _SMET_WORKER.update(wx_forcing=wx_forcing, timestamps=timestamps,
                        refill_header=refill_header, refill_df=refill_df)


def _write_cluster_smet(task) -> dict:
    """Build one cluster's SMET: weather forcing + its representative HS."""
    from smet_writer import build_cluster_smet
    out_path, cell_config, hs_series, since = task
    w = _SMET_WORKER
    cell_df = w['wx_forcing'].copy()
    cell_df['HS'] = pd.Series(hs_series * 100.0, index=w['timestamps'])
    cell_df['HS'] = cell_df['HS'].interpolate(method='time').bfill().ffill()
    return build_cluster_smet(cell_df, out_path, cell_config,
                              w['refill_header'], w['refill_df'],
                              max_gap_hours=48, since=since)


# =====================================================================
# Step: reinit — Post-avalanche SNOWPACK reinitialization
# =====================================================================

def _reinit_single(cfg, args, event_date, event_time, date_before,
                    date_after, snapshot_date, release_geojson):
    """Run reinit for one event. Shared by single-event and multi-event paths."""
    from reinitialize_snowpack import run_reinit
    run_reinit(
        cfg=cfg,
        date_before=date_before,
        date_after=date_after,
        event_date=event_date,
        event_time=event_time,
        snapshot_date=snapshot_date,
        release_geojson=release_geojson,
        kernel_size=getattr(args, 'kernel_size_reinit', 7),
        threshold_sigma=getattr(args, 'threshold_sigma_reinit', 1.2),
        dry_run=getattr(args, 'reinit_dry_run', False),
        no_backup=getattr(args, 'reinit_no_backup', False),
    )


def step_reinit(cfg: ProjectConfig):
    """
    Scour release cluster .sno files after detected avalanche event(s).

    Single-event mode (default):
      Uses --event-date, --date-before, --date-after from CLI.

    Multi-event mode (--all-events):
      Reads outputs/analysis/avalanche_events.json and reruns all
      corrected events in chronological order.  For each event,
      uses the corresponding avalanche_release_area_{YYYYMMDD}.geojson
      if it exists (written by step_avalanche), else falls back to
      auto-detection.
    """
    args = cfg._reinit_args

    if getattr(args, 'all_events', False):
        avy_path = cfg.analysis_dir / "avalanche_events.json"
        if not avy_path.exists():
            print("ERROR: avalanche_events.json not found. Run 'avalanche' step first.")
            return

        with open(avy_path) as f:
            avy_events = json.load(f)

        corrected = sorted(
            [(pid, ev) for pid, ev in avy_events.items()
             if ev.get('reinit_needed', ev.get('corrected', False))],
            key=lambda x: x[1].get('event_timestamp', ''),
        )
        if not corrected:
            print("No reinit_needed events found in avalanche_events.json.")
            return

        print(f"Multi-event reinit: {len(corrected)} event(s)")
        for pair_id, ev in corrected:
            d_a, d_b = pair_id.split('__')
            event_ts   = ev.get('event_timestamp', '')
            if event_ts:
                ts = pd.Timestamp(event_ts)
                event_date = ts.strftime('%Y-%m-%d')
                event_time = ts.strftime('%H:%M:%S')
            else:
                event_date = d_b
                event_time = '12:00:00'

            gj_path = cfg.event_mask_for(pd.Timestamp(event_date))
            release_geojson = str(gj_path) if gj_path else None

            print(f"\n  Event {pair_id}  ({event_date} {event_time})"
                  + (f"  GeoJSON: {gj_path.name}" if release_geojson else
                     "  (auto-detect)"))
            _reinit_single(
                cfg, args,
                event_date=event_date,
                event_time=event_time,
                date_before=d_a,
                date_after=d_b,
                snapshot_date=event_date,
                release_geojson=release_geojson,
            )
    else:
        _reinit_single(
            cfg, args,
            event_date=args.event_date,
            event_time=getattr(args, 'event_time', '12:00:00'),
            date_before=args.date_before,
            date_after=args.date_after,
            snapshot_date=args.snapshot_date,
            release_geojson=getattr(args, 'release_geojson', None),
        )


# =====================================================================
# CLI
# =====================================================================

STEPS = {
    'resample':       step_resample,
    'transport':      step_transport,
    'features':       step_features,
    'train':          step_train,
    'avalanche':      step_avalanche,
    'cluster':        step_cluster,
    'gap_fill':       step_gap_fill,
    'cluster_update': None,   # survey-driven; dispatched specially (needs args)
    'smet':           step_smet,
    'reinit':         step_reinit,
}

# Canonical execution order for 'all'.
# 'reinit' and 'cluster_update' are NOT in ALL_STEPS — both are event/survey-
# driven and are invoked explicitly, not as part of a routine full run.
# 'features' and 'train' (WindNinja + RF transport) are experimental and
# unused; see the module docstring. A fresh deployment has no wind library,
# so including them would also crash the first full run.
ALL_STEPS = ['resample', 'transport', 'avalanche', 'cluster', 'gap_fill', 'smet']
EXPERIMENTAL_STEPS = ('features', 'train', 'validate')


def main():
    parser = argparse.ArgumentParser(
        description="Distributed SNOWPACK forcing generation pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('step',
                        choices=list(STEPS.keys()) + ['all', 'validate'],
                        help="Pipeline step to run")
    parser.add_argument('--project-dir', type=str, default='.',
                        help="Project root directory (default: current dir)")
    parser.add_argument('--use-model', action='store_true',
                        help="EXPERIMENTAL, unused: gap-fill with the WindNinja/RF transport "
                             "model (default: smoothed observed transport)")
    parser.add_argument('--station-only', action='store_true',
                        help="Gap-fill using station dHS only — no spatial transport")

    # cluster_update step arguments
    parser.add_argument('--split-rel-frac', type=float, default=0.10,
                        help='Relative HS std threshold for splitting '
                             '(fraction of median HS, default 0.10)')
    parser.add_argument('--split-min-abs', type=float, default=0.03,
                        help='Minimum absolute split threshold in metres '
                             '(noise floor, default 0.03)')
    parser.add_argument('--split-max-abs', type=float, default=0.12,
                        help='Maximum absolute split threshold in metres '
                             '(cap, default 0.12)')

    # reinit step arguments
    parser.add_argument('--event-date', default='2026-01-18',
                        help="Avalanche event date YYYY-MM-DD (reinit step)")
    parser.add_argument('--event-time', default='12:00:00',
                        help="Event time UTC HH:MM:SS (reinit step)")
    parser.add_argument('--date-before', default='2026-01-14',
                        help="Pre-event survey date (reinit step)")
    parser.add_argument('--date-after', default='2026-01-20',
                        help="Post-event survey date (reinit step)")
    parser.add_argument('--snapshot-date', default='2026-01-18',
                        help="SNOWPACK snapshot for slab thickness (reinit step)")
    parser.add_argument('--release-geojson', default=None,
                        help="Pre-drawn release GeoJSON (reinit step, "
                             "bypasses auto-detection)")
    parser.add_argument('--kernel-size-reinit', type=int, default=7,
                        help="Min-kernel filter size (reinit step)")
    parser.add_argument('--threshold-sigma-reinit', type=float, default=1.2,
                        help="Min-kernel threshold sigma (reinit step)")
    parser.add_argument('--reinit-dry-run', action='store_true',
                        help="Show what reinit would do without writing")
    parser.add_argument('--reinit-no-backup', action='store_true',
                        help="Skip .sno.bak backup files (reinit step)")
    parser.add_argument('--all-events', action='store_true',
                        help="Reinit all corrected events from avalanche_events.json "
                             "(ignores --event-date/--date-before/--date-after)")
    parser.add_argument('--toml', default=None,
                        help="Path to slope_config.toml; overrides --project-dir when provided")
    parser.add_argument('--since-survey-anchor', action='store_true',
                        help="smet: rewrite only the rows from the survey anchor "
                             "(the previous survey) on, keeping the earlier rows. "
                             "Without it every file is written whole.")

    args = parser.parse_args()

    if args.toml:
        cfg = ProjectConfig.from_toml(args.toml)
    else:
        cfg = ProjectConfig(project_dir=Path(args.project_dir))

    if args.step in EXPERIMENTAL_STEPS or args.use_model:
        print("NOTE: WindNinja/RF transport is experimental and not used "
              "operationally (see forcing_pipeline.py docstring).")

    if args.step == 'all':
        for step_name in ALL_STEPS:
            print(f"\n{'='*60}")
            print(f"  STEP: {step_name}")
            print(f"{'='*60}")
            if step_name == 'gap_fill':
                step_gap_fill(cfg, use_model=args.use_model,
                              station_only=args.station_only)
            else:
                STEPS[step_name](cfg)
    elif args.step == 'validate':
        step_validate(cfg)
    elif args.step == 'gap_fill':
        step_gap_fill(cfg, use_model=args.use_model,
                      station_only=args.station_only)
    elif args.step == 'cluster_update':
        from cluster_update import step_cluster_update
        step_cluster_update(cfg, args)
    elif args.step == 'smet':
        since = None
        if args.since_survey_anchor:
            from snowpack_cycle import read_survey_anchor, CycleError
            try:
                since = read_survey_anchor(cfg)
            except CycleError as exc:
                print(f"  {exc}\n  -> writing every SMET whole")
        step_smet(cfg, since=since)
    elif args.step == 'reinit':
        # Stash args on cfg for step_reinit to access
        cfg._reinit_args = args
        step_reinit(cfg)
    else:
        STEPS[args.step](cfg)


if __name__ == '__main__':
    main()
    