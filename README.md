# avachain — UAS-driven avalanche model chain

**From snow depth to runout probability for highway avalanche operations**
Ron, Ryan, Valerie, Snook et al.

avachain turns drone snow-height surveys and weather data into a daily forecast
of how likely an avalanche is to reach US-6 at Loveland Pass, Colorado:

UAS survey → snow height → distributed SNOWPACK → release areas (Meloche et al.
2025) → com1DFA runout → probability of reaching the road.

It runs every night on three slopes. The release and runout models were
calibrated to one event, the 18 January 2026 D2 skier-triggered slab avalanche at Little
Professor. Agreement with that event is a regression test, not evidence of skill.

| Slope | Name in the code | Clusters | Triggers |
|---|---|---|---|
| Little Professor | `Professor_PTC` | 6 565 | model, plus a separate explosive-shot set |
| Widow | `Widow` | 9 092 | model |
| Seven Sisters | `Sisters` | about 5 100 | shot locations only |

`little_prof*` slopes are the 2025-26 development and replay set-ups.

**The operational model is locked for 2026-27** (tag `ops-2026-27`). Fixes to
operations may change; release physics and calibration change only by an
explicit decision. See `CLAUDE.md`, *Season lock*.

---

## What runs by itself

Times are Mountain time. Everything is started by cron from the deployed tree,
`/home/avachain/code/avachain`.

| When | What |
|---|---|
| Every 10 min | **Survey producer**: checks S3 for new flights, runs ODM, checks and delivers snow height |
| Every 10 min | **Survey run**, per slope: starts when a new survey is delivered |
| 22:00 / 22:10 / 22:20 | **Nightly run** for Sisters / Professor / Widow: weather, SNOWPACK, release areas for 3 days, runout for today |
| 23:45 | Runout for days 2 and 3 |
| 03:15 (Widow 05:15) | Alert if today's report is missing |
| 08:15 | Alert if any of the three days is missing |

Failures are emailed. The recipients are kept outside the repo.

**What to look at**
- **Runout reports:** one page links every slope's latest report. Each report
  shows the date of the most recent survey, the probability of reaching the
  road for each day, and how much that depends on the trigger.
- **Profile map:** https://nwp.mtnweather.info/ron/snowpack_pro/live/ shows the
  live SNOWPACK profile of every cluster. Snow heights on the map date from the
  last run.

---

## Pipeline

### 1. Survey to snow height (`survey_producer.py`)

Reads the drone photos from S3, builds the snow surface with OpenDroneMap,
places it in the ground model's frame and subtracts the bare ground. Professor
and Widow are one flight. A delivered survey is
`YYMMDD_<slope>_snowHeight.tif` plus a marker: READY, RUNNING, then DONE or
FAILED.

- **Height correction** (`survey_tilt.py`, live since 2026-12-30): Professor
  and Widow surveys are corrected with bare rock, plus treetops on Professor.
  With too little visible rock the survey is delivered uncorrected.
- **Checks that stop a survey** (`survey_check.py`): wrong height frame, low
  coverage, or a change since the last survey that the weather cannot explain.
- **Grade** (`survey_grade.py`): GOOD, REVIEW or REJECT. **Report only**: a
  poor grade is emailed, but the survey is still used.

Full description: [`docs/survey_producer.md`](docs/survey_producer.md).

### 2. Forcing (`forcing_pipeline.py`)

Turns surveys and station data into one SMET weather file per cluster.

| Step | What it does |
|---|---|
| `resample` | Surveys and ground model to a 1 m grid |
| `transport`, `features`, `train`, `cluster` | Set-up steps: transport features, clusters |
| `avalanche` | Labels each period between surveys: `avalanche`, `wind_scour` or none |
| `gap_fill` | Hourly snow height between surveys, from the station and the observed change |
| `smet` | Writes the SMET files |
| `cluster_update`, `reinit`, `validate` | Cluster updates, snow cuts, checks |

- **Between surveys** the daily run extends the SMETs with station data
  (`smet_append.py`). It never writes past a gap of more than 3 hours.
- **Station outages** (`station_fill.py`) are filled for up to 96 hours: weather
  from WRF, snow-height changes from a SNOTEL.
- **Units:** SMET files hold °C, percent and centimetres. The SNOWPACK store
  holds metres.

### 3. SNOWPACK (`snowpack_cycle.py`)

Runs SNOWPACK for every cluster, restarting from the last saved state, and adds
the result to `slope_snowpack.zarr`.

- **Observed pass:** follows the measured snow height to the last observation.
- **Forecast pass:** the next 66 hours, driven by WRF precipitation, because
  WRF has no snow height. It has its own SMETs and config.
- **At a new survey** the run goes back to the previous survey, makes any snow
  cut, and continues to the present.
- **Snow cuts** (`reinitialize_snowpack.py`): in a labelled wind-scour or
  avalanche period, a cluster is cut only down to the surveyed height, less any
  snow the station gained since. A cluster without a valid survey reading is
  not cut.
- **Missing snow arrives late:** when a survey shows more snow than the model,
  SNOWPACK adds it only once the air is humid enough for snowfall. It can then
  arrive all at once, dated days after it fell.

A season starts from bare ground: [`docs/season_start.md`](docs/season_start.md).

**Avalanche events.** The labels in the events file are the ground truth. For
2025-26 on Little Professor the only avalanche is 2026-01-18.

### 4. Release areas (`analysis_pipeline.py`)

| Step | What it does |
|---|---|
| `zarr_build` | Builds the SNOWPACK store |
| `analyze` | Snowpack features for all start-zone clusters |
| `scenarios` | Release polygons and depth rasters for com1DFA |
| `forecast` | `analyze` and `scenarios` for each forecast day (the operational step) |

See *Release geometry* and *Scenario ensemble* below. Finished sets go to the
runout through a checked hand-off folder (`handoff.py`).

### 5. Runout (`runout_step.py`, `runout/`)

Runs AvaFrame com1DFA for each scenario, stacks the results into a probability
of reach, and publishes the report.

- Friction is `samosATSmall` with τ₀ = 150 Pa, fitted to the Jan 18 runout.
- `runout/` is a separate project with its own environment, because AvaFrame
  and xsnow need different numpy versions. avachain calls it as a subprocess.
- One runout runs at a time on the host, with at most 4 simulations at once.
- Identical releases run once. Near-identical ones share two runs. The
  probabilities still count every scenario.

Guide: [`runout/docs/USER_GUIDE.md`](runout/docs/USER_GUIDE.md).

### Known limits

- **One calibration event.** Widow and Sisters use Little Professor's values.
- **False alarms:** the model finds triggers on all ten tested days without an
  avalanche.
- **Sisters runouts go too far** compared with what is observed, most likely
  because the modelled releases are too deep.
- **Shallow wind slabs are missed:** only the basal weak layer is considered.
- **Survey height:** even corrected, an error of a few tenths of a metre can
  look like a snow change.

The backlog is in [`docs/TODO.md`](docs/TODO.md).

---

## Running it by hand

```bash
source .venv/bin/activate

# After a new survey (what the survey run does)
./run_little_prof.sh --snapshot 2026-01-17

# Between surveys (what the nightly run does)
./run_daily_little_prof.sh

# Full rebuild: new DEM, first setup, or major config change
./run_full_pipeline.sh

# Season rebuild with the Jan 18 avalanche (two SNOWPACK passes)
./run_full_pipeline.sh --clean --keep-cluster-map --reinit \
    --event-date 2026-01-18 --date-before 2026-01-14 --date-after 2026-01-20

# One analysis step
python src/avachain/analysis_pipeline.py scenarios \
    --toml slopes/little_prof/slope_config.toml \
    --snapshot-date 2026-01-17 --n-triggers 5

# Tests (about 1 600)
python -m pytest tests/ -q
```

Always pass `--toml`: without it a step uses the default slope's paths.

`install.py` writes each operational slope's own scripts
(`run_<slope>.sh`, `run_daily_<slope>.sh`), so they are in the deployed tree
and not in git.

---

## Adding a slope

Each slope is one file, `slopes/<slope>/slope_config.toml`. `install.py` reads
it to create the folders, find the closest WRF grid cell, and write the
SNOWPACK configs, run scripts and cron file.

```bash
cp slopes/template/slope_config.toml slopes/<your_slope>/slope_config.toml
$EDITOR slopes/<your_slope>/slope_config.toml
python install.py --slope <your_slope>
python install.py --list      # all configured slopes
```

Guide: [`docs/new_slope_setup.md`](docs/new_slope_setup.md). Deployment:
[`docs/deployment.md`](docs/deployment.md).

---

## Repository layout

```
src/avachain/
    survey_producer.py, survey_tilt.py,     # drone photos → checked snow height
      survey_check.py, survey_grade.py,
      rock_check.py
    forcing_pipeline.py, spatial_model.py,  # surveys + weather → SMET files
      smet_writer.py, smet_append.py
    aws_ingest.py, station_fill.py,         # station and forecast weather
      nwp_ingest.py, wrf_archive.py
    snowpack_cycle.py, snowpack_io.py,      # SNOWPACK runs, store, snow cuts
      reinitialize_snowpack.py, season_start.py
    analysis_pipeline.py, release_geometry.py,   # release areas and scenarios
      snowpack_analysis.py, arrest_indices.py, scenario_writer.py
    handoff.py, runout_step.py              # release → runout
    report_hub.py, profile_map.py,          # web pages, alerts, season records
      alerts.py, metrics.py
    config.py                               # paths and settings from the slope TOML
    model_params.py                         # every release-model parameter and switch
runout/          # com1DFA runs, probability of reach, report (own environment)
slopes/          # one slope_config.toml per slope, survey_producer.toml, template/
scripts/         # one-off analysis and calibration scripts
data/            # small boundary and validation files for the development slope
docs/            # method, deployment and operating documents
tests/
install.py, run_*.sh
```

Outputs go to `outputs/<slope>/` in a development checkout. The deployment
keeps `data/`, `work/`, `handoff/`, `outputs/` and `logs/` under
`/home/avachain`, as set in each slope's TOML.

---

## Release geometry

The release-area model is the same as the standalone reference implementation
in `~/avalanche-release-areas`. Its `docs/release_area_methods.md` is the full
method write-up. For 2026-27 the two are compared at the tag `ops-2026-27`.

Every parameter and switch is in `src/avachain/model_params.py`. Calibrated
values are per slope, in the TOML's `[calibration]`. All three operational
slopes run calibration 2026-11-17.1: facet knockdown 0.75, τ_g/τ_p floor 0.65,
no distance caps, shear-mode crack lines, and the downslope slide on.

**Trigger selection** (`analysis_pipeline.py scenarios`). Start-zone clusters
pass a filter chain, then a ranking:
1. τ_g ≥ 40 Pa, mean slope ≥ Stauchwall + 2° (31°), Sk38 < 1.
2. Slab thickness 0.3–2.0 m.
3. The slab tensile gate, S_t ≥ 1. At the trigger, σ_t is also capped by the
   slab's fracture toughness.
4. Elevation ≥ the median of the survivors.
5. Π₁ ≥ the median of the survivors.
6. Rank by Sk38 (ties by r_c), and take the top `n_triggers` (5 on
   Professor and Widow).

Steps 4–6 are relative, so a trigger is always returned unless steps 1–3
leave nothing.

**No candidate (thin early-season pack).** When steps 1–3 leave nothing, the
triggers are the slope's explosive-control shot locations,
`[scenarios] explosive_trigger_points` ([lat, lon] WGS84). Each one is the
cluster under the point on the current map (or the footprint seed, below),
and they take equal weight. Before 2026-11-04 this case raised `ValueError`
and failed the survey. A pool in which no candidate has an Sk38 counts as
no candidate too. At first snow `analyze` writes a features CSV with only
`hs`/`group`, because no profile has a weak layer yet. Until 2026-11-20 that
failed the forecast day with `KeyError: ['sk38_min']` (Sisters cycle
2026-11-20, all three days), and an all-NaN Sk38 published an empty model set.

**Shot locations only (`[scenarios] shot_locations_only`, off by default; on
for Sisters).** The model set triggers at every shot location and nowhere
else, on every day. There are no initiation gates (steps 1–3), no elevation
or Π₁ filter, no ranking and no `n_triggers` cap. The shots take equal weight
and keep the rectangle fallback of any model set. `trigger_source` is
`"shot_locations"`. CLI: `--[no-]shot-locations-only`. With no shot points
configured it prints a WARNING and uses the whole start zone.

**Shot footprint (`[scenarios] shot_radius_m`, 0 by default; 10 m for
Sisters).** A cluster is about 3 × 3 m (median 10 px at 1 m on Sisters), far
smaller than the area a big charge loads. With a radius above 0, each shot
triggers at the *seed* of its footprint. The footprint is the shot's cluster
plus every start-zone cluster whose centroid lies within the radius of the
shot point. The seed is the footprint cluster with the lowest r_c (`rc_wl`; 0
means the weak layer cannot carry the slab), then the highest Π₁, then the
nearest. A footprint with no features keeps the shot's cluster. This is trigger
selection only (`analysis_pipeline._shot_trigger_clusters`): the release model
is unchanged. It applies wherever the shot points are triggers: the
no-candidate fallback, `shot_locations_only`, and the forced-shot set, so all
of them start from the same seeds. Two shots that pick one seed give one
trigger. CLI: `--shot-radius-m`. On the Jan 18 fixture at 10 m every Professor
shot moves (25–31 clusters per footprint).

**Forced shots (`[scenarios] force_explosive_triggers`, off by default).**
Every run also publishes a second set at `<date>/shots[/T_n]`, with a trigger
at every shot location. A shot always initiates, so it skips the
initiation gates (steps 1–6). It still goes through everything that decides
propagation: the slab tensile gate, the BFS arrest, the start-zone and
Stauchwall clip, and the 0.10 m depth floor. There is **no rectangle
fallback**, so a shot that does not propagate releases nothing.
`metadata.json` → `shot_outcomes` gives each shot's result and the reason
(`slab_tensile`, `no_propagation`, `no_arrest_indices`). Each shot holds
1/N of the probability over its size × depth grid, and nothing is
renormalised. The share of shots that do not release is `p_no_release`, so
P(reach) is per shot fired, not conditional on release. Each `params.json`
carries `ensemble_weight_total = 1.0`, and the runout divides by that instead
of by the sum of the weights. The model set is unchanged. On by default for
Professor_PTC.

**A path with no explosive-control shot points** (`explosive_trigger_points =
[]`, the template default) runs on model triggers only:
- **Days with model candidates:** unchanged. The model set is built and run
  as usual.
- **Days with no model candidate:** there is nothing to fall back to. The
  set publishes as `status: "no_scenarios"` and the run ends DONE. The
  runout report gives the reason: no snowpack cluster met the trigger
  criteria, and no shot locations are configured.
- **`force_explosive_triggers = true` with no points:** no `shots/` set is
  built and no shot runout runs. `scenarios` prints a WARNING saying so.
  The model set and its runout are not affected.

The forced-shot run follows from whether the release side published a shot
set. `runout_step` needs no setting of its own.
`runout_step.py` runs the shot sets as a second runout after the model run,
under the same lock. That run has its own tree (`<work_dir>/shots/`) and web
folder (`<publish_root>/shots/forecasts/<path>/`). Its report is titled
"… — explosive shots", and a caveat says the probabilities are per shot fired.

**Release depth floor.** Any scenario, whatever its trigger, whose release
holds < 0.10 m of snow on average is dropped (`MIN_RELEASE_DEPTH_M`). If
nothing is left, an empty set is published (`status: "no_scenarios"`) and the
run ends DONE. That is the model's "no release" answer. On a thin, patchy pack
a model trigger with a real slab can still give a near-empty polygon: on
2025-11-30, slabs of 0.68 and 1.11 m gave rectangles averaging 0.01–0.03 m.
No Jan 18 scenario comes near the floor (shallowest 0.79 m of 150).

**Physics-based BFS model.** A deterministic flood-fill from each trigger
through the k = 8 cluster neighbour graph. It arrests on:
- the directional Meloche A_ca test (`USE_MELOCHE_ARREST`, on since
  2026-10-23);
- the slab tensile gate S_t = σ_t / (3ρg·r_c²/h) < 1 (Schweizer et al. 2014,
  `USE_SLAB_TENSILE_GATE`, on since 2026-10-27). σ_t is Jamieson & Johnston
  (1990) with a grain-class facet knockdown;
- the Stauchwall: a cluster whose **mean** slope is below 29°;
- τ_g < 350 Pa, or τ_g/τ_p below the calibrated floor;
- slab thickness below 0.3 m;
- the start-zone boundary, and the distance caps where they are on (off on the
  operational slopes).

After the flood-fill, slab crack lines (crown and flanks) can cut off part of
the area, and ground too gentle to be pushed by the slab above is dropped
(`USE_SLAB_CRACK_LINES`, `USE_DOWNSLOPE_SLIDE`). `CLAUDE.md` lists every switch
with its measured effect.

`MAX_BFS_CLUSTERS` = 2000 is a safety cap, not physics. CLI
`--no-slab-tensile-gate` and `--stauchwall-deg` override the defaults, and the
slope TOML's `[scenarios] stauchwall_deg` wins over the module constant.

**Validation and scoring.** The Jan 18 target is the survey-derived release
polygon `data/validation/avalanche_release_area_20260118.geojson` (5 810 m²),
wired through `[paths] validation_dir`. `src/avachain/event_scoring.py` sums
the scenario weights per pixel into P(pixel in release | release). It scores
event days by Brier skill and AUC, and no-event days by predicted area:

```bash
python src/avachain/event_scoring.py --toml slopes/little_prof/slope_config.toml \
    --scen-dir outputs/little_prof/scenarios/2026-01-18/<tag> --date 2026-01-18
```

**Probabilistic boundary model** (experimental, not used in operations) — logistic regression trained on labeled cluster-pair
transitions from observed events. Produces P(arrest) at each boundary. Improves with
each new event. Currently trained on Jan 18 only (ROC-AUC 0.64).

See `docs/release_area_geometry.md` for full method documentation.

---

## Scenario ensemble

The scenario ensemble spans three independent axes:

| Axis | What it changes | CLI flag |
|------|----------------|----------|
| Trigger location | Where the crack nucleates (different Sk38, A_ca, position) | `--n-triggers` |
| Size factor | How far the crack propagates (scales the distance caps, so no effect where they are off) | `--size-factors` |
| Depth percentile | How much snow in the release (scales depth raster) | `--depth-pcts` |

Each scenario produces a release polygon + depth raster + params.json for com1DFA.
Scenarios are probability-weighted (inverse Sk38 × log-normal size × P50-dominant depth;
shot-location triggers take equal weight).

**Density** (`density.json`, `params.json` `rho_kgm3`) is the median
`slab_density` of the clusters inside that scenario's release polygon, or
280 kg/m³ when none of them has one. It used to come from the observed release
area, so it was NaN on every day without an observed avalanche, and runout passes
it straight to com1DFA. This is a deliberate divergence from the standalone,
which uses the trigger cluster's density.

`metadata.json` and the handoff `manifest.json` record `trigger_source`:
`"model"`, `"explosive_fallback"`, `"shot_locations"` (`shot_locations_only`),
or `"explosive_forced"` in the forced-shot set. For an empty set the runout
report gives the reason in those terms. A shot set that builds no release
area says "no release area could be built at the N explosive-control shot
locations", instead of the old generic sentence. The manifest's `status` is `"ok"` or
`"no_scenarios"`.

**Forecast days.** With `[scenarios] forecast_days` (3 on the operational slopes) the run
scripts call `analysis_pipeline forecast`. It runs analyze + scenarios for
T_0..T_2 at `[scenarios] snapshot_hour_utc` (18 UTC), each from the observed
or the NWP forecast store. T_2 is clamped to the WRF outlook's end, and the
sets go to `<scenarios_dir>/<date>/T_n/`. Without `snapshot_hour_utc`, one run
keeps the historical read times (features 00:00, depth 12:00, scour 18:00 of
the date), which the Jan 18 validation uses.

Output structure (one per set; under `<date>/T_n/` for forecast days):

```
<scenarios_dir>/YYYY-MM-DD/[T_n/]
    metadata.json
    trigger_locations.geojson
    scenario_weights.json
    summary.csv
    scenarios/
        scenario_001/
            release.geojson       # EPSG:6342
            depth.tif             # float32, NaN outside release
            depth.asc + depth.prj # AvaFrame legacy format
            density.json
            params.json           # density, scour_depth_m, scenario_probability, ...
```

---

## Key parameters

| Parameter | Symbol | Source | Typical range |
|-----------|--------|--------|---------------|
| WL peak shear strength | τ_p | SNOWPACK `shear_strength` (kPa) | 1.5–3.5 kPa |
| WL shear strength gradient | θ | neighbor cluster pairs | 10–50 Pa/m |
| Slab elastic modulus | E | 0.93·ρ^2.8 Pa (van Herwijnen et al. 2016 Eq. 8, `E_RELATION = 'vanherwijnen2016'`) | 6–11 MPa (Jan 18 start zone, P5–P95) |
| Slab tensile strength (A_ca_brittle) | σ_t | (ρ/300)^1.4 × 5 kPa (project relation, no published source) | 3–7 kPa |
| Slab tensile strength (tensile gate) | σ_t | 79.7 (ρ/917)^2.39 kPa per layer (Jamieson & Johnston 1990) × facet knockdown, thickness-averaged | 2–6 kPa |
| Slab tensile support | S_t | σ_t / (3ρg·r_c²/h); arrest when < 1 | — |
| Elastic length | Λ | √(E'·h·D_wl/G_wl) | 2–5 m |
| Gravitational shear stress | τ_g | ρ·g·h·sinψ | 200–600 Pa |
| Crack arrest length | A_ca | L_t·Π₁·√(σ_t/τ_g) | 50–500 m |
| Runout bed friction | τ₀ | `samosATSmall`, fitted to the Jan 18 runout | 150 Pa |

Fixed parameters: G_wl = 0.2 MPa, δ = 1, ν = 0.3, ϕ = 27°.

---

## Dependencies

- **Python:** two uv environments, `.venv` for avachain and `runout/.venv` for
  AvaFrame. `install.py` builds the second one.
- **SNOWPACK:** the binary set in the slope TOML's `[snowpack]`.
- **ODM:** a NodeODM server, plus the separate `uas_pipeline` repository for
  photo selection. Only the survey producer needs them.
- **AWS CLI:** to read flights from S3.

---

## Documentation

| Document | Description |
|----------|-------------|
| `docs/survey_producer.md` | The survey producer: steps, timing, height correction, checks, emails, what to do when a survey is held |
| `docs/new_slope_setup.md` | Step-by-step guide for adding and running a new slope |
| `docs/season_start.md` | Starting a season from bare ground: clusters (carry or terrain), bootstrap, first survey, NWP forecast pass, thin-day shot-location triggers, rehearsal results |
| `docs/deployment.md` | The /home/avachain deployment: layout, survey markers, handoff sets, what each part reads and writes, setup and open items (copied to `/home/avachain/README.md`) |
| `runout/docs/USER_GUIDE.md` | The runout side: running a forecast, reading the products |
| `docs/release_area_geometry.md` | Release area method: BFS model, probabilistic model, validation |
| `~/avalanche-release-areas/docs/release_area_methods.md` | Full release-area method (reference implementation): trigger selection, arrest, tensile gate, Stauchwall, Jan 18 results |
| `docs/results_energy_mode.md` | Path-energy arrest experiments (non-default `--arrest-mode energy`) |
| `CLAUDE.md` | Conventions, feature flags and known traps |
| `docs/clustering_methods.md` | Clustering algorithm, quality metrics, group comparison |
| `docs/TODO.md` | Prioritized task list |

---

## References

- Meloche et al. (2025). Modeling Crack Arrest in Snow Slab Avalanches — Toward
  Estimating Avalanche Release Sizes. *JGR Earth Surface*, 130, e2025JF008470.
  doi:10.1029/2025JF008470
- Gaume et al. (2015). Influence of weak layer heterogeneity and slab properties
  on slab tensile failure propensity and avalanche release area.
  *The Cryosphere*, 9, 795–804. doi:10.5194/tc-9-795-2015
- Guillet et al. (2023). A Depth-Averaged Material Point Method for Shallow
  Landslides: Applications to Snow Slab Avalanche Release. *JGR Earth Surface*.
- van Herwijnen et al. (2016). Estimating the effective elastic modulus and
  specific fracture energy of snowpack layers from field experiments.
  *Journal of Glaciology*, 62(236).
- Reiweger et al. (2010). Load-controlled test apparatus for snow.
  *Cold Regions Science and Technology*, 62(2-3).
- Jamieson & Johnston (1990). In-situ tensile tests of snowpack layers.
  *Journal of Glaciology*, 36(122), 102–106.
- Schweizer, Reuter, van Herwijnen, Gauthier & Jamieson (2014). On how the
  tensile strength of the slab affects crack propagation propensity.
  *Proc. ISSW 2014*, Banff.
- Perzl (2007). Stauchwall threshold. JRC report.
- Veitinger et al. (2016). Stauchwall / start zone delineation.
