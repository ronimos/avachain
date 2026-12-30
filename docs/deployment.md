# /home/avachain — how the chain fits together

This tree is the operational deployment of **avachain** for highway avalanche
operations on US-6 (Loveland Pass, CDOT). It takes UAS snow-depth surveys and
weather and produces probabilistic avalanche runout for each survey and each day:

```
 UAS survey ──► SNOWPACK ──► release areas ──► runout (com1DFA) ──► forecast
 (snow height)  (per cluster)  (scenario set)    (exceedance)         (products)
```

This file covers the **interfaces**: which part owns which directory, which
files cross from one part to the next, how a part knows its input is complete,
and what has to be in place for the chain to run. The physics and the code are
documented in the repo at `code/avachain/README.md` and `code/avachain/CLAUDE.md`.

The source of this file is `docs/deployment.md` in the repo; `/home/avachain/README.md`
is a copy of it. Edit the repo copy and copy it over.

One run serves one **path**, meaning one slope. Its name is the survey producer's
path token, which is also used for the folders, scripts and logs. Today the only
path is `Professor_PTC` (Little Professor; the dev tree calls it `little_prof`).
Wherever `<path>` appears below, read it as that token.

---

## 1. Layout and ownership

```
/home/avachain/
  code/avachain/                  the repo (git; dev = active, main = operational)
  data/                           EXTERNAL ARRIVALS — the pipeline never writes here,
    surveys/snow_height/<path>/     except to rename survey markers (§2.1)
    static/<path>/                DEM, boundary + start-zone KML, mapped crowns, validation/
    weather/                      archived station CSV
  work/                           PRIVATE working files, one subtree per part
    snowpack/<path>/              SMET, .sno, .pro, Zarr store, hourly grids, resampled surveys,
                                  avalanche_events.json
    weather/                      station cache (<station>.parquet)
    release/<path>/               cluster map, feature CSVs, analysis, event masks
    runout/<path>/                com1DFA run directories
  handoff/<path>/                 THE ONLY PLACE PARTS EXCHANGE FILES
    release/<date>/<horizon>/     scenario sets: release → runout
    runout/<date>/<horizon>/      runout sets: runout → forecast (planned)
  outputs/<path>/                 products: forecasts, plots, verification
  logs/<path>/                    one log per run, plus cron_<path>.log
  scratch/{ron,val}/              personal; nothing operational reads it
```

Rules:

1. **A part reads only `data/`, its own `work/` subtree, and `handoff/` sets
   addressed to it.** It never reads another part's `work/`. If a downstream
   part needs a file, the producer publishes it to `handoff/`.
2. **Only the producer writes a handoff set; only the consumer reads it.**
   For example, release never writes under `handoff/<path>/runout/`.
3. **`data/` is for things that come from outside the chain.** The one
   exception is the survey marker rename (§2.1). Files the pipeline edits, such
   as `avalanche_events.json`, which the avalanche step appends to, live in
   `work/`.

Every path the code uses comes from one file, the slope TOML at
`code/avachain/slopes/<path>/slope_config.toml`. All paths in it are absolute.
To see where a deployment actually reads and writes:

```bash
cd /home/avachain/code/avachain && source .venv/bin/activate
python src/avachain/config.py --print-paths --toml slopes/Professor_PTC/slope_config.toml
```

The shell scripts take their paths from the same output (`AVA_*` variables),
so nothing in a script hardcodes a directory.

**Permissions.** The tree is a setgid group tree: `val:caic`, `drwxrwsr-x`.
Anything that writes here, whether a person, a script or cron, needs
`umask 002`. Otherwise the other account cannot rerun or clean up after it.
The crontab line `install.py` prints already starts with `umask 002;`.

---

## 2. The interfaces

### 2.0 Flights → snow height: the ODM survey producer

Plain-language description (steps, timing, checks, alerts): [survey_producer.md](survey_producer.md).

Since 2026-11-30 (Ron) the snow height is produced on this host by
`src/avachain/survey_producer.py` with ODM, replacing SiteScan. Its settings
are in `slopes/survey_producer.toml`; each path's own TOML names its S3 site and
flight group (`[survey_producer]`). It delivers exactly the files of §2.1, so
the chain side did not change.

```
S3 caic-survey-data/avachain/raw/<YYMMDD>_<site>_<sz|full>_rtk/   (Ryan uploads: JPGs + DJI MRK/OBS/NAV/RTK)
  │ poll: every 10 min (cron), quiet for 20 min, MRK/OBS complete
  ▼
work/survey_producer/flights/<folder>/{images,gnss}/          download
  │ process: wait 60 min for the group's other site, then one ODM job
  │ (NodeODM, one at a time on the host), never started 21:00–05:00
  ▼
work/survey_producer/groups/<YYMMDD>_<group>/                 ODM DSM, frame shift, QA
  │ deliver: raw DSM − ground DEM per path, survey_check, then READY
  ▼
data/surveys/snow_height/<path>/YYMMDD_<path>_snowHeight.{tif,READY}   → §2.1
```

- **Flight groups.** Professor and Widow are flown together and processed as
  one ODM job (`profwidow`); the Sisters are their own group.
- **When a flight is picked up.** There is no "upload done" object, so a folder
  counts as uploaded once nothing in it has changed for `[poll] quiet_minutes`
  (20). Every photo segment needs its MRK with one line per photo and its OBS;
  an incomplete folder waits one more quiet period, then is processed anyway
  with an alert. A group starts `group_wait_minutes` (60) after its last
  download, so the other site's flight joins the same job; no ODM job starts
  inside the nightly window (21:00–05:00 local), a running one finishes. From
  Ryan's last file to `READY` is therefore about 2–2.5 h by day; the slope's
  survey run then starts within 10 min (§3).
- **Georeferencing: the RTK base frame** (Ron, 2026-12-01). From 2026-11-29
  Ryan's base sits on one surveyed point per site, with NAD83(2011)
  coordinates, but the drone's photo positions come out in ITRF (WGS84) at the
  flight epoch. The producer skips the CORS PPK and moves the DSM by the frame
  difference (pyproj time-dependent Helmert at the flight date, about
  E −1.36 / N +0.49 / U −0.84 m; `[rtk_base.<group>]`). Where the path has
  fixed structures (Sisters) their measured shift is used and checked against
  the frame difference. Above 0.5 m the survey is held, not delivered, and an
  alert goes out (Ron, 2026-12-03): either the structure fit is off or the base
  moved / the app changed frame, and only a person can tell which. On 12-03
  Sisters, 4 structures put N 0.68 m off the frame and the delivered survey read
  ~0 m of snow; `survey_check` cannot see an offset that small. Professor/Widow have no structures yet: the frame shift is
  delivered unchecked. Every READY body and group record carries the shift.
- **Gates.** A failed per-DSM QA check, or a `survey_check` FAIL on the raw
  difference (frame, coverage, or change since the previous survey against
  the station), puts the group on hold with an alert instead of delivering. A
  person then decides: `deliver --force-hold "reason"` (QA), `deliver
  --force-check "reason"` (a real change beyond the limits; writes `.ACCEPT`
  for the chain), or `resolve --skip "reason"`. Dates in `[process] review_dates` are processed
  but always held. Surveys are delivered oldest first per path.
- **GCP targets, record only** (Ron, 2026-12-01). After ODM the GCP finder
  looks for the fall-2026 survey targets in the photos, and each one it finds
  is stored as delivered DSM minus surveyed height (READY body
  `gcp_checkpoints`, group record `gcp_check`). It never alerts, holds or
  controls ODM: on 11/29 it found 2–6 targets per flight and they read
  −1.4 to +0.4 m on DSMs the structures confirm to ~0.1 m (small targets on
  boulders, smoothed in the snow DSM). The record shows over the coming flights
  whether each target's offset is stable enough to detect a change.
- **Bare-rock check** (Ron, 2026-12-28; `rock_check.py`, `[rock_check.<group>]`).
  On fixed sites where rock stays exposed, the rock is found in the flight's own
  orthophoto and the delivered DSM is compared with the ground model there. It
  should read about 0 m. Over `warn_m` (median over a slope's sites) it mails a
  warning; the record goes in the READY body and group record. It never holds or
  corrects a survey. By hand: `rock_check.py --config
  slopes/survey_producer.toml --group 261226_profwidow`.
- **Height correction** (Ron, 2026-12-28; `survey_tilt.py`, `[survey_tilt.<group>]`).
  Professor/Widow surveys sit up to ~1 m too high and unevenly. After ODM each
  slope gets its own fit (one height or a tilt) through bare rock, and on Professor
  treetops, and its snow height is made from the corrected copy. A fit outside
  its limits is still used and marked `uncertain` (Ron, 2026-12-30: correct every
  survey); a slope with too little rock is delivered as measured. The
  record (READY body and group record `survey_tilt`) says which and why. A failure
  never stops a delivery. The DSM in S3 stays as measured. `deliver --no-tilt`
  leaves it out. **Two surveys are only comparable when both are corrected or
  neither is**: a corrected survey after an uncorrected one reads the old error as
  snow loss.
- **Survey grade** (Ron, 2026-12-30; `survey_grade.py`). REPORT ONLY: `GOOD`,
  `REVIEW` or `REJECT` per slope, from the start zone's lumpy and below-ground
  shares, the bare-rock height and the change against the station. The worst
  measure sets it; the limits and where they come from are in the module's
  docstring. It goes in the READY body (`survey_grade`), the group record and the
  log, and anything but `GOOD` is mailed. Nothing reads it: a `REJECT` survey is
  still delivered and used. By hand, for every survey of a slope:
  `survey_grade.py --toml slopes/Widow/slope_config.toml`.
- **Cleanup.** Photos and ODM intermediates are deleted 7 days after the chain
  marks every path's survey `DONE` (S3 keeps the photos; the DSM, orthophoto,
  QA and deliveries stay).

**On cron** (Ron, 2026-12-01). `run_survey_producer.sh` runs poll → process →
cleanup every 10 min, around the clock, from the deployed tree, as `ron` (whose
AWS profile it uses). `install.py --survey-producer` writes the cron file from
the TOML's `[cron]`; install it like the slopes' (§3):

```bash
python install.py --survey-producer
sudo install -m 644 -o root -g root /home/avachain/cron/avachain-survey_producer /etc/cron.d/avachain-survey_producer
```

It takes `flock -n` on `logs/survey_producer/.cron_survey_producer.lock`, so a
tick still downloading makes the next one skip; the detached ODM job does not
hold that lock. The script puts `/usr/local/bin` (the `aws` CLI) on cron's
PATH. A failing step alerts once per failing spell, not every tick. Logs:
`logs/survey_producer/cron_survey_producer.log` (ticks) and
`work/survey_producer/groups/<id>/run.log` (ODM and delivery). State:

```bash
python src/avachain/survey_producer.py --config slopes/survey_producer.toml status
```

### 2.1 Survey → chain (survey processing → snowpack)

**The producer delivers two files in `data/surveys/snow_height/<path>/`:**

```
YYMMDD_<path>_snowHeight.tif      snow height raster, metres, EPSG:6342
YYMMDD_<path>_snowHeight.READY    marker, written AFTER the TIF is complete
```

**Snow height is snow DSM − ground DEM, and both must be in one frame.**
Since 2026-11-07 (Ron) the frame is NAD83(2011) / UTM 13N with NAD83(2011)
**ellipsoidal** heights, no geoid. A USGS 3DEP check showed every DEM in the
series was already ellipsoidal, whatever its NAVD88 tag said. At Little
Professor the geoid separation is −12.42 m (GEOID18), so a snow DSM with a
geoid applied, differenced against the ellipsoidal ground, reads about 12 m
of snow everywhere. For each survey the producer:

The producer (§2.0 below) keeps it that way: the snow DSM is in NAD83(2011)
UTM 13N with ellipsoidal heights, the same as the ground DEM, it is differenced
against the path's current ground DEM (`static/<path>/terrain/…-ellipsoid.tif`),
never against last season's surfaces or 3DEP, and any change in how the drone
is positioned (base point, app setting, receiver) needs a new `[rtk_base]` entry
before it is trusted.

**The chain checks this on every survey** (`survey_check.py`, Step 0 of
`run_<path>.sh`, before any state changes). Surveys don't reach the road, and
their minima are artefacts, so the reference is the slope's own shallow end:
the 10th percentile of HS inside the boundary. Over 2025-26 it ran from
−0.57 to +0.69 m, and a frame mix puts it near ±12.4 m.

- |p10| > 6 m (half the geoid separation), or less than half the boundary
  covered: **FAIL**. The survey ends `FAILED` with an alert. Once the
  producer redelivers, rename the marker to `.READY`.
- |p10| > 1.5 m (no near-bare ground): **WARN**. The run continues and sends
  an alert, because a slope-wide storm can do this, and so can a partial
  datum shift.

- **Change since the previous survey** (Ron, 2026-12-08). The 12-07 Widow
  survey was a failed ODM reconstruction (alignment fine, surface −6 to
  +28 m off over most of the open slope); its p10 of +1.85 m only warned and
  ~1.5 m of phantom snow reached SNOWPACK. The check now also differences the
  survey against the previous RUNNING/DONE one on a 1 m grid, takes the median
  change of each 10 m block, and compares it with the station's HS change
  between the two flight hours (`--fetch-station` brings the record up to
  date first). More than 40 % of blocks over 3 m off, or the median block over
  2.5 m off: **FAIL**; 25 % / 1.5 m: **WARN**. Real pairs (22 of 2025-26
  Little Professor, 4 of 2026-27) reached at most 17 % / 0.87 m, in December
  wind loading; 12-07 Widow was 68 % / +4.85 m. A real change beyond the
  limits (a large avalanche) is accepted by writing the reason into
  `<survey stem>.ACCEPT` and renaming `.FAILED` to `.READY`; the producer's
  `deliver --force-check "reason"` writes it. It never overrides the frame or
  coverage FAIL. The first survey of a season is not paired. It does **not**
  catch a sub-metre horizontal error (12-03 Sisters read −0.77 m, inside the
  real range); the structures-vs-frame hold does.

The report is written to `<analysis_dir>/survey_check_<date>.json`, and a
plain-text version (`.txt`) is the body of the alert: verdict, the numbers,
the producer's QA record, the orthophoto path and what to do. The producer
runs the same check before delivering; a FAIL holds the group and its hold
mail carries the report of every path.

The marker's state lives in its file extension. The producer only ever creates
`READY`; from then on the chain moves it along:

```
READY ──claim──► RUNNING ──► DONE
                        └──► FAILED ──(rename back to READY to retry)──► READY
```

| State | Meaning |
|---|---|
| `READY` | New survey, not started. Always means "not started". |
| `RUNNING` | Claimed by a run. The rename is the claim, so two overlapping runs cannot both take a survey. |
| `DONE` | The run for this survey finished. |
| `FAILED` | The run failed. Read the body, fix the cause, and rename it to `.READY` to retry. |

- **The marker body is a JSON record of the run.** It gives host, pid, commit,
  TOML, log path, start/end and exit code. On `FAILED` it also gives the failing
  step and the tail of the log. A retry keeps earlier attempts under `history`.
  Anything the producer wrote into `READY` is kept under `ready`.
- **Only `RUNNING` and `DONE` surveys are visible to the pipeline.** A bare TIF
  may still be copying, so it is ignored until its `READY` appears.
- **Surveys are processed oldest first.** A `READY` survey that is older than
  one already `DONE` is refused (exit 2), because snowpack state cannot go back
  in time. Re-running history is a manual rebuild (§3).
- **A run that died without cleaning up is caught by the next claim.** If a
  `RUNNING` marker's pid is gone (kill -9, reboot), the next claim marks it
  `FAILED`.

To see the state of every survey:

```bash
python src/avachain/survey_markers.py --toml slopes/Professor_PTC/slope_config.toml status
```

### 2.2 Weather → snowpack

| Input | Where | Notes |
|---|---|---|
| Station archive (CAIC A-Basin summit CAABT + base CAABM) | `data/weather/weather_data.csv` | Raw CAIC units: tenths of °F, mph and W/m². Converted only by `smet_writer.load_and_convert`. |
| Station cache | `work/weather/<station>.parquet` | Built from the CSV, then appended daily by `aws_ingest`. HS is stored in **cm**. |
| WRF forecast | `/ssd/snowpack/fcst/<season>/zone055/077963/0779632_res.smet` | Same host. It refills station gaps and drives the forecast (`[nwp] lead_hours`, 60 h, clamped to the outlook's last timestamp) past the last observation. The season is the year of `[snowpack] season_start`. A missing or short file stops the run (`RefillError`); the run does not continue on bad forcing. |

The forecast has its own forcing. `nwp_ingest` writes one SMET per cluster to
`work/snowpack/<path>/input/smet_forecast/`, with WRF precipitation as PSUM
and HS as nodata. The forecast pass reads them with
`slopes/<path>/config/master_config_forecast.ini`, which drops HS forcing.
Observed SMETs never carry forecast rows. See `docs/season_start.md` §5.

**WRF archive.** The CAIC run deletes `/ssd/snowpack/fcst/<season>/` and
rebuilds it every morning (about 07:40–07:55 local), so each cycle's forecast
is overwritten by the next. `src/avachain/wrf_archive.py` runs hourly from cron
and keeps one snapshot per cycle of the slope's grid cell (all files, about
1 MB) in `work/weather/wrf_archive/<season>/<zone>/<cell>/<cycle UTC>/`, with a
`manifest.json` of sha256 sums. It skips files younger than 10 min and cycles
identical to the last snapshot. This archive is what a 2026-27 forecast-skill
check needs; 2025-26 has none.

**The rebuild window.** During the rebuild the WRF file is missing, then present
without its forecast rows, then being written. Every reader waits it out
(`nwp_ingest.wait_for_wrf`). It needs the file present and unchanged for
10 min, and for `nwp_ingest` the data must reach at least 24 h past
`T_stable`. It polls every minute for up to 30 min, then fails as before.

**The forecast window** (Ron, 2026-11-04) is `T_stable` → `T_stable` +
`[nwp] lead_hours` (60 h), clamped to the WRF outlook's last timestamp
(`nwp_ingest.forecast_window`). A 00:00-local run uses the previous morning's
cycle and reaches exactly T+2 at 18 UTC. The run scripts take `T_stable` and
the forecast end from `nwp_ingest --print-window`, and only after `nwp_ingest`
has succeeded, so the forecast pass never runs past its forcing.

The SMET files the chain writes (`work/snowpack/<path>/input/smet/`) hold
**°C, % and cm**, because SNOWPACK applies the header's offsets and multipliers
when it reads them. Never write SI values into them.

### 2.3 Static inputs → chain

These go in `data/static/<path>/`: the snow-off DEM, the boundary KML, the
start-zone KML, mapped crowns (`avalanche_release_area_<YYYYMMDD>.geojson`), and
`validation/`, which holds the survey-derived release polygons used only for
scoring. They change only when the slope definition changes, and a change means
a full rebuild (§3).

### 2.4 Snowpack → release (within avachain, not a handoff yet)

Release reads the SNOWPACK Zarr store (`work/snowpack/<path>/output/slope_snowpack.zarr`)
and the cluster map (`work/release/<path>/analysis/`). Both parts run in the
same script and the same code, so this boundary is internal to avachain today.
If the two parts are ever split, the Zarr snapshot becomes a handoff set under
the same rules as §2.5.

### 2.5 Release → runout: the scenario set

The release part publishes one set per snapshot date and forecast horizon:

```
handoff/<path>/release/<YYYY-MM-DD>/<horizon>/
  READY                       written LAST; runout waits on this file
  manifest.json               what the set is and every file in it (below)
  scenarios/scenario_NNN/
    release.geojson           release polygon (EPSG:6342)
    depth.asc + depth.prj     release depth raster for AvaFrame (also depth.tif)
    density.json              slab density: median over the polygon's clusters, 280 kg/m³ if none
    params.json               trigger, size factor, depth percentile, physics settings
  scenario_weights.json       probability weight of each scenario
  scour_depth.tif             entrainable snow depth for com1DFA (m)
  trigger_locations.geojson
  summary.csv  metadata.json
```

The ensemble is `n_triggers` × `size_factors` × `depth_percentiles`. The values
are in the TOML's `[scenarios]` table; today that is 5 × 5 × 3.

On a day when no cluster passes the trigger gates (a thin early-season pack),
the triggers are the slope's explosive-control shot locations
(`[scenarios] explosive_trigger_points`). Any scenario, model or shot
location, whose release holds < 0.10 m of snow on average is dropped. If
nothing is left, the set is published **empty**: `manifest.json` and `READY`,
no `scenarios/`. `metadata.json` counts the dropped scenarios in
`n_below_depth_floor`.

`manifest.json` records:
- `producer`, `snapshot_date` and `horizon`;
- `status`: `"ok"`, or `"no_scenarios"` for an empty set; and `n_scenarios`;
- `trigger_source`: `"model"`, `"explosive_fallback"` (shot locations, no
  candidate), `"shot_locations"` (`[scenarios] shot_locations_only`: every shot,
  always), `"explosive_forced"` (the `shots/` set), or null when there were no
  triggers at all;
- `created_utc`;
- the code `commit` and `commit_dirty`, which is true if the code differed from
  that commit;
- the `toml` path and its `toml_sha256`;
- `files`: every file with its size and sha256.

**How the set is published.** The set is built in a hidden staging directory
next to its final place, gets its manifest, and is renamed into place.
`READY` is written after that. A consumer that waits for `READY` therefore
never sees a partial set.

**Republishing** happens on a manual rerun for the same date and horizon. It
removes the old `READY` first and then swaps the directories, so a consumer sees
the old set, no set, or the new set, never a mix. Subdirectories that the new
build did not produce, such as experiment runs, are carried across rather than
dropped.

**What a runout consumer must do:**
1. Act only on directories that contain `READY`.
2. Verify the files against `manifest.json`.
3. Treat `status: "no_scenarios"` as "nothing to run today", not as an error.
4. Write only under `work/runout/<path>/` and `handoff/<path>/runout/`.
5. Never modify the release set.

### 2.6 Release → runout → forecast

**Forecast days** (Ron, 2026-11-04). A slope with `[scenarios]
forecast_days` (Professor_PTC: 3) runs `analysis_pipeline forecast` in place
of `analyze` + `scenarios`. Day n of cycle date D is read at D+n,
`[scenarios] snapshot_hour_utc` (18 UTC = 11:00 MST / 12:00 MDT, on
SNOWPACK's 6 h profile grid). One snapshot time is used for every read:
features, release depth and scour. Each day reads:
- the observed store when it covers that time (an afternoon survey run's T+0);
- otherwise the NWP forecast store. The 00:00 run's observations end at
  `T_stable` ≈ 06 UTC, so all three days come from the forecast;
- past the forecast store's end, its last step (`clamped: true` in the manifest).

The forecast store is used only if it was built in this cycle, i.e. it starts
within one 6 h profile step after the observations end. When `nwp_ingest`
fails, the cycle keeps the previous forecast store, which would otherwise be
read silently as today's forecast.

A day nothing reaches is skipped. Sets go to
`handoff/<path>/release/<D>/T_0..T_2/`; their manifests add `cycle_date`,
`snapshot_ts`, `store` and `clamped`. Forecast days write their feature CSVs
to `analysis/forecast/<D>/T_n/`, never next to the observed analysis of that
date.

`src/avachain/runout_step.py` is the last step of both run scripts
(Ron, 2026-11-04). It runs inline, after the sets are published:

1. It reads every `handoff/<path>/release/<date>/T_n/` set (a single-day set at
   `<date>/` runs as T_0) only when `READY` exists and every file matches the
   manifest's size and sha256 (`handoff.verify`). A damaged day is left out
   with an error, and the others run; with none readable it exits 2.
2. It builds runout's tree under the TOML's `[runout] work_dir`
   (`work/runout/<path>/`). It writes `config/local.yaml`, links the repo's
   `runout/config/{paths,physics,profiles.yaml}`, and links each set as
   `scen/<profile>/<YYYYMMDD>/T_n`.
3. It takes `[runout] lock_file` (`work/runout/.runout.lock`, one for every
   slope), waiting if it must. com1DFA sims can reach >10 GB each, and the
   4-sim cap has to hold across slopes, not only per run.
4. It runs the runout venv (`runout/.venv`, built by `install.py` on the
   deployment's interpreter) with the `forecast` profile and
   `--snow-height set`: each day entrains its own set's `scour_depth.tif`
   (entrainment rule B).
   Runout writes its work tree, logs and products under `work_dir`. It
   publishes `report.html`, `details.html`, `viewer.html` and
   `scenarios.xlsx` to `[runout] publish_root`
   (`/home/www/html/ron/runout_forecast/forecasts/<path>/<date>/`, plus
   `latest/` and `index.html`).
5. **The report is published after each day finishes**, T+0 first (Ron: due
   at 03:00 local, partial if need be). Days not run yet show as "still
   running", and the viewer is built once at the end.

**Fewer com1DFA runs for the same forecast** (`runout_step.merge_view`). The
published set is never changed; the runout reads a merged view of it in its
work tree.
- **Identical scenarios run once** (Ron, 2026-11-18). With the distance caps
  off, the size factors often give byte-identical releases. Each group of
  identical runout inputs runs once with the group's summed
  `scenario_probability`; its `params.json` lists `merged_scenarios`.
- **Near-identical releases run twice** (Ron, 2026-12-01, deployed 12-01).
  When the slab propagates, different triggers converge on one slab. A
  scenario joins a group when everything else the runout reads is identical
  and the releases match at IoU ≥ 0.98 and volume ratio ≥ 0.98
  (`[runout] merge_near`, default on; `merge_near_release_iou`,
  `merge_near_volume_ratio`). The group runs its first two distinct inputs,
  each with half the group's weight (`near_runs`, `weight_share`,
  `near_merged` in `params.json`). Depth percentiles never merge.
- **What changes and what does not.** Every weighted product (probabilities,
  road and reference-point results, `ensemble_weight_total`) is the same for
  identical merges. For near merges, Jan 18 moved P ≥ 0.5 by +1.3 % in area and
  146 m² of ~69 000 by more than 0.2. Counts change: `n_scenarios`,
  `n_reached` and the unweighted fraction count distinct runs.
- **Effect.** Jan 18: 75 model scenarios → 6 runs, 45 shots → 6. The 12-01 survey
  sets: Professor 390 → 51 runs, Widow 225 → 81, Sisters 493 → 181 (the
  Sisters run only the shot locations, which never near-merge). Quiet nightly
  sets of fallback rectangles hardly merge; skipping generation after a calm
  spell is the open item for those (`docs/TODO.md`).

An empty release set (`status: "no_scenarios"`) needs no sims: the report says
why there is no forecast.

**A runout failure does not fail the survey.** Snowpack and release succeeded
and are published, and a FAILED survey would redo about 40 min of SNOWPACK to
retry runout. The run logs `RUNOUT_STATUS` and the command that reruns runout
alone. A run killed during runout still ends FAILED (signal traps).

---

## 3. How the chain runs

All three entry points live in `code/avachain/` and are generated by `install.py`
from the slope TOML.

| Script | When | What it does |
|---|---|---|
| `run_Professor_PTC.sh` | A survey has arrived | Claims the oldest `READY` survey, then runs resample → transport → avalanche → gap_fill → cluster_update → smet → smet_append → nwp_ingest → SNOWPACK survey cycle → analyze → scenarios (publishes §2.5) → runout (§2.6). Its EXIT trap marks the survey `DONE` or `FAILED`. A run killed by SIGTERM, SIGINT or SIGHUP (reboot, OOM, kill) exits 143 / 130 / 129 and is marked `FAILED`, so the survey is retried. Before 2026-11-04 it was marked `DONE`. If nothing is `READY`, it exits without doing anything. |
| `run_daily_Professor_PTC.sh` | Every night at 00:00 local, between surveys | aws_ingest → smet_append → nwp_ingest → SNOWPACK daily cycle (from yesterday's anchor to today, plus the forecast to T_stable + 60 h, clamped) → forecast days T_0..T_2 (analyze + scenarios each) → runout (§2.6), report published as each day finishes. It does not touch surveys, clusters or SMET rewrites. |
| `run_full_pipeline.sh` | Setup, or after a change to static inputs, physics or forcing | Full rebuild: all forcing steps, full-season SNOWPACK with the two-pass avalanche reinit (`--reinit`), a single Zarr build. Takes about 6–8 h. Run it detached (`setsid nohup …`) so it survives a logout. |

The SNOWPACK state carries over between runs as restart files in
`work/snowpack/<path>/output/`. There are three kinds:
- `<cid>_<cid>.sno`: the latest state;
- `<cid>_survey.sno`: the state at the last survey;
- `<cid>_anchor.sno`: the observed state for the daily runs.

**Cron** (Ron, 2026-10-29). `run_Professor_PTC.sh` is polled every
`[cron] poll_minutes` (10). A tick with nothing `READY` exits before its log
opens, so polling costs nothing, and a survey starts within minutes of its
marker. `run_daily_Professor_PTC.sh` fires once a day at `[cron] daily_hour`,
which is **00:00 America/Denver** (Ron, 2026-11-04: the report is due at
03:00). The run takes about 2 h 15 m with three days of runout. cron reads
`/etc/cron.d` in the host's local time, so the generated file declares
`CRON_TZ=` from `[cron] timezone` (default UTC), and DST is followed. Both run
under one `flock` on
`logs/<path>/.cron_<path>.lock`, because they write the same SMETs and restart
files. A poll that finds the lock taken skips that tick, and its survey stays
`READY` for the next one. The daily run waits for the lock instead.

**Where the cron jobs live** (Ron, 2026-11-04): in one system file per slope,
`/etc/cron.d/avachain-<path>`, running as the TOML's `[cron] user` (`ron`), not
in a personal crontab. `install.py` writes the source to `[cron] crond_dir`
(`/home/avachain/cron/avachain-<path>`): the survey poll, the daily run and the
hourly WRF archive. It then prints the command to install it:

```bash
sudo install -m 644 -o root -g root /home/avachain/cron/avachain-Professor_PTC /etc/cron.d/avachain-Professor_PTC
```

cron reads only root-owned files there, and skips symlinks and names with a
dot, so it must be a copy, and it must be reinstalled after every
`install.py`. Edit the TOML, never the installed file. Keep no avachain lines in
personal crontabs, or the jobs run twice.

The survey producer has its own file, `/etc/cron.d/avachain-survey_producer`
(§2.0), written by `install.py --survey-producer`. Together they make the chain
event-driven for surveys: a flight uploaded at any hour is processed and
delivered by the producer, and the slope's 10-minute poll starts the full
survey run (snowpack, scenarios, runout, report) as soon as the `READY`
lands; the nightly runs on its schedule otherwise and waits for a survey run
holding the lock.

A survey run restarts from the previous survey's state. A daily run restarts
from the daily anchor, never from a forecast state.

**Avalanches.** An avalanche re-initialises the snowpack of the scoured clusters
(the reinit). Only events confirmed in `work/snowpack/<path>/avalanche_events.json`
do this. Auto-detection appends candidate periods to that file but does not
relabel periods that are already listed. The 2025-26 season has one avalanche,
on 2026-01-18.

**Alerts** (2026-11-04). `src/avachain/alerts.py` e-mails the recipients in
`~/.config/avachain/alerts.toml` (`email = [...]`, of the user cron runs as;
mode 600, outside git, because the repo is public) plus any in the TOML's
`[alerts] email`, through the local sendmail, on:
- a survey marked `FAILED`. The mail names the step and carries the last
  40 log lines, and says to rename the marker to `.READY` once fixed;
- a runout failure, while the run stays successful;
- a daily run that exits non-zero, naming the last step it reached;
- no report by the deadline. `check-report` runs at `[cron] report_check`
  (03:15 local) from cron.d. During the season it alerts when today's
  `report.html` is not published, which also catches what no run can report
  itself: cron or the host down. Slopes without runout get `check-daily`
  instead (no daily run for 26 h, at 17:00).

With an empty list the alert is only printed to the run's log. An alert never
fails the run that sends it.

**Logs:** one file per run under `logs/<path>/`, and `logs/<path>/cron_<path>.log`
for cron's own output. The marker body of a failed survey points to its log.

---

## 4. What is needed for the chain to work

**On the host (in place today):**
- SNOWPACK binary `/home/caic/caic/rtsys/snowpack/exe/snowpack` and its library
  directory. Both paths are in the TOML `[snowpack]`.
- WRF SMET for the season under `/ssd/snowpack/fcst/`.
- Group `caic` with write access to the whole tree, and `umask 002` for every
  account that writes here, including in `~/.bashrc`.

**Setup, once per path:**
1. Clone the repo to `code/avachain`, then build the venv with a Python that
   lives inside the tree:
   `UV_PYTHON_INSTALL_DIR=/home/avachain/code/python uv sync --frozen --python 3.12.11`.
   uv's default Python sits under the installer's `~/.local` (mode 700), which
   other accounts and their cron jobs cannot reach. Then run
   `.venv/bin/python install.py --slope Professor_PTC`. This generates the scripts and
   `master_config.ini`/`template.sno`, creates the directories, and prints the
   crontab line.
2. Put the static inputs in `data/static/<path>/`, the station CSV in
   `data/weather/`, and the events file in `work/snowpack/<path>/`. Then seed
   the station cache from the CSV:
   `python src/avachain/aws_ingest.py --toml <TOML> --from-csv`.
   The full rebuild does not need the cache, but every daily run and replay
   does. Without it, `smet_append` stops with an error naming this command.
3. Put existing surveys in `data/surveys/snow_height/<path>/` with `.DONE`
   markers, so they count as history rather than new work.
4. Run `run_full_pipeline.sh --reinit …` to build the cluster map, SMET files,
   the full SNOWPACK season, the Zarr store and the first analysis.
5. Initialise the survey and daily anchors (`snowpack_cycle.py init-anchors`).
6. Pass acceptance: the Jan 18 feature CSVs and scores must be byte-identical
   to the dev tree's, followed by a February replay with `$AVACHAIN_AS_OF`.
7. Install cron last, using the lines `install.py` prints. Each starts with
   `umask 002;`.

**Per survey, from the producer:** the TIF, then its `READY` marker, named as
in §2.1. Nothing else is needed.

---

## 5. Status and open items (2026-11-01; updated 2026-12-01)

- **2026-12-01.** The ODM survey producer runs from cron in the deployed tree
  (§2.0; it ran from a temporary loop since 11-30), with the RTK base frame
  shift from 2026-11-29. The runout's near-identical merge is deployed (§2.6).
  Open: fixed structures or RTK checkpoints at Professor/Widow, so their frame
  shift is checked as the Sisters' is.

- **Installed 2026-11-01** from `main` into `code/avachain`. The rehearsal
  (`scratch/ron/rehearsal/`) and the Feb soak (`scratch/ron/rehearsal_soak/`)
  both passed. The install acceptance rebuild runs from
  `scratch/ron/install/acceptance.sh`; cron is added only after it compares
  byte-identical. The old `/home/avachain/avachain` clone and Val's empty
  `intermediate/` skeleton were removed on 2026-11-01.
- **Live station fetch** from the CAIC database has been deployed since
  2026-11-03 (`64a0d4b`). Stations come from the TOML, and credentials are in
  `~/.config/avachain/db.env`.
- **Season start (2026-11-04).** The season-start code, the NWP forecast pass,
  the thin-day shot-location triggers and the per-polygon density were merged
  after the season-start rehearsal passed. See `docs/season_start.md`, and the
  tick list in `GO_LIVE_CHECKLIST.md`.
- **No runout consumer yet.** Nothing reads `handoff/<path>/release/` yet. The
  com1DFA runner (Ron, since 2026-10-28) must follow §2.5–2.6.
- **Path name.** The dev tree keeps `little_prof` until the deployment passes
  acceptance, then gets one mechanical rename to `Professor_PTC`.
