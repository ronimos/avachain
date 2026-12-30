# avachain — Claude Code context

UAS snow depth → distributed SNOWPACK → release geometry → com1DFA runout
probability, for highway avalanche operations (CDOT, US-6 / Loveland Pass).

`README.md` already covers repository layout, pipeline phases, the scenario
ensemble and the parameter table. **This file is only the things that are not
obvious from reading the code**, plus the places where the code and the docs
disagree. Read `README.md` for structure; read this for conventions and traps.

---

## Environment

```bash
source /home/ron/avachain/.venv/bin/activate
python -m pytest tests/ -q          # ~300 tests, runs in <10 s — no excuse to skip
```

Entry points are plain scripts, not installed console scripts:

```bash
# Pipeline A — forcing: UAS surveys → SMET files
python src/avachain/forcing_pipeline.py <step> [--project-dir .]
#   steps: resample transport features train avalanche cluster
#          gap_fill cluster_update smet reinit | all | validate

# Pipeline B — analysis: Zarr → release geometry → com1DFA scenarios
python src/avachain/analysis_pipeline.py {zarr_build|analyze|scenarios|all} \
       --toml slopes/little_prof/slope_config.toml

# Orchestration
./run_little_prof.sh --snapshot YYYY-MM-DD   # survey arrival
./run_daily_little_prof.sh                     # between-survey daily forward
./run_full_pipeline.sh                        # full rebuild
```

---

## Import convention — flat, and it matters

Modules import siblings **flat**, relying on `src/avachain` being on
`sys.path`:

```python
import arrest_indices as _ai          # correct
from config import RASTER_EPSG        # correct
from avachain import arrest_indices   # WRONG — loads a *second copy*
```

`from avachain import <sibling>` works but creates a separate module object, so
a constant set on one copy is invisible to the other. Entry points do
`sys.path.insert(0, Path(__file__).resolve().parent)`; tests do it themselves.
`config.py` imports nothing from the project, so importing it anywhere is
cycle-free.

## Model parameters live in `model_params.py`

Since 2026-11-11 (Ron) every parameter, switch and calibration knob of the
release-area model is in `src/avachain/model_params.py`, under the standalone's
names (its `config.py`): `PHI_DEG` (was `release_geometry.FRICTION_DEG`),
`DELTA` (was `MELOCHE_DELTA`), `MAX_SK38` (was `baselines.STABILITY_MAX` and an
`analysis_pipeline` local). Duplicates were collapsed to one value: `NU`, `G_WL`,
`THETA_MIN`, `MODE2/3_SPEED_RATIO`, `DMAX_FACTOR`, `FACET_STRENGTH_FACTOR`,
`E_RELATION` (was also `arrest_indices.E_DEFAULT`), `K_IC_RELATION` (was also
`arrest_indices.K_IC_DEFAULT`). The analyze CSVs (Jan 18, Mar 5) were
byte-identical before and after.

Rules, all pinned by `tests/test_model_params.py`:

- `import model_params as mp` and read **`mp.X` at call time**. Never
  `from model_params import X`, never `def f(x=mp.X)`: both freeze the value at
  import, so `calibration.apply`, a CLI flag or `monkeypatch.setattr(mp, ...)`
  would not reach it (how `[calibration] c_fit` was a no-op until 11-08).
  Functions take `x=None` and resolve `mp.X` inside.
- No other module defines a name `model_params` defines.
- Values equal the standalone `config.py` for every shared name (skipped when
  the standalone is not checked out).
- Calibration still goes through the slope TOML `[calibration]`; never edit a
  value in `model_params.py` to calibrate.

Not in `model_params`: coefficients of published relations and the relation
registries (`G_ACC`, `E_RHO_*`, `JJ1990_*`, `SCH2004_*`, `E_RELATIONS`,
`K_IC_RELATIONS`, …) stay next to their formula in `arrest_indices.py`;
data-format and plot constants (`WL_TYPES`, `RC_VAR`, `GROUP_*`) in
`snowpack_analysis.py`; pipeline settings (`RASTER_EPSG`, paths,
`MIN_RELEASE_DEPTH_M`, scenario sizes) in `config.py`, the TOML and
`analysis_pipeline.py`.

The Stauchwall angle has **two** settings, 29° since 2026-10-27 (Ron; was 28):
`mp.STAUCHWALL_DEG` (BFS defaults, scoring scripts, and the
`config.ProjectConfig.stauchwall_deg` default) and the slope TOML's
`[scenarios] stauchwall_deg`, which **wins** for `analysis_pipeline` (CLI
`--stauchwall-deg` overrides it). Change both. Each degree turns clusters whose
*mean* slope falls below it into downslope walls, so polygons jump rather than
shrink: Jan 18 median gate-on area 7382 / 4580 / 827 m² at 28 / 29 / 30.

Keep new BFS parameters in the PROPAGATION MODEL section of `model_params.py`,
never as literals in the functions (Ron, 2026-11-10).

---

## Feature flags — check which are active before reasoning about output

Several physics paths are implemented but **off**. Reading the code without
checking these leads to wrong conclusions about what produced a polygon. All
are in `model_params.py`.

| Flag | Default | Effect when off |
|---|---|---|
| `USE_MELOCHE_ARREST` | `True` (since 2026-10-23, both repos; standalone `config.USE_MELOCHE_ARREST`, 31e5192) | `_qualifies` stops at the directional Meloche A_ca test (Eq. 20 via `arrest_indices.arrest_length`, with C = 0.045); the Λ/thickness discontinuity heuristics are then **skipped**, not run alongside. `TAU_G_ABS_FLOOR`, thin slab, low Λ and the distance caps still apply. It fires rarely (6 of ~1200 clusters for trigger 1772) and areas grow ~5-20% against the heuristics. |
| `USE_SLAB_TENSILE_GATE` | `True` (since 2026-10-27, Ron, both repos; CLI `--no-slab-tensile-gate`) | No slab-tensile check. When on, a candidate is arrested when S_t = σ_t / (3ρg·r_c²/h) < 1 (Schweizer et al. 2014 ISSW Eq. 1, the closed form, not Reuter & Schweizer 2018's FE index). σ_t is `sigma_t_mean__jamieson1990` (J&J 1990 with the facet knockdown); a missing column means the gate never fires; `step_scenarios` and the standalone's `generate_scenarios` print a WARNING when that happens. It also gates the trigger. On the ten no-event days it rejects no trigger, so it does not stop false alarms. |
| `USE_TRIGGER_TOUGHNESS` | `True` (since 2026-11-10, Ron, both repos; standalone `config.`; CLI `--no-trigger-toughness`) | Plain S_t at the trigger. When on, **at the trigger only** (`cluster_tensile_support`: trigger gate, candidate filter, reporting) σ_t is capped by K_Ic / (1.122 √(π h/2)), K_Ic the `K_Ic_ligament` column. The BFS per-cluster tensile gate is unchanged. Jan 18 ski non-triggers 13/46 → 0/46 releasing, Jan 18 triggers and IoU unchanged; no-event false alarms unchanged. F = 1.122 is the semi-infinite edge-crack factor; the finite-thickness one (~2.8 at a/h = 0.5) would be stricter and was not evaluated. |
| `K_IC_RANGE_MODE` | `'extrapolate'` (since 2026-11-10, Ron, both repos) | `'clamp'` evaluated out-of-range densities at the range edge (every CSV before 11-10; Jan 18 median ligament K_Ic 1318 vs 1650 Pa m^½). The density ranges are a guideline. `n_rho_clamped` now counts extrapolated layers. |
| `USE_DISTANCE_CAPS` | `True` (both repos; avachain per slope via `[calibration] distance_caps`; CLI `--[no-]distance-caps` overrides) | Off sets d_up = d_down = d_lat = ∞; the BFS is bounded by the per-cluster gates, the start zone and `MAX_BFS_CLUSTERS`. Off, the size factors scale nothing in the BFS. |
| `USE_SLAB_CRACK_LINES` | `True` (since 2026-11-10, Ron, both repos; standalone `config.`; CLI `--no-slab-crack-lines`) | No slab cracks. When on, every cluster the tensile gate arrests (`slab_tensile_failure`) starts a crack in the slab: a crown if the BFS reached it by an upslope step, a flank if cross-slope. After the BFS, `slab_crack_lines` runs each one as a line through the admitted region (one best-aligned neighbour per step) while the slab there is loaded (detached slab below a crown / beside a flank within `SLAB_CRACK_BAND_M`, band-mean slope > `FRICTION_DEG`). The area the lines sever from the trigger (4-connected pixels) is removed; the line clusters stay. **No toughness test**: any static load of a detached slab gave K 10–75× the slab K_Ic on Jan 18. It does nothing where the tensile gate never fires, which is 9 of the 10 no-event days. |
| `FACET_SOURCE` | `'grain_class_primary'` (since 2026-11-13, Ron, both repos; `'grain_class'` 10-27 → 11-13) | `'sphericity'` = f = 1 − sphericity, every CSV before 10-27. `'grain_class'` sets f = 1 for J&J's group II: primary FC/DH/FCxr, or PP/DF/RG with a faceted secondary (e.g. 341). `'grain_class_primary'` drops the secondary rule, so RG/FC keeps RG strength (Jan 18 release top 0.45 m: 51% RG/FC). It moves `sigma_t_mean/_wl/_ligament`, their `A_ca_*`, the energy mode and the tensile gate. It does **not** touch `A_ca_brittle` or the legacy Eq. 20, which read the plain `sigma_t` with no knockdown. Jan 18 start-zone median f: 0.45 sphericity, 0.97 grain_class, 0.79 primary. |
| `SLAB_CRACK_MODE` | `'opening'` (since 2026-11-16, Ron, both repos; CLI `--slab-crack-mode`; **Professor_PTC and little_prof run `'shear'`** via `[calibration] slab_crack_mode`, kept at calibration 2026-11-17.1 (Ron): same five-trigger E[IoU] as opening, better inside the release) | `'shear'` (Mode II, every release before 11-16): crack lines use the trigger's fall line everywhere, and a flank runs wherever the slab beside it is loaded. `'opening'` (Mode I): directions come from each cluster's own fall line (`cluster_fall_vectors`, map frame), and a flank also needs the fall lines on its two sides to diverge, so on a planar slope no flank line runs. At the release's edge, the attached side counts as stationary (F = 0; 11-16 refinement): an edge flank opens where the detached slab falls away from it. It is an open question (Ron): shear holds where a long strip has lost contact and the crack sweeps across with a straight front. Fixture 37: 3 542 → 3 652 m². |
| `USE_OPENING_TOUGHNESS` | `True` (2026-11-16, Ron, both repos; CLI `--[no-]opening-toughness`; acts only in `'opening'` mode, so the shear-pinned slopes are unaffected) | Opening flank cells are never tested for toughness. When on, an opening flank step with K = 1.122 σ_open √(π a) < `K_Ic_ligament` (σ_open = the opening part of the detached-slab drive, a = the line's length so far) marks the cell intact, and it is removed after the cut. It is an **extra gate**: the lines and the severed set are unchanged, so it never adds area (Ron: "not instead of anything else"; a version that stopped the line grew areas by 130–160 m²). Jan 18 (opening, slide on): 77/587 triggers lose area, none gains; fixture 37 3 652 → 3 637 m². |
| `USE_DOWNSLOPE_SLIDE` | `False` (2026-11-16, Ron, both repos; CLI `--[no-]downslope-slide`; **on for Professor_PTC and little_prof** via `[calibration] downslope_slide` since 2026-11-17.1) | Only the 29° Stauchwall arrests downslope. When on, `downslope_held` runs after the crack lines and severed slides. It routes each cluster's net drive ρgh·A/cosθ·(sinθ − μcosθ), μ = `SEVERED_SLIDE_MU`, down its own fall line, and drops clusters with accumulated push ≤ 0. In effect, gentle ground (29–31.8°) the slab above does not push. Jan 18 at cal 2026-11-13.1 knobs: five-trigger E[IoU] 0.626 → 0.663 (shear), 0.631 → 0.661 (opening); inside-release median 0.643 → 0.669 / 0.605 → 0.651; ski 0/46. The fixture regression is unchanged (off). |
| `UNIFIED_SLIDE` | `False` (2026-11-16, both repos; CLI `--[no-]unified-slide`; acts only with `USE_DOWNSLOPE_SLIDE`; **on for Professor_PTC and little_prof** via `[calibration] unified_slide` since 2026-11-17.1) | Severed pieces are removed unless their mean slope is above 31.8°, and every line cluster stays. When on, the lines remove nothing. `downslope_held` decides every cluster, with the line clusters as push sinks: a slab crack passes no push on, and the trigger's side is not privileged. Jan 18 (cal .13.1 knobs, slide on): inside median IoU 0.651 → 0.654 (opening), 0.669 → 0.675 (shear); area −285 m² median; five-trigger E[IoU] about the same (0.662); 7 of 587 triggers gain area (a replacement, not a gate). Fixture 37 with slide on: 3 442 → 3 317 m². |
| `USE_SEVERED_SLIDE` | `True` (since 2026-11-13, Ron, both repos; `SEVERED_SLIDE_MU` 0.62) | Every piece the slab-crack lines sever is removed. When on, a severed connected piece stays in the release when its **mean** cluster slope > atan μ = 31.8° (van Herwijnen & Heierli 2009 crack-face friction). Removed the knife edge of a 0.45 m slab; on cal .3 changes only trigger 565 (5 692 → 7 292 m²). |
| `WL_SELECTION` | `'basal'` (since 2026-11-12, both repos; CLI `analyze --wl-selection`) | `'threshold_sum'`: the interface with most Schweizer & Jamieson (2007) lemons (`TSA_*`). Right slab depth on Jan 18 (0.47 vs 0.44 m) but it **cannot be calibrated**: its r_c is 2.3× basal, so the BFS tensile gate breaks the slab over 71% of the release (docs/release_area_geometry.md §8 item 8). |
| `BFS_ADJACENCY` | `'knn'` (avachain only, 2026-11-13) | `'pixel'` links only clusters sharing a pixel edge, so a crack cannot jump a cluster it arrested in. On cal .3: E[IoU] 0.610 → 0.463 (1387 7 329 → 869 m²). Deferred to the next recalibration with `POLYGON_PIECE` (Ron). |
| `POLYGON_PIECE` | `'largest'` (avachain only, 2026-11-13) | `'trigger'` publishes the piece holding the trigger. Cal .3: trigger already in the largest piece for all five. Deferred with `BFS_ADJACENCY`. |
| `USE_MODE3_SPEED_CAP` | `False` | `d_lat` is the Gaume θ-ratio width (15 m floor) alone. |
| `USE_MODE3_LAMBDA` | `False` | A single Λ is used in all directions. |
| `USE_ANISOTROPIC_RINGS` | `False` | BFS rings grow isotropically. |
| `USE_LIGAMENT_BOUND` | `True` | — |
| `THETA_ESTIMATOR` | `'plane_fit'` | `'knn'` reproduces every pre-2026-10-09 CSV. |
| `E_RELATION` | `'vanherwijnen2016'` | — |
| `ARREST_MODE` | `'legacy'` | `'energy'` (path-energy hypothesis, `energy_path.py`), `'slope_only'` / `'stability_connected'` (baselines, `baselines.py`). Non-legacy modes have no rectangle fallback. CLI `--arrest-mode`. |
| `MASK_MODE` | `'gate'` | `'diagnostic'` runs the BFS without the start-zone KML; needs features outside it (`analyze --feature-buffer-m`). |
| `ENERGY_DELTA` | `0.0` | Energy-mode δ only; R was fitted at δ = 0. The Eq. 20 δ stays 1.0. |

**The Jan 18 target is the survey-derived polygon** (Ron, 2026-10-26; since
2026-11-08 it is a calibration target, not validation: see *Calibration*): `data/validation/avalanche_release_area_20260118.geojson`,
5 810 m², from `survey_release_polygon.py` (`avalanche.delineate_crown` on the
01-14 → 01-20 surveys). `[paths] validation_dir` makes
`cfg.release_geojsons_for_date` prefer it, which covers every scoring reader
(comparison plot, groups, `--use-observed-release`, `analyze_release_zone`,
energy experiments). It is off by default, so the blind Jan replay cannot see
it. IoU from before 2026-10-26 is against a mapped crown and is not comparable.

The mapped crowns stay in `data/boundaries/`: the **6 934 m²** one since
2026-10-25 (the standalone's) and the 4 550 m² one before it in
`data/boundaries/old/…_4550m2.geojson`. Each has IoU 0.65 against the survey
polygon. The 6 934 m² file is the reinit scour mask only on the
`reinit --all-events` path (`cfg.event_mask_for`, which never reads
`validation_dir`). `run_full_pipeline.sh --reinit` passes no GeoJSON, so the
reinit auto-detects the release from the 01-14 → 01-20 surveys (3 550 m², 420
clusters in the 2026-10-23 rebuild). The mapped crown gives 399 clusters. Conclusions drawn
against the mapped crown, such as "slab and τ_p rise outward at the crown", do
not hold against the survey polygon. Redo them before acting on them.

The README's parameter table was corrected on 2026-10-28. E is now
`vanherwijnen2016`, and σ_t has separate rows for the plain relation and the
J&J 1990 one. If they disagree again, trust the flags in this file.

---

## The release-area model must match `~/avalanche-release-areas`

That repo is the **standalone reference implementation**; avachain embeds the
same model in the operational pipeline. Any behavioural difference in the
physics is a porting defect, not a local choice, **measured against the
standalone at the season tag** (see *Season lock* below), not its `master`.
Module mapping:

| avachain | standalone |
|---|---|
| `arrest_indices.py` | `arrest_indices.py` |
| `release_geometry.py` | `release_geometry.py` |
| `snowpack_analysis.py` | `snowpack_features.py` |
| `analysis_pipeline.py` | `generate_scenarios.py` |
| `scenario_writer.py` | `scenario_writer.py` |

Four behaviours where **avachain is deliberately better** — fix these in the
standalone, never revert them here:

1. Release depth from slab thickness above the WL, not `hs`.
2. Depth raster clipped to the polygon before computing volume.
3. `depth_percentile` actually scales depth.
4. Release density per scenario: the median `slab_density` of the clusters
   inside that scenario's own release polygon, 280 kg/m³ when they have none
   (`analysis_pipeline._polygon_density`, Ron 2026-11-04). The standalone
   takes the trigger cluster's density (fallback 250). avachain's old source,
   the observed release group, was NaN on every day without an observed
   avalanche, and runout passes density straight to com1DFA.

When comparing constants, **grep case-insensitively and compare by value**. A
case-sensitive search for `tau_g.*50` silently misses
`TAU_G_FEATURE_FLOOR = 50.0`, which has already caused one false "the repos
agree" conclusion.

---

## Season lock — 2026-27 (Ron, 2026-11-17)

The operational model is **locked for the 2026-27 season**: tag `ops-2026-27`
on both repos, avachain `d11bbf3` paired with standalone `eef8071`,
calibration 2026-11-17.1, deployed at `/home/avachain/code/avachain`, on
the GCP DEM `261018_Professor_Ground-DSM_{5cm,1m}_6342-ellipsoid.tif` (live
since 2026-11-07; the season DEM, Ron 2026-11-17; a different surface would
change every cluster and polygon, so it is a lock change).
Release-model development continues in `~/avalanche-release-areas` only; its
`master` moves on, avachain does not follow it until the season ends.

- **Parity is checked against the tag.** `tests/test_model_params.py` reads the
  standalone's `config.py` from `git show ops-2026-27:…`
  (`STANDALONE_PARITY_REF`), not the working copy, so standalone work cannot
  break avachain's suite. Move the ref only when new physics is brought across
  between seasons. A port mid-season is a lock change and needs Ron's sign-off.
- **What may still reach `main` and the deployed tree:** operational fixes
  (I/O, scheduling, alerts, runout plumbing, reports) that leave release output
  **byte-identical** on Jan 18 (the analyze CSVs and the scenario set, apart
  from metadata `generated_at` / `git_hash`). Show that before merging. Any
  change to release physics, `model_params` values or a slope's
  `[calibration]` is a lock change: Ron decides, case by case.
- **Mid-season recalibration is not ruled out** (Ron: it depends on the overall
  workload). If one happens it goes through the *Calibration* rules below
  (TOML only, new version, propose then approve), and the physics stays at the
  tag.
- Do not port standalone commits into avachain "to keep parity" during the
  season. That rule is suspended until the lock is lifted.

---

## Two tau_g thresholds that look like a bug and are not

```
model_params.TAU_G_FEATURE_FLOOR = 50.0   # gates computing arrest indices
model_params.MIN_TAU_G           = 40.0   # gates trigger selection
```

The feature floor sits **above** the trigger gate on purpose, matching the
standalone. The resulting 40–50 Pa band passes trigger selection with no
arrest indices — that is a known open item, not an oversight to tidy. Both
values are pinned by `tests/test_snowpack_analysis.py`, because **zero of the
1608 Jan 18 clusters fall in the band**, so the acceptance test cannot catch a
regression here.

Generalise that: **a parity item Jan 18 cannot see needs a unit test.**

---

## Direction must be derived in the map frame, never from array axes

Two bugs of exactly this kind were live in the production path until
2026-10-10. In a north-up raster **row increases southward**, so:

- `np.sign(cos/sin(aspect))` quantises to the four diagonals — it was a pure
  diagonal on 100% of Jan 18 start-zone pixels, median +13.9° error.
- Picking "abeam" neighbours by row/col offset assumes a north–south fall
  line; selected neighbours sat a mean 30° off the true cross axis.

Any new code deriving a direction must be checked against the map frame.
`tests/test_terrain_direction.py` covers both helpers with planar-DEM fixtures
at known bearings; neither had coverage before, which is how both survived.

---

## CRS — one constant, verified against the files

`config.RASTER_EPSG = 6342` (NAD83(2011) / UTM 13N). Last season's rasters are
**compound** CRS with a NAVD88 vertical, so `rasterio` returns `crs.to_epsg() is
None` — the horizontal component is 6342. Do not read that `None` as "no CRS".

**That NAVD88 label is false.** Every DEM in the series (251110, 260605, 261018)
holds NAD83(2011) **ellipsoidal** heights with no geoid applied. A 2026-11-07
check against USGS 3DEP on US-6 put 261018 at −12.24 m and 260605 at −12.32 m
from NAVD88, where GEOID18 N = −12.42 m. Ron (option 1): keep the series
ellipsoidal and fix the tags. From 261018 on, files are 6342 horizontal-only,
with a `VERTICAL_REFERENCE` tag and `-ellipsoid` in the name. `dem_check`
warns on a NAVD88 tag and on a > 5 m median offset against a compared DEM,
which is a mixed geoid/ellipsoid pair. Snow height is DSM − DEM, so a survey in
the other frame reads ~12 m of snow; the producer's rules are in
`docs/deployment.md` §2.1. Do not "convert to NAVD88" anything on its own: the
surveys would have to move with it. `survey_check.py` (Step 0 of the survey run)
FAILs a survey whose shallowest 10 % inside the boundary reads > 6 m from zero,
and WARNs above 1.5 m. Last season's 23 surveys read −0.57 to +0.69 m.
Since 2026-12-08 it also FAILs a change since the previous survey that the
station cannot explain (> 40 % of 10 m blocks > 3 m off the station's ΔHS, or
the median block > 2.5 m off; real pairs ≤ 17 % / 0.87 m): the 12-07 Widow
ODM reconstruction failure (68 % / +4.85 m) only warned and reached SNOWPACK.
The producer runs it before delivering; `<stem>.ACCEPT` overrides a real one.

EPSG:32613 (WGS84/UTM 13N) must never appear as a reprojection target;
`tests/test_raster_crs.py` fails if it does. pyproj treats 6342→32613 as a
sub-millimetre null transform here, so a mismatch is latent rather than
visibly broken — which is why the old one survived for months.

The `depth.prj` WKT in `scenario_writer.py` is a deliberate hand-written
literal (the bytes go to AvaFrame); a test pins its AUTHORITY code instead.

---

## The Zarr store, and the dev fixture

`slope_snowpack.zarr` **was** 78 GB holding 59280 `location` entries for 6565
distinct clusters — the full cluster set appended ~9 times, each copy
byte-identical, at index strides of exactly 6565. It was deduplicated and
rechunked on 2026-10-13 (`dedup_zarr.py`) to **6565 locations, 14 GB,
chunks `(location=256, time=1, layer=338)`**. The **swap ran on 2026-10-19**
(`dedup_zarr.py --skip-write --swap`, after it verified all 30 variables over
32 clusters × 8 timesteps bit-identical), so the deduped store is now the live
one at `cfg.zarr_path`. The duplicated original is kept alongside as
`slope_snowpack.zarr.duplicated` — delete it once you are satisfied; it is
78 GB. Before 10-19 the live store was still the duplicated one and the
deduped candidate sat beside it as `.dedup`, so a note claiming the swap had
happened predated it actually happening.

Measured effect on the full domain, Jan 18: single-snapshot read 173 s → 1.3 s,
`analyze` 25m 08s → ~17 s warm. The feature CSVs are bit-identical before and
after. Two things that surprised us:

- `time=1` chunks **compress worse** (less temporal redundancy inside a chunk),
  so 78 GB / 9 predicted 8.7 GB and the result was 12.5 GB.
- The **first** read of a freshly written store is slow — 7m16s cold against
  ~17 s warm. Don't read a single cold run as a failed optimisation.

The duplication cause is fixed in `snowpack_io._resume_state`: append mode used
to come from `zarr_out.exists()` while the skip-list came from a separate
`xr.open_zarr` in a try/except, so an unreadable store printed "starting fresh"
and then appended a whole second copy. It now refuses and asks for `--rebuild`.
The skip is also per file rather than per batch, so an interrupted batch no
longer re-appends the locations that did land. Pinned by
`tests/test_zarr_cache_resume.py`.

Two things to keep true of any store built from here on:

- Selecting by `int(name.split('_')[-1]) in ids` (the idiom throughout
  `analyze_release_zone.py`) matches **every** copy of a duplicated cluster. On
  the old store the 1608-cluster Jan 18 start zone pulled 14502 locations and
  `analyze` logged "Extracted features for 14502 additional clusters". Output
  stayed correct — the CSV keys by cluster id — only the cost was wrong, so
  this failure mode is invisible except in the log line and the clock.
- `time=1` is right because **every** consumer reads one timestep
  (`isel(time=tidx)` / `sel(time=ts, method='nearest')` in
  `analysis_pipeline`, `analyze_release_zone`, `release_geometry`,
  `snowpack_analysis`); no 3D read spans a time slab, and the HS history behind
  dHS/dt comes from the SMET side, not from here. If that changes, a full
  time-series read of HS is the thing that got worse: 0.1 s → 3.2 s for 1608
  locations.

`make_dev_zarr.py` cuts a smaller fixture — dedup, **dilated** start zone, time
subset, `time=1` chunks:

```bash
python src/avachain/make_dev_zarr.py --toml slopes/little_prof/slope_config.toml \
       --dates 2026-01-18 --pad-days 2 --buffer-m 200
# → snowpack/little_prof/output/dev_snowpack.zarr, 427 MB
python src/avachain/analysis_pipeline.py analyze --toml ... \
       --zarr-path snowpack/little_prof/output/dev_snowpack.zarr --force
```

Be aware it is **mostly redundant now**: it was written when `analyze` took 25
minutes, and the deduped main store does the full domain in ~17 s against the
fixture's ~13 s. What it is still worth using for is a 427 MB store instead of
12.5 GB — a copyable fixture, a cold cache, or a disk-light checkout. Reach for
it for those reasons, not for speed.

Two things to keep in mind when you do:

- The buffer is not optional. The release BFS grows outward from its trigger
  and `_build_scour_depth_map` wants every cluster in the domain, with a
  full-depth fallback for path/deposition clusters. Cut to the start zone
  exactly and those reads miss — and a missing location fails as if it were
  physics. At 200 m the buffer selects 6229 of 6565 clusters, so the speedup is
  dedup + rechunk + time subset, not a smaller cluster count.
- **The full domain stays the acceptance gate.** A subset cannot see
  BFS-escape or anything else domain-scale — same reason the 40–50 Pa `tau_g`
  band needs a unit test rather than Jan 18.

Layer trimming is measured, not assumed: the median Jan 18 profile uses 102 of
338 layers, but across the dilated domain some profile uses all 338, so the
trim currently saves nothing. Don't hardcode 258.

**Units inside the store are metres** for `HS` and element `height` (xsnow
attrs say so), unlike the SMET files below. `_scour_depth_for_cluster` treated
them as cm until 52fe333. With a slab, every scour depth came out 0, and
`scour_depth.tif` (com1DFA's entrainable depth) carried that.

## SMET units — write values in the file's own units, never SI

The SMET header carries `units_offset = ... 273.15 ...` for `TA` and
`units_multiplier = ... 0.01 ...` for `RH` and `HS`, and **SNOWPACK applies
them on read**. So the numbers in the file are °C, percent and **centimetres**
— not Kelvin, fraction and metres. `smet_writer.write_smet` is the only
producer of these files and writes them that way; `nwp_ingest._format_nwp_row`
and `smet_append._format_smet_row` both append into the same files and must
match it.

`smet_append` converted as well until 2026-10-19, so a −10.7 °C row landed as
262.4 in the file and 535.6 K inside SNOWPACK, and HS came out 100× small.
Nothing downstream catches this: SNOWPACK runs happily on 535 K air and the
symptom is nonsense stratigraphy, not an error. A test had even pinned the
divergence (`test_nwp_ingest_convention_differs`) — one file has one units
header, so two writers cannot hold two conventions. Pinned now by
`tests/test_smet_append_units.py`.

The weather cache (`outputs/weather/<station>.parquet`) therefore stores
**HS in cm** too, so the ΔHS propagation in `smet_append` is dimensionally
consistent. It is built by `smet_writer.load_and_convert`; never hand-roll the
CAIC conversions (the raw CSV is tenths of °F, tenths of mph, tenths of W/m²).

## Station outages are filled, per channel, in the weather cache

Ron, 2026-12-16 (`station_fill.py`, `[station_fill]` in the slope TOML, called
by `aws_ingest.fetch_and_cache`). WRF gives TA/RH/VW/DW and shortwave; a SNOTEL
gives snow height **changes**, never its level (LBAC2 is already Sisters' HS
station; GZPC2 for Professor_PTC and Widow). Traps:

- **Use WRF `ISWR_h`, not `ISWR`**: `ISWR` is projected on the file's 38° slope.
  `nwp_ingest` does too since 2026-12-16 (Ron, a lock change: it moves every
  forecast day; bias at Sisters was -220 W/m² by day).
- Professor_PTC and Widow share the CAABT cache, so their `[station_fill]` must
  be identical (a test pins it).
- `smet_append` never rewrites a row. So a row missing a required channel is
  held out of the cache, never written as -999, and a gap of ≤ 3 h at the end
  is treated as late data. At most `max_hours` per channel is filled
  (96 on the three slopes, Ron 2026-12-16; default 48), then T_stable
  holds at the last usable hour.
- The cache's `FILL` column names the filled channels. It is absent when
  nothing is filled, and late observations replace filled hours. SMET rows
  already appended keep the fill until the next survey rewrites them.
- **An outage longer than `max_hours` leaves a hole in the cache**, and when
  the station returns its rows sit after the hole. `smet_append` stops before
  any gap > 3 missing hours (4b85fb0, 2026-12-25), so T_stable holds there
  until late observations fill the cache. Before that, the 12-22 append wrote
  past the 65 h A-Basin hole. The late data could then never reach the SMETs,
  and every Professor_PTC/Widow cluster stopped at 12-19T22. Recovery: cut the
  SMETs back to the restart time and rerun the daily
  (`scratch/ron/smet_gap_1225/`).

## Replay clock — `$AVACHAIN_AS_OF`

`config.replay_as_of()` resolves a simulated UTC "now" from an explicit
argument, else `$AVACHAIN_AS_OF`, else `None` (live behaviour). It is an env
var rather than a flag because `run_daily_<slope>.sh` / `run_<slope>.sh` spawn a
dozen Python subprocesses; exporting once reaches all of them.

Two seams consume it, and they are the only two places the pipeline can see
the future:

- `pipeline_io.discover_surveys(as_of=)` — gate here, not by staging TIFs:
  `step_transport`, `step_avalanche` and `fetch_avalanche_obs` each re-glob
  independently, so one cutoff covers all three.
- `nwp_ingest.get_stable_ts(now=)`.

Two traps when replaying. SMETs must be **truncated to the replay start**, or
`smet_append` short-circuits on `last_ts >= until` and every append is a silent
no-op. And the existing `.sno` restart files are **temporally ragged** (1789
clusters at 2026-01-31, 871 at 02-07, only 505 at season end; the dates match
the 18 `reinit_stats_*.json`), because chained reinit with partial pass-2
reruns strands each scoured group at its own event date — so a coherent start
state needs a seed run, and post-reinit restart coherence is worth asserting.

There is no per-cycle WRF archive for this season, only one rolling file, so
rows after a historical `T_stable` were written later than that date. The NWP
path can be exercised for plumbing but **cannot support a forecast-skill
claim**. From 2026-27
on, `src/avachain/wrf_archive.py` (hourly cron) keeps every cycle of the
slope's grid cell under `work/weather/wrf_archive/<season>/<zone>/<cell>/
<cycle UTC>/`. Read a historical forecast from there, never from
`/ssd/snowpack/fcst/`: the CAIC run **deletes and rebuilds that tree every
morning (~07:40–07:55 local)**, so the live file is always today's cycle. In
that window it is missing, and then present **without its forecast rows**. A
reader there would build a short forecast without any error. Every reader
goes through `nwp_ingest.wait_for_wrf`; a new reader must too. In tests,
`tests/conftest.py` sets the wait to zero.

## Avalanche events and the reinit — Jan 18 is the only avalanche

Ron, 2026-10-27: the only avalanche of the 2025-26 season on Little Professor
is 2026-01-18. Until 6e8f744 the `avalanche` step made all 22 survey periods
avalanches:
- It gave every period listed in `data/boundaries/avalanche_events.json` the
  label `avalanche`, ignoring the label there.
- It appends auto-detected periods to that file, so after one run every period
  was listed.
- `gap_fill` applied `transport_corrected_*` / `avalanche_dhs_*` wherever the
  file existed.

So the forcing before the 10-27 rebuild carried 21 false avalanche corrections,
7 of them before Jan 18. Now:
- A listed period keeps its label: `forcing_pipeline.classify_period`.
- `gap_fill` follows the events file's `transport_corrected` flag:
  `avalanche_correction_path`.
- Every period except 2026-01-14__2026-01-20 is `wind_scour` or
  `no_avalanche`, with no reinit.

Since 2026-12-30 (Ron) a labelled period, scour or avalanche, cuts a cluster only down to
the survey's HS less the station's gain since the event, never by the slab / 80 % guess;
a cluster without a survey HS is left alone. Scour is dated to the end of the strongest
wind, an avalanche to its report, and a CAIC report counts for one period only.
Widow's `[processing] forest_hs_max_m` leaves out clusters outside the start zone that
read forest as > 8 m of snow.

Do not relabel from auto-detection or CAIC hits. Ron's word is the ground
truth.

Three traps in the two-pass rebuild (`run_full_pipeline.sh --reinit`), all
fixed on 10-27:
1. **Pass 2 ran only the scoured clusters** (1b9a384), so 6 145 of 6 565
   `.pro` files ended at the event date.
2. **The Zarr store ended at the event date even after that fix** (ecc823d).
   `run_snowpack.sh`'s build resumes and skips locations already in the
   store, and pass 1 had written all of them. Both passes now run with
   `SKIP_ZARR=1`, and the pipeline then builds once with `--rebuild`.
3. **The reinit stamped `ProfileDate` 12:00 while pass 1 ran to 18:00**
   (3902380). Pass 2 then put scoured clusters back 6 h and rewrote their
   event-day 12:00 profile post-scour. `PASS1_END_TIME` now feeds both, and
   `run_reinit` refuses any `.sno` not at the event time
   (`profile_date_mismatches`).

`analyze` reads `Timestamp(date)`, which is 00:00, so an event-day analysis is
pre-scour. A 12:00 or 18:00 snapshot on the event day is post-scour on the
scoured clusters.

## Season start, the forecast pass and thin days

`docs/season_start.md` is the procedure. The traps:

- **The forecast pass has its own forcing and config.** WRF has no HS, and
  the observed config enforces measured HS, so every forecast stopped with
  `[E] missing { HS }` until 1cc40e2 (while SNOWPACK printed FINISHED).
  `nwp_ingest` writes `input/smet_forecast/` (PSUM, HS nodata), and the
  forecast pass runs `master_config_forecast.ini`, which turns off
  `ENFORCE_MEASURED_SNOW_HEIGHTS` in **both** `[SNOWPACK]` and
  `[SNOWPACKADVANCED]`. Overriding only one leaves HS forcing on. Observed
  SMETs never carry forecast rows. Do not reintroduce append-into-observed.
- **An empty scenario set is a valid result.** On a no-candidate day the
  triggers are the shot locations, `[scenarios] explosive_trigger_points`.
  These are **[lat, lon] points, never cluster IDs**: IDs change with every
  cluster map, the shot locations don't. Any release, model or shot,
  holding < 0.10 m on average is dropped (`MIN_RELEASE_DEPTH_M`). If none is
  left, the set publishes as `status: "no_scenarios"` and the run ends DONE. On such a day `meloche_df` has **no arrest-index columns at all**
  (nothing reached `TAU_G_FEATURE_FLOOR`), so guard column access, not just
  row access.
- **Forced shots are a separate set, not a fallback.** With
  `[scenarios] force_explosive_triggers` (or `--force-explosive-triggers`)
  every run also publishes `<date>/shots[/T_n]`: no initiation gate, and
  `make_release_polygon_2d(rectangle_fallback=False)`, so a shot that does not
  propagate gives nothing (Ron, 2026-11-06: "they will trigger, the question
  is will it propagate"). The no-candidate fallback above still puts shots
  into the model set, with rectangles. `shots/` is not a `T_n` folder, so
  runout's `discover_horizons` never takes it for a horizon, and
  `handoff.publish` of `<date>/` carries it across. `runout_step` runs it as a
  **second runout** (`shot_settings`): `<work_dir>/shots/`, `<publish_root>/
  shots/`, and a generated relabelled path profile. Keeping it a separate run
  avoids teaching the runout's manifest, report and viewer, which all
  parse `T_<int>`, a new label. This is avachain-only: it is not in
  `~/avalanche-release-areas`, and does not belong there.
- **Shot triggers are footprint seeds where `shot_radius_m` > 0** (Ron,
  2026-11-20; Sisters 10 m, others 0). Each shot point triggers at the
  cluster within the radius with the lowest r_c, then highest Π₁, not at the
  cluster under the point. That holds in the no-candidate fallback,
  `shot_locations_only` (Sisters: every shot is the model set's trigger,
  ungated, every day) and the forced-shot set alike. Trigger selection only,
  avachain-only; `release_geometry` is untouched. A features CSV with no
  Sk38 counts as no candidate (first snow; it was a KeyError until 11-20).
- **Shot weights are absolute.** Each shot holds 1/N, and whatever does not
  release is `p_no_release` (Ron, 2026-11-06), so a shot set's weights sum
  to P(release) ≤ 1. Its `params.json` carries `ensemble_weight_total = 1.0`.
  The runout's weighted fractions (`stack_reach_masks`, road and reference
  point summaries, the report curves, impact P, `rethreshold_reach`) divide by
  that, never by `sum(w)`. A new weighted average in the runout must do the
  same, or it silently turns "per shot fired" back into "given release".
  Model sets carry no total and are unchanged. Professor_PTC has it on.
- **Release density is per polygon.** It comes from the clusters inside the
  release polygon (see the standalone section). Its old source, the observed
  release group, is empty on every live day.
- **A survey run killed by a signal must end FAILED.** The scripts trap
  HUP/INT/TERM to exit 128+n before the EXIT trap writes the marker. In tests,
  remember that bash cannot trap a signal that was ignored when it started:
  a pytest run as a background job (`… &`) ignores SIGINT, so start such
  children with default handlers.

## Runout in the chain

- `runout/` is its own uv project with its own venv (`runout/.venv`, built by
  `install.py` when the TOML has `[runout]`). AvaFrame 2.1 needs numpy < 2 and
  xsnow needs numpy >= 2.3, so the two can never share a venv. Don't import
  runout code from avachain or the other way round: `runout_step.py` calls it
  as a subprocess. The runout package is named `scripts`, and its `config.py`
  clashes with avachain's.
- `runout_step.py` reads a release set only after `handoff.verify`: `READY`
  present, and every file matching the manifest's sha256.
- Every runout on the host takes the one `[runout] lock_file`. The 4-sim
  cap is per run; the lock makes it hold across slopes. More than 4 sims at
  once ran the 256 GB host out of memory on 2026-11-02.
- The deployment's runout path profile is `runout/config/paths/Professor_PTC.yaml`,
  with **absolute** `/home/avachain/data/static` paths, because runout's
  `avachain_root` is its per-path work dir. Keep its `display:` in step with
  `little_professor.yaml`.
- Slopes without `[runout]` (all the dev slopes) skip the step.
- **Identical scenarios run once** (Ron, 2026-11-18; `runout_step.merge_view`).
  With the distance caps off the size factors change nothing, so Jan 18 is 15
  distinct runouts in 75 model scenarios and 9 in 45 shots. Each group runs
  once with the summed `scenario_probability` (and `merged_scenarios` in its
  params.json); com1DFA was byte-identical across all duplicates on Jan 18.
  Every weighted product is unchanged, `ensemble_weight_total` too. Counts are
  not: `n_scenarios`, `n_reached`, the unweighted fraction and its Wilson
  interval count distinct runouts. Only `scenario_probability`/`size_factor`
  in params.json and `scenario_id`/`size_factor`/`weight` in release.geojson
  may differ inside a group; a new label field keeps scenarios apart (safe,
  just slower) until it is added to `MERGE_LABEL_*`. The published set is
  never written; the view lives in the runout work tree.
- **Near-identical releases run twice, not 5×** (Ron, 2026-12-01, option 2;
  deployed 12-01; `runout_step.NEAR_*`, `near_runs`, `[runout] merge_near`,
  default on). When the slab propagates, the triggers converge on one slab:
  Jan 18's five triggers give release IoU ≥ 0.991, volumes within 1 % and
  com1DFA reach IoU ≥ 0.98. A scenario joins a group at release IoU ≥ 0.98 and
  volume ratio ≥ 0.98 when everything else the runout reads is identical
  (params outside `NEAR_TOLERATED_PARAMS`, density mean). The group runs its
  first two distinct inputs, **each with half the group's weight**, each with
  its own depth raster and `scour_depth_m` (read only when the scour raster is
  missing); `merged_scenarios`, `near_runs`, `weight_share` and `near_merged`
  in params.json record it. Jan 18: 15 → 6 model runs, 9 → 6 shots; P≥0.5
  area +1.3 %, 146 m² of ~69 000 move > 0.2 (one run per group: 600–1 100 m²,
  hard edges). The 50/50 split matters: dealing the triggers 3/2 (60/40) gave
  694 m². Nightly quiet days merge nothing (fallback rectangles sit apart). It
  is NOT similarity merging in general: 12-01 measured that looser thresholds
  cost real probability error for little saving (scratch/ron/merge_similar/).
  Depth percentiles never merge.
- **The report's uncertainty band is the spread across triggers** (Ron,
  2026-12-02; `runout/scripts/trigger_spread.py`). P(reach road) is computed
  per trigger (per shot in a shot set, where a shot that does not release is
  0), and the band is the trigger-weighted mean ± 1 SD, clipped to [0, 1].
  Its mean is the published weighted P: runs map back to scenarios through
  the release view's `summary.csv` and `merged_scenarios.json` (a scenario
  in a near group takes the mean of the runs that list it). It is not a
  confidence interval and has no model error in it. The Wilson interval
  stays on the unweighted fraction only. Both runs of a near group list the
  whole group, so count represented scenarios as distinct ids
  (`avalanche_stack.n_represented`; summing list lengths reported
  "9 runouts (135)" for 75 scenarios until 12-02).

## ODM survey producer on cron

`run_survey_producer.sh` (poll, process, cleanup) runs every 10 min from the
deployed tree via `/etc/cron.d/avachain-survey_producer`, which
`install.py --survey-producer` writes from `slopes/survey_producer.toml`
`[cron]` (Ron, 2026-12-01; it replaced a loop in a dev checkout). Three traps:
cron's PATH is `/usr/bin:/bin` and `aws` is in `/usr/local/bin` (the script
prepends it); `flock -n -o`, so a detached ODM job never holds the tick lock;
a failing tick alerts once per spell (stamp file in the log dir). The slope
crons then start the full chain within 10 min of the READY marker.
The **bare-rock check** (`rock_check.py`, `[rock_check.<group>]`, Ron 2026-12-28)
reads the delivered DSM on rock visible in the flight's own orthophoto, where
it should read ~0 m, and mails a warning over 0.3 m; it never holds. 12-19 read
+1.0 m on both slopes and 12-26 +0.6 m on Widow, so check it before calling a
loss between two surveys scour. The offset is not uniform (0.66-1.20 m within
100 m) and the Professor sites are all on the southwest edge.
The **height correction** (`survey_tilt.py`, `[survey_tilt.<group>]`, Ron 2026-12-28)
lowers a Professor/Widow survey by a fit through bare rock (and Professor treetops)
before it is differenced, per slope. Every survey with enough rock is corrected (Ron
2026-12-30); a fit outside its limits is used and marked `uncertain`. It must go live
together with a season rebuild on corrected surveys. The **survey grade**
(`survey_grade.py`) is report only: nothing reads it, a `REJECT` is still used. The
READY body's `survey_tilt` says what was done. Before calling a loss between two
surveys scour, check that both or neither were corrected.
The GCP finder runs after ODM in **record-only** mode (`[gcp_check.<group>]`):
DSM minus surveyed height per target found, stored in the READY body, never
an alert or a hold. Do not turn it into a check on 11/29's evidence: targets
read −1.4..+0.4 m on structure-confirmed DSMs, and the finder's own ray
intersection drops targets far from their survey, so it cannot see an offset.

## Forecast days, snapshot time, cron time zone

- **cron reads `/etc/cron.d` in the host's local time** (America/Denver), not
  UTC. The generated file declares `CRON_TZ=` from `[cron] timezone` (default
  UTC). A "13 UTC" job written without it fired at 13:00 MST.
- **The night is two phases** (Ron, 2026-11-18, three slopes on one host).
  The nightly chains start the evening before (Sisters 22:00, Professor 22:10,
  Widow 22:20, `[cron] daily_hour = "HH:MM"`); the cycle date is the UTC
  date, so already the next day, and the WRF file is the same morning cycle
  as at 00:00. The chain runs the runout for T_0 only (`runout_step
  --horizons T_0`, model then shots). Cron runs the later days at `[cron]
  runout_later` (23:45, `--horizons later`, one day per lock turn, under the
  slope's own flock). Every runout waits in `<lock dir>/.runout_queue`:
  each T_0 before any later day, then `[runout] priority` (Sisters 1,
  Professor 2, Widow 3), then arrival; flock alone hands the lock out in no
  order. A runout of some days keeps the cycle's other days in the report
  (carried over when an earlier run finished them, else pending). Checks:
  `report_check` (T_0 out; 03:15, Widow 05:15) and `report_check_all`
  (08:15, `check-report --all-days`: no day still marked
  `<!-- avachain:pending -->`). The 22:00 start puts T_stable at 00 UTC
  (6-hourly WRF rows), so `[nwp] lead_hours` is 66 to reach T_2 at 18 UTC;
  at 60 T_2 is clamped to 12 UTC.
- **One snapshot time per run.** `[scenarios] snapshot_hour_utc` (or
  `--snapshot-ts`) sets the time features, release depth and scour are all
  read at. Without it the historical per-read hours stay (features 00:00,
  depth 12:00, scour 18:00), which the Jan 18 validation path relies on. Do
  not "unify" those without the setting.
- **Forecast-day feature CSVs live in `analysis/forecast/<date>/T_n/`.** CSV
  names carry only the date. If a forecast day's CSVs sat in the analysis dir,
  the observed run of that date could reuse them (analyze skips when its CSVs
  are newer than the store).
- **HS in the store is metres everywhere.** `depth_from_snowpack`'s 0.8 × HS
  fallback divided by 100 until 2026-11-04 (the second time this unit
  mistake was made, after the scour depth). Every fallback release was 100×
  too thin.

## Alerts

`alerts.py` mails the recipients in `~/.config/avachain/alerts.toml` (never
in the TOML: the repo is public) on a FAILED survey, a runout failure, a
failed daily run, and no report by 03:15 local (cron, `check-report`). A new failure path in the run scripts should call `$ALERT`,
and never let an alert change the exit status. In tests, `$AVACHAIN_SENDMAIL`
points at a fake.

## Public profile map

`profile_map.py` rebuilds https://nwp.mtnweather.info/ron/snowpack_pro/live/ in
the nightly and survey runs of every slope whose TOML has `[profile_map]
out_dir` (Ron, 2026-12-28: the live profiles are **public**). It links the live
`.pro` files one by one; never link an output folder (restart files, stores).
Snow height and ski penetration come from SNOWPACK's per-cluster `.smet`, not
the store: the store keeps 338 layers and drops the **top** snow of deeper
profiles (12-28: 981 Widow clusters, all outside the start zone). A failed map
prints a WARNING and never fails the run. An event's own hour in a `.pro` is
already post-reinit; "before" is the step before it.

## Output layout

`output_dir` is slope-namespaced: `outputs/<slope_name>/`. For Little
Professor that means `outputs/little_prof/{analysis,plots,scenarios,...}/`.

Shell scripts that hardcode `outputs/analysis/...` are wrong and have bitten
us: the `reinit_stats` path bug silently made pass 2 of the reinit run rerun
every cluster. Derive paths from `ProjectConfig` properties
(`cfg.analysis_dir`, `cfg.scenarios_dir`, `cfg.pro_dir`, `cfg.zarr_path`) and
pass `--toml` through to subprocesses — a missing `--toml` makes a subprocess
silently fall back to the default `ProjectConfig` and look in the wrong place.

SMET files live under the slope runtime dir (`cfg.slope_dir/input/smet`), not
`outputs/`.

---

## Stale references in the docs

`docs/` predates the repo rename from `snowpack_model_feeder` to `avachain`,
and ~16 references still use the old name:

- **One stale module path** — `docs/TODO.md:20` gives
  `src/snowpack-model-feeder/analysis_pipeline.py`. The real location is
  `src/avachain/analysis_pipeline.py`. A grep against the documented path
  returns nothing; don't conclude the code is missing.
- The rest are old-repo **GitHub URLs** (`docs/project_description.md`) and
  absolute **cron paths** like `/home/ron/snowpack_model_feeder/run_daily.sh`
  (`docs/operational_mode_design_concept.md`, `docs/new_slope_setup.md`).

`docs/TODO.md` is the backlog of record. `CSV_FEATURE_PIPELINE_ISSUES.md` is a
point-in-time audit (2026-10-06) with a status table at the top — its file:line
references have all moved.

**Existing `meloche_features_*.csv` are stale** (θ changed with the estimator
port, so Π₁, the trigger ranking and the whole filter chain changed).
Regenerate before trusting any release polygon.

---

## Git

- `dev` is the active branch; `main` is stable operational.
- When something is deployment-ready, merge **and push both** `dev` and `main`.
  During the 2026-27 season lock, "deployment-ready" means an operational fix
  shown byte-identical on Jan 18 (see *Season lock*); release physics waits.
- The old `science` branch (the ISSW 2026 version, last touched 2026-09-02) was
  deleted in the 2026-11-12 cleanup; tag `v1.0-issw2026` holds its tip. Parked
  work lives in `archive/*` tags (`archive/thin-slab-options`), not branches.
  Delete a feature branch once it is merged.
- Commit messages here explain the *why*, at length, including what was ruled
  out and what measurement justified the change. Match that; follow `git log`.
- Operational deployment lives at `/home/snowpath/avachain/` via `install.py`.

## Long-running processes — always `nohup setsid` (Ron, 2026-11-20)

Anything that can outlive the session runs detached, never as a child of the
Claude shell: reruns of a cycle, rebuilds, reinit passes, acceptance and A/B
runs, deploys, replays. A session that ends kills its children. The 10-29
rehearsal died 2 min into pass 2 that way, and a partial pass 2 cannot be
resumed (SNOWPACK erases its output `.sno` on start).

- Put the steps in a script under `/home/avachain/scratch/ron/<task>/` that
  takes the slope's cron lock (`flock` on `logs/<slope>/.cron_<slope>.lock`)
  when it touches a slope, and ends with a marker line such as
  `RERUN EXIT <rc>`, so the log alone says whether it finished.
- Start it as
  `nohup setsid <script> > <log> 2>&1 < /dev/null & disown`, then check it
  is detached: `ps -o pid,ppid,sid -p <pid>` shows PPID 1 and its own SID.
- `setsid` forks and returns at once when the caller leads a process group,
  so a `tail` right after it reads the log too early. Wait on the marker line
  instead.
- A `pgrep -f` wait loop whose pattern also matches its own command line, or
  a relaunched job, never ends. Match the script path with `^`.

## Verification

Do not report something as working without having run it. For a bug fix,
reproduce the failure first — with synthetic data if needed — then show the
fix changes that specific behaviour. A test that passes before and after the
change proves nothing; check that it fails when the fix is reverted.

## Calibration — deliberate, versioned, and never called validation

Ron, 2026-11-08: this rule **replaced** "never fit or tune to Jan 18". The
chain is an operational tool for competent forecasters who know its limits,
and they are better served by a model anchored to the one event we have. So
the release-area model **is** calibrated to Jan 18, and recalibrated as new
avalanches occur, under these rules:

- **Jan 18 is a calibration target and a regression test, not evidence of
  skill.** Never report Jan 18 IoU as validation once a value was fitted to it.
  The report carries a caveat line for the release model, like the one for the
  runout's τ₀ = 150 Pa (itself fitted to Jan 18; 125 until 2026-12-01).
- **A no-event day says nothing about release area** (Ron, 2026-11-09; this
  replaced "the no-event days are part of every fit", which scored the
  no-event E[area] against its baseline). A day passes without an avalanche
  for reasons the area model does not see: no trigger in the right place,
  a slope hard to trigger across, or an r_c too large. Its potential release
  can be larger or smaller than Jan 18's. So **do not constrain the area on
  no-event days**. Report it, never score it. Those days still bear on
  *initiation* (the trigger gates), and the model false-alarms on 10 of 10
  of them, but area knobs leave the trigger list unchanged.
- **Observed non-triggering constrains propagation.** These are points where a
  trigger was applied and nothing propagated: shots that did not release, and
  skiers. On Jan 18, people skied 10–20 m from the crown without triggering
  it. Score them by putting model triggers there with no rectangle fallback
  (the forced-shot path, `make_release_polygon_2d(rectangle_fallback=False)`).
  A fit that gets Jan 18 IoU by growing the polygon over skied terrain is
  wrong.
- **One free parameter, two at most.** One polygon constrains roughly size
  and maybe position; more knobs fit noise.
- **Pick a knob that changes area smoothly and has a physical reading** —
  e.g. arrest strictness (`C_FIT` in Eq. 20) or a size scaling on A_ca. The Λ
  factors are **dead** while `USE_MELOCHE_ARREST` is on (`_qualifies` returns
  after the Meloche test). Every knob is read from `model_params` at call
  time, so `calibration.apply` setting `mp.C_FIT` reaches both analyze's
  `A_ca_brittle` and the BFS. **Not** the Stauchwall angle or the slab-thickness cap: they move
  polygons in jumps (7 382 / 4 580 / 827 m² at 28 / 29 / 30°), so a fit lands
  on a knife edge. Choose a robust plateau, not the single best point.
- **Start with a sensitivity sweep** on Jan 18: IoU and area against each
  candidate knob, plus the non-triggering points above. Report the no-event
  areas, but don't score them. Pick the knob with the smoothest response.
- **Calibrated values live in the slope TOML `[calibration]`**, with
  provenance: events used, date, objective, commit. The physics stays
  identical to `~/avalanche-release-areas`; only per-slope parameters differ,
  so parity holds. Never edit module-top physics constants to calibrate.
- **Recalibration proposes, it does not apply.** A new event triggers a run
  that refits on all events plus every observed non-triggering point
  (shots, skiers), reports leave-one-out
  results (each event scored by a fit that did not see it), and changes
  nothing until Ron approves.
- **Every report and every metrics run record states the calibration
  version**, so the season's records say which version produced each forecast.
- **Shot outcomes are the main input** (`observations.jsonl`, metrics.py).
  Without them recalibration has one data point per avalanche. Record skier
  and ski-cut non-triggers the same way, with locations.

Fitting material parameters to the *start-zone snowpack distribution* (e.g.
G_wl so the start-zone median Π = 1) is a different thing and stays allowed:
its target is the snowpack, not the crown.
