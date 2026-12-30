# avachain backlog

**Updated:** 2026-12-30, reordered with Ron 2026-12-29. Work from the top down.
The previous file, with the measurements and the rejected attempts behind many items, is
[`archive/TODO_until_2026-12-29.md`](archive/TODO_until_2026-12-29.md) ("old file" below).

The season lock applies (CLAUDE.md): items marked **[lock]** change the operational model, so Ron decides each one.

---

## 1. Now

- [x] **Professor and Widow live on the rebuilt season** (2026-12-30): corrected surveys, snow removed only down to what the
  survey shows, one CAIC report for one period. Professor's 12-19 and 12-29 surveys are left out (broken surfaces).
- [ ] **Check the first reports and nightlies after the swap** (Professor, Widow), and the profile map.
- [ ] **Widow (tree mask) and Sisters rebuilds** (Ron, 2026-12-30, approved to go live). They run on copies the night of
  12-30. Check before and after first: snow removed, heights, slab density, release size and depth; stop if anything looks
  wrong. The tree mask is on `feat/widow-tree-mask`; without it about 1 050 forest clusters hold 5-12 m of snow.
  - Trap: a period already listed in the events file gets no reinit, so relabelling alone does not redo a cut.
- [ ] **Sisters runouts go too far** (Ron, 2026-12-15). com1DFA on the test copy's releases, 2026-12-29: turning
  entrainment off or raising τ₀ to 300 Pa still leaves Sisters 3, 4 and 6 on the road. With the observed crown depths and
  τ₀ 150, Sisters 2, 4 and 6 come out close; 3 still goes too far and 1 stops too high. **Release depth is the main
  cause; keep τ₀ and entrainment.** Next: why the model slab is 0.7-1.4 m thick (basal weak layer?).
  - **Observed, 2026-12-22 shots (Ron):** Sisters 1, 2, 3 and 6 stopped about 30 m up the slope from the road; Sister 4 reached
    the inside lane. D1, and D1.5 in Sister 4. Crowns about 20 cm, Sister 4 about 40 cm; the model releases 0.7-1.4 m.
  - **Second yardstick:** the CDOT/CAIC highway records from 2021 on
    (`static/Sisters/source/SevenSistersAvys2021toPresent.xls`): size and terminus per path.
  - Then the same check on Widow. τ₀ = 150 Pa was fitted on Little Professor only.
  - The new snow cut makes the releases deeper (Sisters 0.63 -> 1.14 m,
    Widow 0.81 -> 1.56 m, mean depth on 12-27).
  - Open: start-zone clusters the survey reads at or below ground were left too high in the 12-29 tests (15 % at
    Sisters, 20 % at Widow). Measure it again on the live state.

## 2. Next

- [ ] **Survey height error at Professor and Widow:** read the 12-29 ODM tests (rolling shutter, all photos), then the
  longer status email to Ryan. The base logs, asked for by email on 2026-12-30, give a PPK check of each flight.
- [ ] **General file clean-up** (Ron, 2026-12-30), once the new state has run well for a few days. List first, with
  sizes and what each item holds; delete only what Ron approves. Look at: about 95 folders in `scratch/ron` (rebuild
  copies, ODM tests), the `*.pre_corrected_1230` state, `little_prof` replay and ablation slopes, untracked files in
  the repo root, merged branches and old worktrees. The disk is 89 % full (3.3 TB free).
- [ ] **Look back at REVIEW surveys** when the next one arrives: keep it, or drop it and fill from the last good one
  (Ron, 2026-12-30). Only the report-only grade is built.
- [ ] **Mitigation and highway avalanches missing from the CAIC feed.** They come through another channel (Ron is
  looking into it). Until then they are entered by hand before the survey run. A late report also cannot change a
  period that is already auto-labelled, and `extract_observation` reads old field names, so size and trigger are empty.
- [ ] **Skip scenarios and runout after a calm spell** (Ron, 2026-12-01). Decide: what calm means and for how many
  days, whether T_1/T_2 count, what the report says on a skipped day, and what forces a fresh set (new survey,
  calibration change, weekly). Design notes in the old file.
- [ ] **Crown check that asks by email.** Built, not live, weak: it missed the 12-26 slide and raised false alarms.
  Improve it or drop it.
- [ ] **`cluster_update` can never split** with this few surveys: its rule asks for more than its own shuffled null
  can give (1.00). It also reads held surveys. Fix it or take it out of the run.

## 3. When more data comes in

- [ ] **[lock] Recluster check for Professor and Widow** at 6-8 surveys each (4 each on 12-29). Same method as Sisters:
  trial map scored on surveys it never saw. A new map means another rebuild of that slope.
- [ ] **Learned fill between surveys**, one model per slope. Retest as flights arrive. On 12-29 nothing beat the
  station fill reliably, so the live fill stays.
- [ ] **How much snow an avalanche period removes** (parked by Ron, 2026-12-29). The label says when, not where: wind
  and avalanche loss in one period need separate treatment. Case: Sisters 12-19 -> 12-22, details in the old file.
- [ ] **Recalibrate the release model** after new avalanches, by the rules in CLAUDE.md. Kept for it: the 2026-12-26
  Little Professor slide (outline and crown depth). Bring `BFS_ADJACENCY` and `POLYGON_PIECE` along.
- [ ] **Fixed structures or checkpoints at Professor and Widow**, so their surveys can be placed like Sisters'.

## 4. Standalone repo first, or after the season

- [ ] **[lock] Release depth 3-4x the observed slab** (Jan 18: model 1.38 m, observed 0.36 m slope-normal). The main
  cause of the Little Professor overreach; τ₀ cannot absorb it. First job in `~/avalanche-release-areas`.
- [ ] **Flank mixed-mode fracture**, in the standalone.
- [ ] **Where a release ends on steep ground** (Sisters). The 29° Stauchwall cannot close one there. Redrawn start
  zones for Sisters 1, 4 and 6 went live 2026-12-29; Sisters 1 and 2 still fill almost the whole zone on big days.
- [ ] **Trigger ranking follows slab thickness, not stability.** Next idea: skier stability at each cluster's own
  slope. Tried and rejected options are in the old file.
- [ ] **Pick the weak layer by outcome** (run each candidate, rank by the resulting size).
- [ ] **θ validity:** 97 % of Jan 18 start-zone clusters fall below Meloche's valid range.
- [ ] **Λ and thickness drop/rise factors (0.20 / 0.30) are guesses.** They only act with the Meloche arrest off.
- [ ] **Cross-slope elastic length Λ_III:** waits for Gaume's formula. A constant ratio changes nothing (old file).
- [ ] **Anisotropic BFS rings** (Ron's idea, 1.6x along-slope), and the BFS on the 1 m grid.
- [ ] **Downslope arrest from τ_g < τ_p** in place of the slope angle.
- [ ] **Entrainment below the snowpack domain:** outside the path polygons the flow entrains nothing.

## 5. Low priority

**Code**
- [ ] Two writers of `all_start_zone_features_<date>.csv` (`analyze_release_zone`, `reinitialize_snowpack`).
- [ ] Duplicate cluster IDs resolve by input order (`keep='first'`) when the features are built.
- [ ] A second copy of the E and σ_t fits in `snowpack_analysis.py` (the `*_raw` lines).
- [ ] Slope and aspect grids that assume 1 m pixels: `avalanche.py`, `snowpack_analysis.py:128`.
- [ ] Duplicated logic in `analyze_release_zone.py` and `scripts/visualize_snowpack.py`.
- [ ] `scripts/compare_reinit_runs.py` is a leftover from ISSW: delete it.

**After the season: refactor the code** (Ron, 2026-12-30). Goal: fewer files, laid out so the chain is easy to follow.
- [ ] Map first: what each of the 56 modules in `src/avachain` does, who calls it, and what nothing calls any more.
- [ ] Group by step (surveys, forcing, snowpack, release, runout hand-off, reports and alerts), merge small modules that
  only serve one other, and split the largest (`release_geometry` 2 254 lines, `analysis_pipeline` 2 177,
  `survey_producer` 1 737, `forcing_pipeline` 1 634).
- [ ] One run script for all slopes instead of a generated pair per slope; retire one-off scripts and dev slopes.
- [ ] Same for the tests (92 files) and docs: one file per area.
- [ ] Rules: after the season lock is lifted, no physics change in the same commit, output byte-identical on Jan 18 at
  every step, and the flat import convention decided on purpose (keep it, or move to a real package once).

**Speed**
- [ ] Rerun only the clusters a survey changed; keep the Meloche features between runs.

**Research**
- [ ] Wind redistribution between surveys. WindNinja was tried, performed poorly and is not used.
- [ ] Probabilistic boundary model: needs 3-5 more events. Then the Λ sign, the threshold and Bayesian updating.
- [ ] P_unstable: follow-ups only if a reviewer asks.
- [ ] Merging clusters that have converged; cluster quality report per survey. Design notes in the old file.
- [ ] Automatic start-zone outlines; InSAR snow depth as an input; more paths (Star Mountain, Muleshoe).

**Documentation**
- [ ] Setup and data guide for a new team member.
- [ ] Better Jan 18 photo with a Google Earth overlay.

---

## Closed in the 2026-12-29 cleanup

Open in the old file, but done or overtaken:

- **Running every day now:** daily SMET append, incremental SNOWPACK, daily scenarios, three-day WRF forecast,
  survey back-correction, Zarr append, more than one reinit per season.
- **Runout:** `scour_depth.tif` as entrainable depth, the US-6 road layer, the observed-release run, and the
  Jan 18 friction fit (samosAT τ₀ 150 Pa, in place of the Voellmy μ/ξ plan).
- **Paths:** Seven Sisters and Widow are live.
- **Clustering:** the recluster check for Sisters, native points against the 1 m grid (1 m grid in use).
- **Release model:** Jan 18 re-run against the standalone (calibrated 2026-11), size-factor tuning (the factors do
  nothing with the distance caps off), Meloche arrest documentation (on since 2026-10-23).
- **Fixed in code:** `min_depth_cm` is applied, the store resume logic. The two other ISSW scripts are gone.
- **Folded into section 1:** wind-scour periods reinitialised on first sight.
- **Dropped:** cross-date runs for Jan 10/14/17, `--restrict-to-release-area` check, probabilistic polygons in the
  runout ensemble, `compare_wl_methods.py` rename (the file is gone), a τ_p random field (the old file says why).
