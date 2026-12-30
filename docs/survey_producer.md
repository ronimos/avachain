# Avachain survey producer

2026-12-30 · Ron Simenhois. Setup and operating detail: [deployment.md](deployment.md) §2.0.

## What it is

The survey producer turns drone photos into the snow-height maps that the avalanche model runs on. It runs by itself, with no one starting it, and replaced SiteScan on 2026-11-30.

- **In:** a folder of drone photos and positioning files that the field crew uploads to S3.
- **Out:** one snow-height map (GeoTIFF) per slope, plus a small READY file that tells the model a new survey is waiting.
- **How:** it builds a snow surface from the photos with ODM (OpenDroneMap), places it on the map, and subtracts the bare-ground elevation model.
- **Slopes:** Sisters is processed alone. Professor and Widow are flown together and processed as one job.

The producer stops at delivery. SNOWPACK, release areas and runout belong to the survey run that starts afterward.

## Steps and timing

Expect the snow height about 2 to 3 hours after the upload ends. The model results follow 2 to 5 hours after that.

![Timeline of flight day 2026-12-19, Mountain time: most of the time before delivery is waiting, not processing](figures/survey_producer_timeline.png)

*Flight day 2026-12-19, Mountain time, from end of upload to delivery.*

Sisters waited longer because only one ODM job runs at a time.

| Step | When | Typical time |
| --- | --- | --- |
| 1. Check S3 for a new flight | Every 10 minutes, all day | Seconds |
| 2. Wait until the upload is finished and complete | After the last file arrives | 20 to 30 min |
| 3. Download | As soon as the folder is complete | About 1 min per folder |
| 4. Wait for the partner flight | After the last download | 60 min |
| 5. Select photos | When the job starts, never between 21:00 and 05:00 | Under 2 min |
| 6. Run ODM | Right after selection | About 30 min |
| 7. Realign the surface | Right after ODM | About 1 min |
| 8. Snow height, quality checks and delivery | Right after realignment | About 5 min |
| 9. Archive the surface in S3 | After delivery | Minutes |
| 10. Survey run: SNOWPACK, release areas, runout | Next 10-minute check of that slope | 2 to 5 h |
| 11. Clean up | 7 days after the survey run finishes | Seconds |

Steps 1 to 9 and 11 are the producer. Step 4 applies to every flight, including Sisters. A flight that is ready after 21:00 starts at 05:00.

## Finding and downloading a new survey

A scheduled job checks S3 every 10 minutes, day and night. Nobody has to announce a flight.

1. **Recognize it.** The folder name must be `YYMMDD_site_sz_rtk` or `YYMMDD_site_full_rtk`, for example `261229_widow_sz_rtk`. Anything else, and any flight before 2026-11-20, is ignored.
2. **Wait for the upload to finish.** The folder must stay unchanged for 20 minutes. If the crew uploads a file named `UPLOAD_DONE` last, this wait is skipped.
3. **Check that it is complete.** Each flight segment needs its positioning files (MRK and OBS), and the MRK must list as many shots as there are photos. An incomplete folder gets 20 more minutes. After that it is processed anyway, with an alert and a note in the delivery record.
4. **Download.** 1 to 3.4 GB per folder, which takes about a minute.

If a folder changes after download, an alert goes out. It is downloaded again only if it has not been delivered yet.

## Image selection and ODM

**Selection keeps about one photo in five.** Flights overlap far more than ODM needs. Photos are dropped whole; they are not cropped.

- First it drops photos that barely see the slope, such as those taken in transit.
- Then it drops redundant photos, as long as each 2 m ground cell keeps at least 12 useful views from at least 3 directions, where the flight had that many.
- Typical result: Professor and Widow 175 of 912 photos, Sisters 126 of 681 (2026-12-29).
- The cost is some accuracy: on the October ground flight the surface error was 0.070 m, against 0.047 m with all photos. The full photo set stays in S3, so a full rerun is always possible.

**ODM builds the surface.** It finds matching points between photos, builds a dense point cloud, and writes a surface model (DSM) and an orthophoto at 5 cm.

- One ODM job runs at a time on the server. The oldest flight goes first.
- No job starts between 21:00 and 05:00, to leave the server to the nightly model runs. A job already running is allowed to finish.
- Ground control targets are not used in the fit, because snow buries them.

## Realignment

Every survey is moved into the ground model's coordinate frame, right after ODM and before the snow height is calculated. The drone's positions come out in a global frame (ITRF), while the ground model is in NAD83(2011). The gap is about 1.36 m east, 0.51 m north and 0.84 m vertical.

| Slope | How it is placed | What confirms it |
| --- | --- | --- |
| Professor and Widow | The calculated frame shift, the same for the whole surface | Nothing independent: there are no fixed structures. Bare rock is checked, but only triggers a warning |
| Sisters | Fixed structures (shelter, exploders) matched to the snow-free surface | The result must agree with the calculated frame shift within 0.5 m, otherwise the survey is held |

**This does not remove every height error.** Before the correction below, Professor and Widow surveys read up to about 1 m too high, and unevenly across the slope. On 2026-12-29, bare rock read +0.72 m on Professor and +1.06 m on Widow.

**Height correction from rock and trees (live since 2026-12-30).** A second step, for Professor and Widow, fits one height or a tilted plane through rock that is bare in that flight's own orthophoto, plus treetops on Professor, and subtracts it. Every survey with enough visible rock is corrected. A poor fit is still used, but marked uncertain. It went live together with a rebuild of both slopes on corrected surveys, because the first corrected survey would otherwise have looked like sudden snow loss.

## Quality checks

Two groups of checks can stop a survey. The others only warn or keep a record.

**1. Did ODM work?** A failure here holds the whole flight.

| Check | Passes when | A failure means |
| --- | --- | --- |
| Photos aligned | At least 95% of the photos are placed, in one connected model | Part of the slope is missing or weakly tied together |
| Reprojection error | At most 1.0 pixel | The camera positions do not fit the photos well |
| Ground resolution | At most 7 cm per pixel | Flown too high |
| Structure fit (Sisters) | At least 3 usable structures, heights within 0.15 m of their plane | The placement cannot be trusted |
| Structures against frame shift (Sisters) | Within 0.5 m in every direction | Either the structure fit or the base position is off |

**2. Does the snow height make sense?** The survey check runs inside the slope boundary before delivery, and again when the model run starts.

| Measure | Warning | Fail |
| --- | --- | --- |
| Shallowest 10% of the snow, which should be near zero | More than 1.5 m from zero | More than 6 m from zero: the height systems are mixed up |
| Coverage of the slope boundary | None | Under 50% |
| Share of 10 m blocks whose change since the last survey is over 3 m from the station's change | Over 25% | Over 40%: usually a broken surface |
| Median block's change against the station's | Over 1.5 m off | Over 2.5 m off |

- **PASS:** delivered.
- **WARN:** delivered, and the model run sends an alert. Look at the survey, because heavy snowfall and a height error can look alike here.
- **FAIL:** not delivered. A person decides.

**3. Warning or record only**

- **Bare rock (Professor and Widow).** Rock that shows in the orthophoto should read about 0 m. More than 0.3 m sends a warning, and the survey is still delivered.
- **Ground control targets.** Any target the software finds is compared with its surveyed height and recorded. Most are buried, and the readings scatter too much to act on.

**Survey grade (live since 2026-12-30, report only).** Each survey also gets a grade from its start zone. The worst measure sets the grade.

| Measure in the start zone | GOOD | REVIEW | REJECT |
| --- | --- | --- | --- |
| Lumpy surface: cells over 1 m from their surroundings | Up to 10% | 10 to 20% | Over 20% |
| Cells more than 0.5 m below ground | Up to 3% | 3 to 10% | Over 10% |
| Height error on bare rock | Up to 0.2 m | Over 0.2 m | Over 0.5 m, after correction only |
| Change against the station | Up to 0.5 m | Over 0.5 m | Never |

A REVIEW or REJECT is mailed, but the survey is still used. The limits rest on about five known bad surveys, so expect to adjust them.

## Delivery and what happens next

Snow height is the realigned surface minus the bare-ground model of that slope. Nothing is clipped, filled or smoothed, so negative values stay visible to the checks.

1. The producer writes `YYMMDD_slope_snowHeight.tif` into the slope's survey folder.
2. It then writes `YYMMDD_slope_snowHeight.READY`. This file holds the full record: flights used, realignment, quality results and any reason a person gave.
3. The slope's own scheduled job finds the READY file within 10 minutes and starts the survey run.
4. That job renames the marker as it goes: READY, RUNNING, then DONE or FAILED.
5. The surface model is copied to S3. A failed copy sends an alert but does not undo the delivery.

A survey older than one already delivered for the same slope is refused.

## Notifications

Alerts go by email to the recipients configured on the server. A clean delivery sends nothing.

| Email | What it means | What to do |
| --- | --- | --- |
| Incomplete, processing anyway | Photos or positioning files are missing after the extra wait | Check the upload with the crew |
| Changed after download | Files in S3 changed after they were fetched | Nothing if not yet delivered. Otherwise decide whether to redo it |
| Processing FAILED or died | ODM or another step crashed | Read the log named in the email, then rerun or skip |
| On HOLD | A quality check failed and nothing was delivered | Deliver with a reason, or skip |
| Snow height is off on bare rock | Professor or Widow reads more than 0.3 m on bare rock | Treat snow changes since the last survey with caution |
| DSM upload to S3 FAILED | The survey was delivered, but its archive copy was not | Run the retry command in the email |
| Producer cron tick failed | The scheduled job itself is failing | Check the producer log. Sent once per outage, not every 10 minutes |

Hold emails include the check results and the exact commands to deliver or skip.

## When a survey is held or fails

A held or failed survey waits for a person, and **newer flights of the same slope wait behind it**. Surveys must reach the model oldest first, so a hold should be settled before the next flight.

- **Deliver it anyway** when the problem is understood: `deliver --force-hold "reason"`.
- **Accept a real change** when the survey check failed because of a large avalanche or extreme loading: `deliver --force-check "reason"`. This cannot override a height-system or coverage failure.
- **Skip it** when the survey is bad: `resolve --id 261210_profwidow --skip "reason"`. It is never delivered, and newer flights can proceed.

The reason is saved with the survey. Professor and Widow are held together: if one fails, neither is delivered.

Example: on 2026-12-29 ODM crashed on Sisters. It was rerun by hand, the structures disagreed with the frame shift by up to 0.84 m, and it was delivered on the frame shift the next morning with that reason recorded.

## Storage, cleanup and where things live

Photos and ODM working files are deleted from the server 7 days after the model run finishes, or 7 days after a survey is skipped. Held and failed surveys are never cleaned up. The original photos stay in S3.

| What | Where |
| --- | --- |
| Uploaded photos | S3, `avachain/raw/` |
| Archived surface models | S3, `avachain/dsm/`, one folder per slope |
| Delivered snow heights and markers | `/home/avachain/data/surveys/snow_height/`, one folder per slope |
| Job logs, state and quality results | `/home/avachain/work/survey_producer/groups/` |
| Scheduled job log | `/home/avachain/logs/survey_producer/` |
| Settings | `slopes/survey_producer.toml` |
| Code | `src/avachain/survey_producer.py`, with photo selection and ODM in the separate `uas_pipeline` repository |

Kept after cleanup: positioning files, the final surface model, the orthophoto, the quality results, the ODM report and the delivered files.

To see where every flight stands, run `survey_producer.py --config slopes/survey_producer.toml status`.

## Known limits

- **A broken surface can still pass.** Professor 2026-12-29 aligned all 175 photos and passed the survey check, yet 13 to 16% of its start zone read below ground. Smooth, flat-lit snow gives ODM little to match. The survey grade is meant to flag this.
- **Professor and Widow have no independent position check.** If the base station moved, only the bare-rock warning and the survey check could notice.
- **Height error looks like snow.** The correction reduces the error but does not remove it, so a small change between two Professor or Widow surveys may not be real.
- **Too little visible rock means no correction.** Widow 2026-12-07 is an example.
- **A flight that never uploads raises no alert.** The producer does not know the flight schedule.
- **The flying itself is outside the producer:** flight plan, base station setup, photo exposure and upload are up to the field crew.
