"""Tests that install.py's templates and the scripts on disk agree.

Two fixes have now been lost to generator/generated divergence:

  * the reinit_stats path was corrected in run_little_prof.sh but not in
    install.py, so `install.py --force` silently reverted it to the
    un-namespaced outputs/analysis/ -- which makes reinit pass 2 rerun every
    cluster instead of the scoured set;
  * the MeteoIO METEO/SNOW plugin lines existed in the pre-rename
    master_config.ini but not in the template that replaced it, so SNOWPACK
    could not start at all.

Both were invisible until something actually ran. So these tests assert the
generated artifacts match what install.py would produce *now*, and that the
per-cluster terrain wiring is present in the template rather than only in a
file someone hand-edited.
"""
import importlib.util
import os
import signal
import shutil
import sys
import time
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SLOPES = ["little_prof", "little_prof_replay", "little_prof_replay_jan"]


@pytest.fixture(scope="module")
def install():
    spec = importlib.util.spec_from_file_location("install_mod", REPO / "install.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["install_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


def _cfg(slope: str) -> dict:
    with open(REPO / "slopes" / slope / "slope_config.toml", "rb") as fh:
        return tomllib.load(fh)


@pytest.mark.parametrize("slope", SLOPES)
class TestOnDiskMatchesTemplate:
    """The committed scripts must be exactly what install.py renders."""

    def test_run_snowpack_matches(self, install, slope):
        on_disk = (REPO / "slopes" / slope / "run_snowpack.sh").read_text()
        assert on_disk == install._render_run_snowpack(_cfg(slope)), (
            f"slopes/{slope}/run_snowpack.sh has drifted from install.py's "
            f"template -- a hand edit here is reverted by --force")

    def test_run_daily_matches(self, install, slope):
        on_disk = (REPO / f"run_daily_{slope}.sh").read_text()
        assert on_disk == install._render_run_daily(_cfg(slope)), (
            f"run_daily_{slope}.sh has drifted from install.py's template")

    def test_run_operational_matches(self, install, slope):
        on_disk = (REPO / f"run_{slope}.sh").read_text()
        assert on_disk == install._render_run_operational(_cfg(slope)), (
            f"run_{slope}.sh has drifted from install.py's template")

    def test_master_config_matches(self, install, slope):
        on_disk = (REPO / "slopes" / slope / "config" / "master_config.ini").read_text()
        assert on_disk == install._render_master_ini(_cfg(slope)), (
            f"slopes/{slope}/config/master_config.ini has drifted")


class TestMeteoIOPluginsDeclared:
    """Without these SNOWPACK aborts before reading any data."""

    @pytest.mark.parametrize("slope", SLOPES)
    def test_input_plugins(self, install, slope):
        ini = install._render_master_ini(_cfg(slope))
        inp = ini.split("[INPUT]", 1)[1].split("[", 1)[0]
        assert "METEO      = SMET" in inp, "No plugin defined for METEO"
        assert "SNOW       = SMET" in inp

    @pytest.mark.parametrize("slope", SLOPES)
    def test_output_plugins(self, install, slope):
        ini = install._render_master_ini(_cfg(slope))
        out = ini.split("[OUTPUT]", 1)[1].split("\n[", 1)[0]
        assert "METEO                = SMET" in out
        assert "SNOW                 = SMET" in out


class TestPerClusterTerrain:
    """Each cluster must run on its own slope angle and aspect.

    Before this, template.sno baked in the slope-level 38 deg / 90 deg, so all
    6565 clusters were simulated at that geometry while their true terrain
    spanned 8-81 deg and 1-356 deg -- inflating tau_g = rho g h sin(psi) by a
    median 1.28x (p95 2.0x).
    """

    def test_template_sno_uses_placeholders(self, install):
        sno = install._render_template_sno(_cfg("little_prof"))
        assert "SlopeAngle       = WRFSLOPE" in sno
        assert "SlopeAzi         = WRFAZI" in sno
        # The old slope-wide bake-in must be gone.
        assert "SlopeAngle       = 38.0" not in sno

    @pytest.mark.parametrize("slope", SLOPES)
    def test_run_snowpack_reads_terrain_from_smet(self, install, slope):
        sh = install._render_run_snowpack(_cfg(slope))
        assert "/^slope_angle/" in sh, "slope angle not read from the SMET header"
        assert "/^slope_azi/" in sh

    @pytest.mark.parametrize("slope", SLOPES)
    def test_run_snowpack_substitutes_terrain(self, install, slope):
        sh = install._render_run_snowpack(_cfg(slope))
        assert 's/WRFSLOPE/$sang/g' in sh
        assert 's/WRFAZI/$sazi/g' in sh

    @pytest.mark.parametrize("slope", SLOPES)
    def test_hs_forcing_projected_on_the_run_slope(self, install, slope):
        # Vertical HS must reach SNOWPACK x cos(slope), with the .sno's
        # (clamped) SlopeAngle, or every pack is built 1/cos too thick.
        text = install._render_run_snowpack(_cfg(slope))
        assert "HS::filter1    = MULT" in text
        assert "HS::arg1::CST  = $hs_factor" in text
        assert "/^SlopeAngle/" in text and '"$cluster_sno")' in text
        # the factor is read after the .sno for this run is in place
        assert text.index('hs_factor=') > text.index('cp "$restart_sno" "$cluster_sno"')

    @pytest.mark.parametrize("slope", SLOPES)
    def test_steep_slopes_are_clamped(self, install, slope):
        """46 of 6565 clusters exceed 55 deg; p99 is 49.7 deg."""
        sh = install._render_run_snowpack(_cfg(slope))
        assert "MAX_SLOPE_DEG=55.0" in sh
        assert "n_clamped" in sh, "clamping must be reported, not silent"

    @pytest.mark.parametrize("slope", SLOPES)
    def test_fallback_to_slope_level_values(self, install, slope):
        """A SMET with no slope headers falls back, rather than emitting empty."""
        sh = install._render_run_snowpack(_cfg(slope))
        assert "DEFAULT_SLOPE_ANGLE" in sh and "DEFAULT_SLOPE_AZI" in sh


class TestSlopeNamespacedPaths:
    @pytest.mark.parametrize("slope", SLOPES)
    def test_no_unnamespaced_output_paths(self, install, slope):
        """outputs/analysis/ (no slope) once made reinit pass 2 rerun everything."""
        sh = install._render_run_operational(_cfg(slope))
        assert "outputs/analysis/" not in sh
        assert '"$AVA_ANALYSIS_DIR/cluster_map.npy"' in sh

    @pytest.mark.parametrize("slope", SLOPES)
    @pytest.mark.parametrize("render", ["_render_run_operational", "_render_run_daily"])
    def test_no_path_is_rebuilt_from_the_repo(self, install, slope, render):
        """A deployment relocates analysis/logs/scenarios via [paths]; a script
        that rebuilds $PROJECT_DIR/outputs/... would ignore it."""
        sh = getattr(install, render)(_cfg(slope))
        code = [l for l in sh.splitlines() if not l.lstrip().startswith("#")]
        assert not [l for l in code if "outputs/" in l or "snowpack/" in l]
        assert "--print-paths)" in sh and 'eval "$AVA_PATHS"' in sh
        assert "SLOPE_DIR=${SLOPE_DIR:-$AVA_SLOPE_DIR}" in sh
        assert "LOG_DIR=$AVA_LOGS_DIR" in sh

    @pytest.mark.parametrize("slope", SLOPES)
    def test_every_python_entry_point_gets_toml(self, install, slope):
        """Without --toml a subprocess silently uses the default slope's paths."""
        sh = install._render_run_operational(_cfg(slope))
        for mod in ("forcing_pipeline", "analysis_pipeline", "nwp_ingest",
                    "smet_append", "snowpack_cycle"):
            assert f"src/avachain/{mod}.py --toml $TOML" in sh, mod


class TestSurveyFlow:
    """Survey arrival: detect events on the new pair, re-run from the last survey."""

    @pytest.mark.parametrize("slope", SLOPES)
    def test_detection_runs_before_gap_fill(self, install, slope):
        sh = install._render_run_operational(_cfg(slope))
        i_tr, i_av = sh.index("$PIPELINE transport"), sh.index("$PIPELINE avalanche")
        assert i_tr < i_av < sh.index("$PIPELINE gap_fill")

    @pytest.mark.parametrize("slope", SLOPES)
    def test_snowpack_goes_through_the_survey_cycle(self, install, slope):
        sh = install._render_run_operational(_cfg(slope))
        assert "survey --survey-date $SURVEY_DATE" in sh
        assert "run_snowpack.sh" not in sh          # no direct, unanchored runs

    @pytest.mark.parametrize("slope", SLOPES)
    def test_observations_after_the_survey_are_appended(self, install, slope):
        sh = install._render_run_operational(_cfg(slope))
        assert sh.index("$PIPELINE smet") < sh.index("$SMET_APPEND") < sh.index("$NWP --lead-hours")

    @pytest.mark.parametrize("slope", SLOPES)
    def test_survey_run_fetches_station_data_first(self, install, slope):
        """A survey arrives at any hour. Without the fetch, the station cache ended at
        the last nightly's data and the survey cycle ran past its forcing (Sisters
        261124 failed at Step 3, 2026-11-30). Fetched only before the append, it came
        after gap_fill, which needs the station at the survey hour (Sisters 12-03
        failed at Step 2): it comes before every step that reads the cache."""
        sh = install._render_run_operational(_cfg(slope))
        assert 'AWS="python $PROJECT_DIR/src/avachain/aws_ingest.py --toml $TOML"' in sh
        assert sh.count("\n$AWS\n") == 1
        assert sh.index("survey_check.py") < sh.index("\n$AWS\n") < sh.index("$PIPELINE resample") \
            < sh.index("$PIPELINE transport") < sh.index("$PIPELINE gap_fill") \
            < sh.index("$PIPELINE smet") < sh.index("$SMET_APPEND\n") < sh.index("$NWP --lead-hours")

    @pytest.mark.parametrize("slope", SLOPES)
    def test_smet_dir_default_exists(self, install, slope):
        """Defaulted to a nonexistent outputs/smet, so SNOWPACK found no input."""
        sh = install._render_run_snowpack(_cfg(slope))
        assert 'SMET_DIR=${SMET_DIR:-$SLOPE_DIR/input/smet}' in sh
        assert "outputs/smet" not in sh


class TestDateHandling:
    @pytest.mark.parametrize("slope", SLOPES)
    def test_edate_is_conditional_like_bdate(self, install, slope):
        """Unconditional T18:00 made "...T12:00T18:00" -> Date object undefined."""
        sh = install._render_run_snowpack(_cfg(slope))
        assert '[[ "$EDATE" != *T* ]] && EDATE="${EDATE}T18:00"' in sh
        assert '[[ "$BDATE" != *T* ]] && BDATE="${BDATE}T18:00"' in sh


class TestSuccessDetection:
    @pytest.mark.parametrize("slope", SLOPES)
    def test_checks_the_string_snowpack_actually_prints(self, install, slope):
        """SNOWPACK 3.7.x never prints "done!"; the season logs have 0 matches."""
        sh = install._render_run_snowpack(_cfg(slope))
        assert 'grep -q "FINISHED running"' in sh
        assert 'grep -q "done!"' not in sh

    @pytest.mark.parametrize("slope", SLOPES)
    def test_also_requires_the_restart_artifact_at_the_end_date(self, install, slope):
        """A non-empty .sno is not enough: a run stalled on HS=-999 leaves one
        at its begin date and still prints FINISHED (behaviour pinned in
        test_run_snowpack_restart.py)."""
        sh = install._render_run_snowpack(_cfg(slope))
        assert '[[ "$pdate" == "${EDATE:0:16}" ]]' in sh


class TestDailyFlow:
    """The daily forward was a hand-written run_daily.sh hardwired to little_prof."""

    @pytest.mark.parametrize("slope", SLOPES)
    def test_daily_is_slope_namespaced(self, install, slope):
        sh = install._render_run_daily(_cfg(slope))
        assert f"slopes/{slope}/slope_config.toml" in sh
        assert "LOG_DIR=$AVA_LOGS_DIR" in sh
        assert "outputs/analysis/" not in sh

    @pytest.mark.parametrize("slope", SLOPES)
    def test_daily_restarts_through_the_cycle(self, install, slope):
        sh = install._render_run_daily(_cfg(slope))
        assert 'CYCLE_ARGS="daily"' in sh
        assert "run_snowpack.sh" not in sh

    @pytest.mark.parametrize("slope", SLOPES)
    def test_daily_appends_before_nwp_and_scenarios_are_optional(self, install, slope):
        sh = install._render_run_daily(_cfg(slope))
        assert sh.index("$SMET_APPEND\n") < sh.index("$NWP --lead-hours")
        assert "--no-scenarios" in sh

    @pytest.mark.parametrize("slope", SLOPES)
    def test_every_daily_python_entry_point_gets_toml(self, install, slope):
        sh = install._render_run_daily(_cfg(slope))
        for mod in ("analysis_pipeline", "aws_ingest", "smet_append",
                    "nwp_ingest", "snowpack_cycle"):
            assert f"src/avachain/{mod}.py --toml $TOML" in sh, mod


class TestAbsoluteSlopeDir:
    """A deployment TOML gives slope_dir as an absolute path outside the repo."""

    def test_run_snowpack_uses_it_as_is(self, install):
        cfg = _cfg("little_prof")
        cfg["paths"] = dict(cfg["paths"], slope_dir="/deploy/work/snowpack/P")
        sh = install._render_run_snowpack(cfg)
        assert "SLOPE_DIR=${SLOPE_DIR:-/deploy/work/snowpack/P}" in sh
        assert "$REPO_DIR//" not in sh

    def test_relative_stays_under_the_repo(self, install):
        sh = install._render_run_snowpack(_cfg("little_prof"))
        assert "SLOPE_DIR=${SLOPE_DIR:-$REPO_DIR/snowpack/little_prof}" in sh


def test_full_pipeline_runs_the_slopes_own_snowpack_script():
    """It was hardwired to slopes/little_prof, so SLOPE=Professor_PTC would
    have run little_prof's run_snowpack.sh and master_config.ini."""
    import subprocess
    sh = (REPO / "run_full_pipeline.sh").read_text()
    head = "\n".join(l for l in sh.splitlines() if l.startswith(("SLOPE_SCRIPTS=", "[[ -f $SLOPE_SCRIPTS")))
    for slope, want in (("little_prof_replay", "little_prof_replay"),
                        ("little_prof_abl_pix", "little_prof")):
        out = subprocess.run(["bash", "-c", f'PROJECT_DIR={REPO}; SLOPE={slope}\n{head}\necho $SLOPE_SCRIPTS'],
                             capture_output=True, text=True, check=True).stdout.strip()
        assert out == str(REPO / "slopes" / want), (slope, out)


def test_install_shows_paths_outside_the_repo(install, tmp_path):
    """install.py printed every created dir and template.sno relative to the
    repo; a deployment's slope_dir is outside it, and the rehearsal install
    crashed on Path.relative_to."""
    assert install._shown(REPO / "slopes" / "x", REPO) == Path("slopes/x")
    assert install._shown(tmp_path / "work", REPO) == tmp_path / "work"


def test_cron_line_sets_a_group_umask(install):
    line = install._cron_line(3, "/x/run_P.sh", "/x/cron.log")
    assert line == "0 3 * * * umask 002; /x/run_P.sh >> /x/cron.log 2>&1"


def _cron_cfg(tmp_path, markers):
    return {"slope": {"name": "P"},
            "paths": {"project_dir": str(tmp_path), "logs_dir": str(tmp_path / "logs")},
            "surveys": {"markers": markers},
            "cron": {"hour_utc": 3, "poll_minutes": 10, "daily_hour_utc": 13}}


def test_cron_without_markers_is_one_daily_survey_run(install, tmp_path):
    """No markers means no cheap 'anything new?' test, so polling would rebuild
    every tick: keep the single evening line."""
    assert install._cron_lines(_cron_cfg(tmp_path, False), tmp_path) == [
        f"0 3 * * * umask 002; {tmp_path}/run_P.sh >> {tmp_path}/logs/cron_P.log 2>&1"]


def test_cron_with_markers_polls_survey_and_runs_daily_under_one_lock(install, tmp_path):
    poll, daily = install._cron_lines(_cron_cfg(tmp_path, True), tmp_path)
    lock = f"{tmp_path}/logs/.cron_P.lock"
    assert poll == (f"*/10 * * * * umask 002; flock -n {lock} {tmp_path}/run_P.sh "
                    f">> {tmp_path}/logs/cron_P.log 2>&1")
    assert daily == (f"0 13 * * * umask 002; flock {lock} {tmp_path}/run_daily_P.sh "
                     f">> {tmp_path}/logs/cron_P.log 2>&1")


@pytest.mark.skipif(shutil.which("flock") is None, reason="needs util-linux flock")
def test_cron_poll_skips_while_a_run_holds_the_lock(install, tmp_path):
    """Run the generated command parts in a real shell: with the lock held
    (a survey or daily run in progress) the poll must not start the script,
    and once the lock is free it must."""
    import subprocess
    (tmp_path / "logs").mkdir()
    for name in ("run_P.sh", "run_daily_P.sh"):
        script = tmp_path / name
        script.write_text(f"#!/bin/bash\necho {name} >> {tmp_path}/ran\n")
        script.chmod(0o755)
    poll, _ = install._cron_lines(_cron_cfg(tmp_path, True), tmp_path)
    command = poll.split(" ", 5)[5]           # drop the five schedule fields
    lock = tmp_path / "logs" / ".cron_P.lock"
    # Own session: flock forks sleep, which inherits the lock, so killing
    # flock alone would leave the lock held.
    holder = subprocess.Popen(["flock", str(lock), "sleep", "30"], start_new_session=True)
    try:
        for _ in range(50):                   # wait until the holder has the lock
            if subprocess.run(["flock", "-n", str(lock), "true"]).returncode != 0:
                break
            time.sleep(0.05)
        subprocess.run(["bash", "-c", command], check=False)
        assert not (tmp_path / "ran").exists()
    finally:
        os.killpg(holder.pid, signal.SIGKILL); holder.wait()
    subprocess.run(["bash", "-c", command], check=True)
    assert (tmp_path / "ran").read_text() == "run_P.sh\n"


class TestForecastConfig:
    """The NWP forecast pass is precipitation-driven; the observed passes are not."""

    @pytest.mark.parametrize("slope", SLOPES)
    def test_forecast_ini_matches(self, install, slope):
        on_disk = (REPO / "slopes" / slope / "config" / "master_config_forecast.ini").read_text()
        assert on_disk == install._render_master_forecast_ini(_cfg(slope))

    @pytest.mark.parametrize("slope", SLOPES)
    def test_forecast_ini_imports_shared_physics_and_drops_hs_forcing(self, install, slope):
        ini = install._render_master_forecast_ini(_cfg(slope))
        assert f"slopes/{slope}/config/master_config.ini" in ini.split("IMPORT_BEFORE = ")[1].split("\n")[0]
        # master_config.ini sets it in BOTH sections; one override would leave HS forcing on.
        assert ini.count("ENFORCE_MEASURED_SNOW_HEIGHTS = FALSE") == 2
        assert "[SNOWPACK]" in ini and "[SNOWPACKADVANCED]" in ini

    @pytest.mark.parametrize("slope", SLOPES)
    def test_observed_config_still_enforces_hs(self, install, slope):
        assert "ENFORCE_MEASURED_SNOW_HEIGHTS = TRUE" in install._render_master_ini(_cfg(slope))

    @pytest.mark.parametrize("slope", SLOPES)
    def test_master_cfg_is_overridable(self, install, slope):
        sh = install._render_run_snowpack(_cfg(slope))
        assert f"MASTER_CFG=${{MASTER_CFG:-$REPO_DIR/slopes/{slope}/config/master_config.ini}}" in sh


class TestCronD:
    """Ron, 2026-11-04: the avachain jobs go to one /etc/cron.d file per slope,
    generated by install.py, running as the [cron] user, instead of lines in a
    personal crontab."""

    TOML = REPO / "slopes" / "Professor_PTC" / "slope_config.toml"

    def _render(self, install, cfg=None):
        cfg = cfg or _cfg("Professor_PTC")
        return install._render_crond(cfg, Path(cfg["paths"]["project_dir"]), self.TOML)

    def _jobs(self, text):
        return [l for l in text.splitlines()
                if l and not l.startswith("#") and "=" not in l.split(" ", 1)[0]]

    def _job(self, jobs, needle):
        hit = [j for j in jobs if needle in j]
        assert len(hit) == 1, (needle, jobs)
        return hit[0]

    def test_every_job_runs_as_the_cron_user(self, install):
        jobs = self._jobs(self._render(install))
        # poll, daily, later days, WRF archive, T_0 report check, all-days check
        assert len(jobs) == 6
        for j in jobs:
            f = j.split()
            assert f[5] == "ron", j                          # user after five schedule fields
            assert f[6] == "umask", j

    def test_jobs_match_the_crontab_lines_plus_the_user(self, install):
        cfg = _cfg("Professor_PTC")
        pd = Path(cfg["paths"]["project_dir"])
        want = install._all_cron_lines(cfg, pd, self.TOML)
        got = [" ".join(j.split(" ")[:5] + j.split(" ")[6:]) for j in self._jobs(self._render(install))]
        assert got == want

    def test_wrf_archive_job(self, install):
        arch = self._job(self._jobs(self._render(install)), "wrf_archive.py")
        assert arch.startswith("20 * * * * ron umask 002; /home/avachain/code/avachain/.venv/bin/python ")
        assert "/home/avachain/code/avachain/src/avachain/wrf_archive.py" in arch
        assert f"--toml {self.TOML}" in arch
        assert "--archive-dir /home/avachain/work/weather/wrf_archive" in arch
        assert arch.endswith(">> /home/avachain/logs/Professor_PTC/wrf_archive.log 2>&1")

    def test_no_wrf_cell_no_archive_job(self, install):
        cfg = _cfg("Professor_PTC")
        cfg["wrf"] = {k: v for k, v in cfg["wrf"].items() if k != "wrf_zone"}
        assert not any("wrf_archive.py" in j for j in self._jobs(self._render(install, cfg)))

    def test_report_check_job(self, install):
        # [alerts] + [runout]: at 03:15 local, alert if today's report is missing
        jobs = self._jobs(self._render(install))
        chk = [j for j in jobs if j.endswith("check-report >> /home/avachain/logs/Professor_PTC/alerts.log 2>&1")]
        assert len(chk) == 1 and chk[0].startswith("15 3 * * * ron umask 002; ")
        # 08:15: every day of the report published (Ron, 2026-11-18)
        allc = self._job(jobs, "check-report --all-days")
        assert allc.startswith("15 8 * * * ron umask 002; ")

    def test_daily_run_the_evening_before_with_the_zone_declared(self, install):
        """Ron, 2026-11-04: report due 03:00 local. cron reads /etc/cron.d in
        the host's local time; the file names its zone, so the hours mean
        what the TOML says (a '13 UTC' job had been running at 13:00 MST).
        2026-11-18: three slopes, chains from 22:00; Professor at 22:10."""
        text = self._render(install)
        assert "CRON_TZ=America/Denver" in text.splitlines()
        daily = self._jobs(text)[1]
        assert daily.startswith("10 22 * * * ron ") and "run_daily_Professor_PTC.sh" in daily

    def test_later_days_run_from_cron_under_the_slope_lock(self, install):
        later = self._job(self._jobs(self._render(install)), "--horizons later")
        assert later.startswith("45 23 * * * ron umask 002; flock "
                                "/home/avachain/logs/Professor_PTC/.cron_Professor_PTC.lock ")
        assert "runout_step.py --toml " in later
        # and the nightly chain runs T_0 only
        sh = install._render_run_daily(_cfg("Professor_PTC"))
        assert 'RUNOUT_DAYS="T_0"' in sh and "--horizons $RUNOUT_DAYS" in sh

    def test_without_runout_later_the_chain_runs_every_day(self, install):
        cfg = _cfg("Professor_PTC")
        cfg["cron"] = {k: v for k, v in cfg["cron"].items() if k != "runout_later"}
        assert not any("--horizons later" in j for j in self._jobs(self._render(install, cfg)))
        assert 'RUNOUT_DAYS="all"' in install._render_run_daily(cfg)

    def test_the_three_slopes_start_in_priority_order(self, install):
        starts = {s: install._cron_when(_cfg(s)["cron"]["daily_hour"])
                  for s in ("Sisters", "Professor_PTC", "Widow")}
        assert starts == {"Sisters": "0 22", "Professor_PTC": "10 22", "Widow": "20 22"}
        assert [_cfg(s)["runout"]["priority"] for s in ("Sisters", "Professor_PTC", "Widow")] == [1, 2, 3]
        assert _cfg("Widow")["cron"]["report_check"] == "05:15"

    @pytest.mark.parametrize("slope", ("Sisters", "Professor_PTC", "Widow"))
    def test_admin_doc_states_the_schedule(self, install, slope, tmp_path):
        """The admin doc took daily_hour for an int; "22:10" crashed the
        deploy's install.py --force (2026-11-18)."""
        assert install._hhmm("22:10") == "22:10" and install._hhmm(0) == "00:00"
        cfg = _cfg(slope)
        x = tmp_path / "x"
        doc = install._render_admin_doc(cfg, Path(cfg["paths"]["project_dir"]), x, x, x,
                                        x, x, None, [])
        start = {"Sisters": "22:00", "Professor_PTC": "22:10", "Widow": "22:20"}[slope]
        assert f"the daily run fires at **{start} America/Denver**" in doc
        assert "the later days run at **23:45 America/Denver**" in doc

    @pytest.mark.parametrize("slope", ("Sisters", "Professor_PTC", "Widow"))
    def test_the_forecast_reaches_t2_from_a_22h_start(self, install, slope):
        """WRF rows are 6-hourly: at 22:00 MST (05 UTC) T_stable is 00 UTC,
        and T_2 is read at 18 UTC two days after the cycle date: 66 h."""
        assert _cfg(slope)["nwp"]["lead_hours"] >= 66

    def test_no_timezone_means_utc(self, install):
        cfg = _cfg("Professor_PTC")
        cfg["cron"] = {k: v for k, v in cfg["cron"].items()
                       if k not in ("timezone", "daily_hour")}
        cfg["cron"]["daily_hour_utc"] = 13
        text = self._render(install, cfg)
        assert "CRON_TZ=UTC" in text.splitlines()
        assert self._jobs(text)[1].startswith("0 13 * * * ron ")

    def test_without_runout_the_check_is_check_daily(self, install):
        cfg = _cfg("Professor_PTC")
        cfg.pop("runout")
        jobs = self._jobs(self._render(install, cfg))
        chk = self._job(jobs, "check-daily")
        assert chk.startswith("0 17 * * * ron ")
        assert not any("--horizons later" in j or "--all-days" in j for j in jobs)

    def test_no_alerts_table_no_daily_check(self, install):
        cfg = _cfg("Professor_PTC")
        cfg.pop("alerts")
        assert not any("check-daily" in j for j in self._jobs(self._render(install, cfg)))

    def test_file_lands_in_the_deployment_cron_dir(self, install):
        cfg = _cfg("Professor_PTC")
        assert install._crond_path(cfg, Path(cfg["paths"]["project_dir"])) == \
            Path("/home/avachain/cron/avachain-Professor_PTC")

    def test_dev_install_never_writes_into_the_deployment(self, install):
        cfg = _cfg("little_prof")
        assert install._crond_path(cfg, Path("/x/repo")) == Path("/x/repo/cron/avachain-little_prof")

    def test_name_is_one_cron_reads(self, install):
        # cron skips /etc/cron.d files with a dot (or other characters) in the name
        assert install._crond_name("loveland.e2 a") == "avachain-loveland_e2_a"


def test_runout_venv_uses_the_deployment_interpreter(install, tmp_path, monkeypatch):
    """Dress rehearsal 11-04: uv linked runout/.venv to its own Python under
    ~/.local (mode 700), so no other account could run runout."""
    import subprocess as sp
    proj = tmp_path / "proj"
    (proj / "runout").mkdir(parents=True)
    (proj / "runout" / "pyproject.toml").write_text("")
    interp = tmp_path / "code" / "python" / "bin" / "python3.12"
    interp.parent.mkdir(parents=True)
    interp.write_text("")
    (proj / ".venv" / "bin").mkdir(parents=True)
    (proj / ".venv" / "bin" / "python").symlink_to(interp)
    uv = tmp_path / "uv"
    uv.write_text("")
    calls = []
    monkeypatch.setattr("shutil.which", lambda name: str(uv))
    monkeypatch.setattr(sp, "run", lambda cmd, **k: calls.append(cmd) or sp.CompletedProcess(cmd, 0))
    install._ensure_runout_venv({"runout": {}}, proj)
    assert calls == [[str(uv), "sync", "--frozen", "--python", str(interp.resolve())]]


def test_forecast_slopes_run_every_forecast_day(install):
    """[scenarios] forecast_days: the scripts run `analysis_pipeline forecast`
    (T_0..T_n); slopes without it keep analyze + scenarios."""
    cfg = _cfg("Professor_PTC")
    assert cfg["scenarios"]["forecast_days"] == 3
    for sh, survey in ((install._render_run_operational(cfg), True),
                       (install._render_run_daily(cfg), False)):
        assert "$ANALYSIS forecast $SNAPSHOT_ARG" in sh
        assert "$ANALYSIS scenarios" not in sh and "$ANALYSIS analyze" not in sh
        assert ('--n-triggers "$N_TRIGGERS"' in sh) == survey
    dev = _cfg("little_prof")
    for sh in (install._render_run_operational(dev), install._render_run_daily(dev)):
        assert "$ANALYSIS analyze $SNAPSHOT_ARG" in sh and "$ANALYSIS forecast" not in sh
