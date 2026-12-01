"""The ODM survey producer on cron (Ron, 2026-12-01): install.py
--survey-producer's cron.d file and run_survey_producer.sh, the tick it runs.

Replaces a temporary loop in a dev checkout. What must hold:
  - every 10 min around the clock, as the user whose AWS profile it needs;
  - a tick still running makes the next one skip (flock -n), and nothing a
    tick starts in the background (the detached ODM run-group) keeps the lock;
  - a step that fails does not stop the others, and alerts once per failing
    spell, not every 10 minutes.
"""
import importlib.util
import os
import shutil
import subprocess
import sys
import textwrap
import time
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
PRODUCER_TOML = REPO / "slopes" / "survey_producer.toml"


@pytest.fixture(scope="module")
def install():
    spec = importlib.util.spec_from_file_location("install_mod_producer", REPO / "install.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["install_mod_producer"] = mod
    spec.loader.exec_module(mod)
    return mod


def _cfg() -> dict:
    with open(PRODUCER_TOML, "rb") as fh:
        return tomllib.load(fh)


class TestCronFile:
    def test_line(self, install):
        text = install._render_producer_crond(_cfg(), Path("/opt/ava"), PRODUCER_TOML)
        lines = [l for l in text.splitlines() if l and not l.startswith("#")]
        assert lines[0] == "SHELL=/bin/bash"
        assert lines[1] == "CRON_TZ=America/Denver"
        job = lines[2]
        assert job.startswith("*/10 * * * * ron umask 002; ")
        assert "flock -n -o /home/avachain/logs/survey_producer/.cron_survey_producer.lock " in job
        assert f"/opt/ava/run_survey_producer.sh {PRODUCER_TOML} " in job
        assert job.endswith(">> /home/avachain/logs/survey_producer/cron_survey_producer.log 2>&1")
        assert "AVACHAIN_PRODUCER_FAIL_STAMP=/home/avachain/logs/survey_producer/.survey_producer_failing" in job
        assert len(lines) == 3

    def test_path_and_name(self, install):
        p = install._producer_crond_path(_cfg(), Path("/opt/ava"))
        assert p == Path("/home/avachain/cron/avachain-survey_producer")
        # cron ignores /etc/cron.d names with anything but [A-Za-z0-9_-]
        assert not install.CROND_NAME_RE.search(p.name)

    def test_dev_defaults_stay_out_of_the_deployment(self, install):
        cfg = {"cron": {}}
        p = install._producer_crond_path(cfg, Path("/dev/tree"))
        assert p == Path("/dev/tree/cron/avachain-survey_producer")
        # the TOML path is the caller's; everything else derives from the tree
        text = install._render_producer_crond(cfg, Path("/dev/tree"), Path("/dev/tree/p.toml"))
        assert "/home/avachain" not in text.split("SHELL=")[1]

    @pytest.mark.parametrize("bad", [0, 60])
    def test_poll_minutes_range(self, install, bad):
        with pytest.raises(ValueError):
            install._render_producer_crond({"cron": {"poll_minutes": bad}}, Path("/x"), PRODUCER_TOML)

    def test_cli_writes_the_file(self, tmp_path):
        toml = tmp_path / "survey_producer.toml"
        toml.write_text(f'slopes = ["Widow"]\n[cron]\nuser = "u"\ncrond_dir = "{tmp_path}/cron"\n'
                        f'logs_dir = "{tmp_path}/logs"\n')
        r = subprocess.run([sys.executable, str(REPO / "install.py"), "--survey-producer", str(toml)],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        out = (tmp_path / "cron" / "avachain-survey_producer").read_text()
        assert f"*/10 * * * * u umask 002;" in out
        assert (tmp_path / "logs").is_dir()
        assert "sudo install -m 644 -o root -g root" in r.stdout


# ---- the tick script, with a fake producer and a fake alerts.py ----

FAKE_PY = textwrap.dedent("""\
    #!/bin/bash
    # Stand-in for .venv/bin/python: the producer exits FAIL_<step> (default 0),
    # alerts.py appends to $ALERTS, anything else is the real interpreter.
    case "$1" in
      */survey_producer.py) step="${@: -1}"; echo "$step" >> "$CALLS"
                            echo "$PATH" > "$CALLS.path"
                            v="FAIL_$step"; exit "${!v:-0}" ;;
      */alerts.py)          echo "$*" >> "$ALERTS"; exit 0 ;;
      *)                    exec %s "$@" ;;
    esac
    """) % sys.executable


@pytest.fixture
def tick(tmp_path):
    d = tmp_path / "tree"
    (d / ".venv" / "bin").mkdir(parents=True)
    (d / "src" / "avachain").mkdir(parents=True)
    (d / "slopes").mkdir()
    shutil.copy(REPO / "run_survey_producer.sh", d / "run_survey_producer.sh")
    py = d / ".venv" / "bin" / "python"
    py.write_text(FAKE_PY)
    py.chmod(0o755)
    (d / "slopes" / "survey_producer.toml").write_text('slopes = ["Widow", "Sisters"]\n')
    env = dict(os.environ, CALLS=str(tmp_path / "calls"), ALERTS=str(tmp_path / "alerts"),
               AVACHAIN_PRODUCER_FAIL_STAMP=str(tmp_path / "failing"))

    def run(path=None, **fail):
        e = dict(env, **{f"FAIL_{k}": str(v) for k, v in fail.items()})
        if path is not None:
            e["PATH"] = path
        (tmp_path / "calls").unlink(missing_ok=True)
        r = subprocess.run(["/bin/bash", str(d / "run_survey_producer.sh")], env=e,
                           capture_output=True, text=True, timeout=30)
        calls = (tmp_path / "calls").read_text().split() if (tmp_path / "calls").exists() else []
        alerts = (tmp_path / "alerts").read_text().splitlines() if (tmp_path / "alerts").exists() else []
        return r, calls, alerts, (tmp_path / "failing").exists()
    return run


def test_good_tick(tick):
    r, calls, alerts, failing = tick()
    assert r.returncode == 0, r.stdout + r.stderr
    assert calls == ["poll", "process", "cleanup"]
    assert alerts == [] and not failing


def test_cron_path_finds_usr_local_bin(tick, tmp_path):
    """cron starts jobs with PATH=/usr/bin:/bin, and the aws CLI is in
    /usr/local/bin: every poll would fail without the script's PATH."""
    tick(path="/usr/bin:/bin")
    assert "/usr/local/bin" in (tmp_path / "calls.path").read_text().split(":")


def test_failed_step_runs_the_rest_and_alerts_once(tick):
    r, calls, alerts, failing = tick(poll=2)
    assert r.returncode == 1
    assert calls == ["poll", "process", "cleanup"]   # a failed poll still processes
    assert "FAILED: poll(rc=2)" in r.stdout
    assert len(alerts) == 1 and failing
    assert "Widow/slope_config.toml" in alerts[0]   # the first slope's TOML
    assert "poll(rc=2)" in alerts[0]
    # still failing 10 min later: no second mail
    r, _, alerts, failing = tick(poll=2, cleanup=1)
    assert r.returncode == 1 and len(alerts) == 1 and failing
    # a good tick clears it, and the next failure alerts again
    r, _, alerts, failing = tick()
    assert r.returncode == 0 and "producer recovered" in r.stdout and not failing
    r, _, alerts, _ = tick(process=3)
    assert len(alerts) == 2 and "process(rc=3)" in alerts[1]


@pytest.mark.skipif(shutil.which("flock") is None, reason="needs util-linux flock")
@pytest.mark.parametrize("close, held", [(True, False), (False, True)])
def test_background_child_does_not_keep_the_lock(tmp_path, close, held):
    """With -o a child left running by the tick (as the detached ODM job is)
    does not hold the lock; without it, it would block polling for the whole
    ODM run. The False case shows the flag is what makes the difference."""
    lock = tmp_path / "lock"
    flags = ["-n", "-o"] if close else ["-n"]
    pidf = tmp_path / "pid"
    subprocess.run(["flock", *flags, str(lock), "bash", "-c",
                    f"setsid sleep 5 >/dev/null 2>&1 < /dev/null & echo $! > {pidf}"],
                   check=True, timeout=10)
    try:
        time.sleep(0.2)
        r = subprocess.run(["flock", "-n", str(lock), "true"])
        assert (r.returncode != 0) == held
    finally:
        os.kill(int(pidf.read_text()), 9)
