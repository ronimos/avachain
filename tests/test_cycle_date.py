"""One cycle date per run, resolved once by the run script.

The survey and daily scripts used to pass no --snapshot-date when run without
--snapshot, so the analysis step and the runout step each took today's UTC
date when they started. The Professor 12-12 survey run (2026-12-13) published
its release sets under 2026-12-13/ at 16:51 MST and started its runout at
17:17 MST, 00:17 UTC, so runout_step looked in 2026-12-14/, found nothing and
exited 2. These tests run the scripts' date block and check every step gets
the same explicit date.
"""
import importlib.util
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src" / "avachain"))

import config  # noqa: E402


@pytest.fixture(scope="module")
def install():
    spec = importlib.util.spec_from_file_location("install_mod_cd", REPO / "install.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["install_mod_cd"] = mod
    spec.loader.exec_module(mod)
    return mod


def _cfg() -> dict:
    with open(REPO / "slopes" / "little_prof" / "slope_config.toml", "rb") as fh:
        return tomllib.load(fh)


def _env(as_of=None):
    env = dict(os.environ)
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env.pop(config.AS_OF_ENV, None)
    if as_of:
        env[config.AS_OF_ENV] = as_of
    return env


def test_default_cycle_date_follows_the_replay_clock(monkeypatch):
    monkeypatch.setenv(config.AS_OF_ENV, "2026-12-13T23:51")
    assert config.default_cycle_date() == "2026-12-13"


def test_analysis_default_is_the_same_resolver(monkeypatch):
    import analysis_pipeline as ap
    monkeypatch.setenv(config.AS_OF_ENV, "2026-02-10T06:00")
    assert ap.default_snapshot_date() == config.default_cycle_date() == "2026-02-10"


def test_cli_prints_the_cycle_date():
    out = subprocess.run([sys.executable, str(REPO / "src/avachain/config.py"),
                          "--print-cycle-date"], env=_env("2026-12-13T23:51"),
                         capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "2026-12-13"


def _date_block(script: str) -> str:
    """The script's lines from `SECONDS=0` to the SNAPSHOT_ARG assignment."""
    lines = script.splitlines()
    start = lines.index("SECONDS=0")
    end = next(i for i in range(start, len(lines)) if lines[i].startswith("SNAPSHOT_ARG="))
    return "\n".join(lines[start:end + 1])


def _snapshot_arg(script: str, snapshot_date: str, as_of: str) -> str:
    sh = ("set -euo pipefail\n"
          f"PROJECT_DIR={REPO}\nSNAPSHOT_DATE={snapshot_date!r}\n"
          + _date_block(script) + '\nprintf "%s" "$SNAPSHOT_ARG"\n')
    out = subprocess.run(["bash", "-c", sh], env=_env(as_of),
                         capture_output=True, text=True, check=True)
    return out.stdout


@pytest.mark.parametrize("render", ["_render_run_operational", "_render_run_daily"])
class TestRunScriptsPinTheDate:

    def test_no_snapshot_still_passes_an_explicit_date(self, install, render):
        script = getattr(install, render)(_cfg())
        assert _snapshot_arg(script, "", "2026-12-13T23:51") == "--snapshot-date 2026-12-13"

    def test_snapshot_flag_wins(self, install, render):
        script = getattr(install, render)(_cfg())
        assert (_snapshot_arg(script, "2026-01-18", "2026-12-13T23:51")
                == "--snapshot-date 2026-01-18")

    def test_analysis_and_runout_read_the_same_arg(self, install, render):
        script = getattr(install, render)(_cfg())
        runout = [l for l in script.splitlines()
                  if "runout_step.py" in l and l.lstrip().startswith("if python")]
        assert runout and all("$SNAPSHOT_ARG" in l for l in runout)
        assert "$ANALYSIS forecast $SNAPSHOT_ARG" in script \
            or "$ANALYSIS analyze $SNAPSHOT_ARG" in script
        # assigned exactly once, after the date is resolved
        assert script.count("SNAPSHOT_ARG=") == 1
