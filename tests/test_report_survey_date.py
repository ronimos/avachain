"""The report header shows the most recent survey the snowpack uses (Ron, 2026-12-30)."""
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src" / "avachain"))
import runout_step as rs  # noqa: E402
from config import ProjectConfig  # noqa: E402


def _cfg(tmp_path, surveys):
    d = tmp_path / "surveys"
    d.mkdir()
    for day, state in surveys.items():
        (d / f"{day}_P_snowHeight.tif").touch()
        if state:
            (d / f"{day}_P_snowHeight.{state}").write_text("{}")
    cfg = ProjectConfig.from_toml(REPO / "slopes" / "Professor_PTC" / "slope_config.toml")
    cfg.survey_dir = d
    cfg.survey_glob = "*_snowHeight.tif"
    return cfg


def test_newest_used_survey_and_never_a_rejected_or_held_one(tmp_path):
    cfg = _cfg(tmp_path, {"261207": "DONE", "261226": "DONE", "261229": "FAILED", "261230": "READY"})
    assert rs.latest_survey_date(cfg, "2026-12-30") == "2026-12-26"


def test_a_survey_after_the_cycle_date_is_not_shown(tmp_path):
    cfg = _cfg(tmp_path, {"261207": "DONE", "261226": "DONE"})
    assert rs.latest_survey_date(cfg, "2026-12-20") == "2026-12-07"


def test_no_survey_yet(tmp_path):
    assert rs.latest_survey_date(_cfg(tmp_path, {}), "2026-12-30") is None


def test_the_date_reaches_the_runouts_path_profile(tmp_path):
    src = yaml.safe_load((rs.RUNOUT / "config" / "paths" / "Professor_PTC.yaml").read_text())
    rs._write_path_profile("Professor_PTC", tmp_path / "paths", shots=False, latest_survey="2026-12-26")
    got = yaml.safe_load((tmp_path / "paths" / "Professor_PTC.yaml").read_text())
    assert got["display"].pop("latest_survey") == "2026-12-26"
    src["display"].setdefault("caveats", [])
    assert got == src                       # nothing else changes
