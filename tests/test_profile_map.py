"""The public profile map: series reading, encoding and its run-script step."""
import importlib.util
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src" / "avachain"))
import profile_map as pm  # noqa: E402


@pytest.fixture(scope="module")
def install():
    spec = importlib.util.spec_from_file_location("install_pm", REPO / "install.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cfg(slope):
    return tomllib.loads((REPO / "slopes" / slope / "slope_config.toml").read_text())


def test_series_columns_come_from_the_header(tmp_path):
    f = tmp_path / "c.smet"
    f.write_text("SMET 1.1 ASCII\n[HEADER]\nfields = timestamp ski_pen TA HS_mod\n[DATA]\n"
                 "2026-12-01T00:00:00 0.304 -3 173.703\n2026-12-01T06:00:00 -999 -3 0.0\n")
    assert pm.read_series(f) == {"2026-12-01T00:00": (173.703, 0.304), "2026-12-01T06:00": (0.0, -999.0)}
    assert pm.read_series(tmp_path / "absent.smet") == {}


def test_nodata_is_not_a_value():
    a = np.array([0.304, -999.0, np.nan, 0.0])
    assert pm.encode(a, 1000).tolist() == [304, pm.NODATA, pm.NODATA, 0]


def test_step_only_where_the_toml_asks(install):
    for slope in ("Professor_PTC", "Widow", "Sisters"):
        for text in (install._render_run_daily(_cfg(slope)), install._render_run_operational(_cfg(slope))):
            assert text.count("profile_map.py") == 1
            assert text.index("profile_map.py") < text.index("runout_step.py --toml")
    assert "profile_map" not in install._render_run_daily(_cfg("little_prof"))


def test_a_failing_map_does_not_stop_the_run(install):
    block = install._profile_map_block({"profile_map": {"out_dir": "/x"}})
    r = subprocess.run(["bash", "-c", "set -euo pipefail; STEP_TIMES=; PROJECT_DIR=/x; TOML=/x\n"
                        "python() { return 3; }; timeout() { shift; \"$@\"; }\n" + block + "echo after"],
                       capture_output=True, text=True)
    assert r.returncode == 0 and "WARNING: profile map not updated (exit 3)" in r.stdout
    assert r.stdout.rstrip().endswith("after")
