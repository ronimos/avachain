"""[[stations]] coordinates (2026-12-03).

Every slope carried 39.6424, -105.8718 for both A-Basin stations, CAABT
(summit, 3798 m) and CAABM (3554 m): one point for two stations 244 m apart,
and neither station's. The summit's position feeds the ILWR estimate
(smet_writer.estimate_ilwr), so it is forcing, not a label. Values are the
CAIC stnList table's; CAABM is "A-Basin SA-MidMtn", not the base.
"""
import itertools
import sys
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src" / "avachain"))
import smet_writer                                              # noqa: E402
from config import ProjectConfig                                # noqa: E402

STNLIST = {"CAABT": (39.6245, -105.876), "CAABM": (39.6323, -105.869)}   # CAIC stnList, 2026-12-03
TOMLS = sorted(p for p in REPO.glob("slopes/*/slope_config.toml")
               if p.parent.name != "template")             # placeholders 0.0, 0.0


@pytest.mark.parametrize("toml", TOMLS, ids=lambda p: p.parent.name)
def test_stations_have_their_own_coordinates(toml):
    st = tomllib.loads(toml.read_text()).get("stations", [])
    for a, b in itertools.combinations(st, 2):
        assert (a.get("lat"), a.get("lon")) != (b.get("lat"), b.get("lon")), (
            f"{toml.parent.name}: {a['sql_id']} and {b['sql_id']} share one position")
    for s in st:
        if s["sql_id"] in STNLIST:
            assert (s["lat"], s["lon"]) == STNLIST[s["sql_id"]], f"{toml.parent.name}: {s['sql_id']}"


def test_code_defaults_match_stnlist():
    assert (smet_writer.SUMMIT_STATION.latitude, smet_writer.SUMMIT_STATION.longitude) == STNLIST["CAABT"]
    assert (smet_writer.BASE_STATION.latitude, smet_writer.BASE_STATION.longitude) == STNLIST["CAABM"]
    c = ProjectConfig()
    assert (c.summit_lat, c.summit_lon) == STNLIST["CAABT"]
    assert (c.base_lat, c.base_lon) == STNLIST["CAABM"]
    for s in c.stations:
        assert (s["lat"], s["lon"]) == STNLIST[s["sql_id"]]
