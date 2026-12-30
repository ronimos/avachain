"""survey_grade.py: GOOD / REVIEW / REJECT per survey, report only (Ron, 2026-12-30)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "avachain"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import survey_grade as sg                    # noqa: E402
import survey_producer as sp                 # noqa: E402
from test_survey_producer import D, _deliver_setup, alerts  # noqa: E402,F401


def _run(cfg, dsm, qa):
    return sp.deliver(cfg, D, "profwidow", dsm, qa)


def _snow(n=200, depth=1.0):
    y, x = np.mgrid[0:n, 0:n]
    return depth + 0.3 * np.sin(x / 15.0) + 0.002 * y        # drifts and a gentle trend


ZONE = np.zeros((200, 200), bool)
ZONE[50:150, 50:150] = True


def test_smooth_drifted_snow_is_good():
    s = sg.surface(_snow(), ZONE)
    assert s["lumpy_frac"] == 0 and s["below_frac"] == 0 and sg.grade(s, 0.0, 0.0)["grade"] == "GOOD"


def _broken(share):
    """Alternate +-4 m patches, 6 m wide, over about `share` of the zone."""
    z, k = _snow(), 0
    rng = np.random.default_rng(0)
    cells = [(r, c) for r in range(52, 144, 8) for c in range(52, 144, 8)]
    for i in rng.permutation(len(cells))[:round(share * 100 * 100 / 36)]:
        r, c = cells[i]
        z[r:r + 6, c:c + 6] += 4 if k % 2 else -4
        k += 1
    return z


@pytest.mark.parametrize("share, want", [(0.05, "GOOD"), (0.15, "REVIEW"), (0.30, "REJECT")])
def test_a_broken_surface_grades_by_how_much_of_the_zone_it_covers(share, want):
    s = sg.surface(_broken(share), ZONE)
    assert s["lumpy_frac"] == pytest.approx(share, abs=0.03)
    assert sg.grade({**s, "below_frac": 0.0})["grade"] == want


def test_trouble_outside_the_start_zone_does_not_count():
    z = _snow()
    z[:40] -= 9
    s = sg.surface(z, ZONE)
    assert s["lumpy_frac"] == 0 and s["below_frac"] == 0


def test_an_even_offset_is_not_lumpy_but_reads_below_ground():
    s = sg.surface(_snow(depth=-1.5), ZONE)
    assert s["lumpy_frac"] == 0 and s["below_frac"] > 0.9
    assert sg.grade(s)["measures"]["below"]["grade"] == "REJECT"


OK = {"zone_cover": 1.0, "zone_cells": 9, "lumpy_frac": 0.02, "below_frac": 0.0, "median_m": 1.0}


@pytest.mark.parametrize("key, limits", [("lumpy_frac", sg.LUMPY_FRAC), ("below_frac", sg.BELOW_FRAC)])
def test_the_limits_belong_to_the_milder_grade(key, limits):
    g = lambda v: sg.grade({**OK, key: v})["grade"]
    assert [g(limits[0]), g(limits[0] + .001), g(limits[1]), g(limits[1] + .001)] == \
        ["GOOD", "REVIEW", "REVIEW", "REJECT"]


def test_an_uncorrected_height_error_never_rejects():
    assert sg.grade(OK, -1.06)["grade"] == "REVIEW"
    assert sg.grade(OK, -1.06, height_corrected=True)["grade"] == "REJECT"
    assert sg.grade(OK, 0.2, height_corrected=True)["grade"] == "GOOD"


def test_a_change_the_station_does_not_show_never_rejects():
    assert sg.grade(OK, 0.0, 9.0)["grade"] == "REVIEW" and sg.grade(OK, 0.0, -0.51)["grade"] == "REVIEW"


def test_missing_readings_are_named_and_do_not_grade():
    r = sg.grade(OK)
    assert r["grade"] == "GOOD" and r["missing"] == ["height", "change"]
    assert "not measured: height, change" in sg.report(r)


def test_gaps_are_not_lumps_and_an_empty_zone_is_not_graded():
    z = _snow()
    z[60:80, 60:80] = np.nan
    assert sg.surface(z, ZONE)["lumpy_frac"] == 0
    z[ZONE] = np.nan
    r = sg.grade(sg.surface(z, ZONE))
    assert r["grade"] is None and "not graded" in sg.report(r)


def test_the_measured_surveys_keep_their_grades():
    """Lumpy / below shares measured 2026-12-30; a moved limit must show up here."""
    got = {k: sg.grade({**OK, "lumpy_frac": a, "below_frac": b})["grade"] for k, (a, b) in {
        "prof_1212": (.31, .12), "prof_1219": (.27, .05), "prof_1229": (.32, .16), "widow_1207": (.45, 0),
        "sisters_1203": (.04, .12), "prof_1207": (0, 0), "sisters_1226": (.07, 0), "prof_1226": (.08, .03),
        "widow_1229": (.13, .01)}.items()}
    assert {k for k, v in got.items() if v == "REJECT"} == \
        {"prof_1212", "prof_1219", "prof_1229", "widow_1207", "sisters_1203"}
    assert {k for k, v in got.items() if v == "REVIEW"} == {"widow_1229"}


@pytest.mark.parametrize("g, mails", [("GOOD", 0), ("REVIEW", 1), ("REJECT", 1)])
def test_a_delivery_records_the_grade_and_goes_out_whatever_it_is(tmp_path, alerts, monkeypatch, g, mails):  # noqa: F811
    setup = _deliver_setup(tmp_path)
    rec = {"mode": "report_only", "grade": g, "measures": {}, "missing": [], "why": ["x"]}
    monkeypatch.setattr(sg, "for_survey", lambda *a, **k: rec)
    n = len(alerts)
    assert _run(*setup) == 0
    ready = sorted(tmp_path.rglob("*.READY"))
    assert len(ready) == 2 and all(json.loads(r.read_text())["survey_grade"] == rec for r in ready)
    assert len([a for a in alerts[n:] if "quality" in a]) == mails * len(ready)


def test_a_grading_failure_never_stops_a_delivery(tmp_path, alerts, monkeypatch):  # noqa: F811
    setup = _deliver_setup(tmp_path)
    monkeypatch.setattr(sg, "for_survey", lambda *a, **k: 1 / 0)
    assert _run(*setup) == 0
    r = json.loads(sorted(tmp_path.rglob("*.READY"))[0].read_text())
    assert "ZeroDivisionError" in r["survey_grade"]["error"] and not [a for a in alerts if "quality" in a]


def test_a_corrected_survey_is_graded_on_its_correction(monkeypatch):
    monkeypatch.setattr(sg, "measure", lambda *a: OK)
    cfg = type("C", (), {"start_zone_kml": None})
    rocks = {"slopes": {"W": {"dz_m": 1.06}}}
    t = {"dsm": "x", "model": "one height", "unseen_rock_m": {"one_height": 0.06, "tilt": 0.9, "none": 1.0}}
    g = lambda **k: sg.for_survey(cfg, "s", rocks, None, "W", **k)
    assert g()["grade"] == "REVIEW" and g(tilt={k: v for k, v in t.items() if k != "dsm"})["grade"] == "REVIEW"
    assert g(tilt=t)["grade"] == "GOOD" and g(tilt=t)["measures"]["height"]["value"] == 0.06
    r = g(tilt={**t, "uncertain": "trees east off"})
    assert r["grade"] == "REVIEW" and "trees east off" in sg.report(r)
