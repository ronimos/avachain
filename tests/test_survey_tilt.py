"""survey_tilt: recovers a known tilt, refuses thin or non-planar control, writes the right copy."""
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "avachain"))
import survey_tilt as st  # noqa: E402

E0, N0 = 424300.0, 4389100.0
rng = np.random.default_rng(3)


def true(e, n):
    return 0.8 - 0.20 * (e - E0) / 100 + 0.15 * (n - N0) / 100


def rocks(x0=424050, x1=424590, f=true):
    e, n = (a.ravel() for a in np.meshgrid(np.arange(x0, x1, 20.), np.arange(4389015, 4389215, 40.)))
    return np.c_[e, n, f(e, n) + rng.normal(0, .06, e.size)]


def trees(n=90, f=true):
    e, m = rng.uniform(424530, 424850, n), rng.uniform(4389000, 4389170, n)
    return np.c_[e, m, f(e, m) + rng.normal(0, .7, n)]


NONE = np.zeros((0, 3))
W, P = (tuple(a.ravel() for a in np.meshgrid(np.arange(a, b, 5.), np.arange(4389010, 4389160, 5.)))
        for a, b in ((424140, 424500), (424570, 424710)))


@pytest.mark.parametrize("zone, r, t", [(W, (424050, 424590), None), (P, (424470, 424610), 90)])
def test_recovers_a_known_tilt(zone, r, t):
    rec, _ = st.solve(rocks(*r), trees(t) if t else NONE, zone)
    want = float(true(*zone).mean())
    assert rec["correct"] and rec["correction_m"] == pytest.approx(want, abs=0.12), rec
    assert rec["model"] == "tilt" and rec["range90_m"][0] - .05 <= want <= rec["range90_m"][1] + .05


def test_a_level_error_is_given_one_height():
    r = rocks(f=lambda e, n: 0.6 + 0 * e)[::6]
    r[:, 2] += np.tile([.1, -.1], len(r))[:len(r)]
    rec, plane = st.solve(r, NONE, W)
    assert rec["correction_m"] == pytest.approx(0.6, abs=0.08)
    assert rec["model"] == "one height" and plane.coef[1] == plane.coef[2] == 0


def test_a_few_wrong_tiles_do_not_move_it():
    r = rocks()
    r[::12, 2] += 1.5
    assert st.solve(r, NONE, W)[0]["correction_m"] == pytest.approx(float(true(*W).mean()), abs=0.12)


def test_too_little_rock_of_its_own_gives_no_correction():
    rec, plane = st.solve(rocks(), trees(), P, n_own=3)
    assert plane is None and not rec["correct"] and "only 3 tiles" in st.report({"P": rec})


def test_an_error_that_is_not_a_tilt_is_refused():
    def bent(e, n):
        return true(e, n) + 1.5 * ((e > 424640) & (e < 424745))
    rec, _ = st.solve(rocks(424470, 424610), trees(150, bent), P)
    assert not rec["correct"] and "off the fit" in rec["reason"]


def test_rock_far_from_the_zone_is_too_uncertain():
    r = rocks(424050, 424130)
    r[:, 2] += rng.normal(0, .25, len(r))
    rec, _ = st.solve(r, NONE, P)
    assert not rec["correct"] or rec["model"] == "one height"


def test_the_plane_is_held_beyond_the_control():
    _, plane = st.solve(rocks(), trees(), W)
    n0 = plane.box[1]
    assert plane(424600., n0 - 500) == plane(424600., n0) != plane(424600., n0 + 50)


def _tif(path, a, x0, y1, res):
    a = np.atleast_3d(a) if a.ndim == 2 else np.moveaxis(a, 0, -1)
    with rasterio.open(path, "w", driver="GTiff", width=a.shape[1], height=a.shape[0], count=a.shape[2], dtype=a.dtype,
                       crs="EPSG:6342", transform=from_origin(x0, y1, res, res), nodata=-9999 if a.dtype.kind == "f" else None) as d:
        d.write(np.moveaxis(a, -1, 0))


def test_written_copy_is_the_dsm_minus_the_plane(tmp_path):
    a = np.full((90, 120), 3500, "f4")
    a[0, 0] = -9999
    _tif(tmp_path / "a.tif", a, 424300, 4389200, 1.0)
    p = st.Plane([1.0, 0.5, 0.0], (424300, 4389100), (424000, 4388000, 424380, 4390000))
    st.write_corrected(tmp_path / "a.tif", tmp_path / "b.tif", p, bounds=(424310, 4389120, 424410, 4389190), rows=32)
    with rasterio.open(tmp_path / "b.tif") as s:
        b = s.read(1)
        assert s.shape == (70, 100) and s.bounds.left == 424310 and s.bounds.top == 4389190
    e = 424310 + np.arange(100) + .5
    np.testing.assert_allclose(b[10], 3500 - (1.0 + .5 * (np.minimum(e, 424380) - 424300) / 100), atol=1e-3)
    st.write_corrected(tmp_path / "a.tif", tmp_path / "c.tif", p)
    with rasterio.open(tmp_path / "c.tif") as s:
        assert s.read(1)[0, 0] == -9999


def test_rock_is_measured_from_the_rasters_in_the_orthos_own_frame(tmp_path):
    x0, y1, res, n = 424000., 4389300., 0.2, 1000
    e, m = np.meshgrid(x0 + (np.arange(n) + .5) * res, y1 - (np.arange(n) + .5) * res)
    g = (3500 + .6 * (m - 4389200)).astype("f4")
    rock = (((e - x0) // 6 + (y1 - m) // 6) % 4 == 0)
    z = (g + np.where(rock, 0, .9) + .7).astype("f4")
    rgb = np.where(rock, 70, 220).astype("u1")[None].repeat(3, 0)
    _tif(tmp_path / "g.tif", g, x0, y1, res)
    _tif(tmp_path / "z.tif", z, x0, y1, res)
    _tif(tmp_path / "o.tif", rgb, x0 - 2.0, y1 + 2.0, res)
    _tif(tmp_path / "c.tif", np.zeros((200, 200), "f4"), x0, y1, 1.0)
    cfg = {"slopes": {"W": {"rock_box": [424040, 4389140, 424160, 4389260], "canopy": tmp_path / "c.tif",
                            "canopy_min": .1, "ground": tmp_path / "g.tif", "ground_offset_m": -0.1}}}
    r, own, t = st.control(cfg, tmp_path / "z.tif", tmp_path / "o.tif", (-2.0, 2.0))
    assert len(r) == 36 and set(own) == {"W"} and len(t) == 0
    np.testing.assert_allclose(r[:, 2], 0.6, atol=0.03)
    wrong, *_ = st.control(cfg, tmp_path / "z.tif", tmp_path / "o.tif", (2.0, -2.0))
    assert len(wrong) == 0 or np.median(wrong[:, 2]) > 0.8


# --- in the producer ---

import json  # noqa: E402
import survey_producer as sp  # noqa: E402
from test_survey_producer import _run_group_env, alerts  # noqa: E402,F401


def _producer(tmp_path, monkeypatch, fail=False):
    """Widow is corrected by 0.40 m, Professor_PTC is refused; both surveys are 1 m of snow."""
    cfg = _run_group_env(tmp_path, 0, {"PW-01": "ok"})
    cfg["survey_tilt"] = {"profwidow": {"slopes": {"Widow": {}, "Professor_PTC": {}}}}

    def for_group(c, group, dsm, ortho, shift):
        if fail:
            raise OSError("no orthophoto")
        with rasterio.open(dsm) as s:
            b = tuple(s.bounds)
        good = {"n_rock": 20, "n_own_rock": 20, "n_trees": 0, "correct": True, "model": "one height", "correction_m": 0.4,
                "range90_m": [.3, .5], "over_zone_m": [.4, .4], "misfit_m": {"rock": [0., .1]},
                "unseen_rock_m": {"none": .4, "one_height": .1, "tilt": .1}}
        bad = {"n_rock": 2, "n_own_rock": 2, "n_trees": 0, "correct": False, "reason": "only 2 tiles"}
        return {"Widow": (good, st.Plane([.4, 0, 0], (0, 0), (0, 0, 1, 1)), b), "Professor_PTC": (bad, None, b)}
    monkeypatch.setattr(st, "for_group", for_group)
    return cfg


def _body(tmp_path, slope):
    return json.loads((tmp_path / slope / "surveys" / f"261129_{slope}_snowHeight.READY").read_text())


def test_only_the_slope_that_qualifies_is_delivered_corrected(tmp_path, alerts, monkeypatch):  # noqa: F811
    cfg = _producer(tmp_path, monkeypatch)
    assert sp.run_group(cfg, "261129_profwidow") == 0
    w, p = _body(tmp_path, "Widow"), _body(tmp_path, "Professor_PTC")
    assert p["snow_height"]["p50_m"] - w["snow_height"]["p50_m"] == pytest.approx(0.4, abs=0.01)
    assert w["survey_tilt"]["plane"]["coef"][0] == 0.4 and w["dsm"] == w["survey_tilt"]["dsm"]
    assert p["survey_tilt"]["reason"] == "only 2 tiles" and "survey_tilt" not in p["dsm"]
    assert w["source_copy"]["dsm"] == p["source_copy"]["dsm"]          # what S3 gets stays as measured
    assert sp.read_group(cfg, "261129_profwidow")["survey_tilt"]["Widow"]["correct"] is True


def test_a_failing_correction_never_stops_a_delivery(tmp_path, alerts, monkeypatch):  # noqa: F811
    cfg = _producer(tmp_path, monkeypatch, fail=True)
    assert sp.run_group(cfg, "261129_profwidow") == 0
    w = _body(tmp_path, "Widow")
    assert "no orthophoto" in w["survey_tilt"]["error"]
    assert w["snow_height"]["p50_m"] == _body(tmp_path, "Professor_PTC")["snow_height"]["p50_m"]


def test_a_correction_made_from_another_dsm_is_not_used(tmp_path, alerts, monkeypatch):  # noqa: F811
    """deliver --dsm OTHER by hand: the recorded copy belongs to the group's own DSM."""
    cfg = _producer(tmp_path, monkeypatch)
    seen, real = [], sp.raw_difference
    monkeypatch.setattr(sp, "raw_difference", lambda dsm, *a, **k: seen.append(str(dsm)) or real(dsm, *a, **k))
    deliver = sp.deliver

    def swapped(cfg, date, group, dsm, qa, *a, tilt=None, **k):
        for r in tilt.values():
            r["source_dsm"] = "/another/dsm.tif"
        return deliver(cfg, date, group, dsm, qa, *a, tilt=tilt, **k)
    monkeypatch.setattr(sp, "deliver", swapped)
    assert sp.run_group(cfg, "261129_profwidow") == 0
    assert seen and not any("survey_tilt" in s for s in seen)


def test_every_survey_with_enough_rock_is_corrected_and_a_poor_fit_says_so():
    ok, poor = {"correct": True}, {"correct": False, "reason": "trees east off"}
    assert st.always(ok, 1) == ok and st.always(poor, 1) == {**poor, "correct": True, "uncertain": "trees east off"}
    assert st.always(poor, None) == poor                                # too little rock: as measured
