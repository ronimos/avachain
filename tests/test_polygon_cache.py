"""The scenario loop's release-polygon cache (analysis_pipeline._cached_polygon,
2026-12-02).

make_release_polygon_2d is replaced by a fake that records its calls and
behaves like the real one where it matters: with the distance caps off and
the Meloche arrest on, the BFS result does not depend on size_factor; the
rectangle fallback always does. Jan 18 byte-identity of the scenario sets is
checked separately (scratch/ron/polycache_1202); this pins the cache's rules,
including the cases Jan 18 cannot see (a BFS that returns None, caps on).
"""
import numpy as np
import pytest

import jan18_fixture  # noqa: F401  (puts src/avachain on sys.path)

import analysis_pipeline as ap
import model_params as mp


class FakePolygon:
    def __init__(self, bfs, size_factor, rect):
        self.v = (bfs, size_factor if (rect or mp.USE_DISTANCE_CAPS) else None, rect)

    def __eq__(self, other):
        return self.v == other.v


@pytest.fixture
def fake(monkeypatch):
    calls = []
    propagates = {}                   # trigger -> does the BFS give a polygon

    def make(*, trigger_cluster_id, size_factor, rectangle_fallback, **kw):
        calls.append((trigger_cluster_id, size_factor, rectangle_fallback))
        if propagates.get(trigger_cluster_id, True):
            return FakePolygon(trigger_cluster_id, size_factor, False)
        if not rectangle_fallback:
            return None
        return FakePolygon(trigger_cluster_id, size_factor, True)

    monkeypatch.setattr(ap, "make_release_polygon_2d", make)
    monkeypatch.setattr(mp, "ARREST_MODE", "legacy")
    monkeypatch.setattr(mp, "USE_MELOCHE_ARREST", True)
    monkeypatch.setattr(mp, "USE_DISTANCE_CAPS", False)
    ap._poly_cache_clear()
    yield calls, propagates
    ap._poly_cache_clear()


OBJS = dict(meloche_df=object(), cluster_map=np.zeros(1), dem=np.zeros(1), transform=None,
            start_zone_mask=None, snap_features=None)


def _poly(cid, sf, rect=True, **over):
    kw = dict(OBJS, **over)
    return ap._cached_polygon(trigger_cluster_id=cid, A_ca=50.0, size_factor=sf,
                              stauchwall_deg=29.0, max_clusters=None,
                              rectangle_fallback=rect, **kw)


SIZES = (0.7, 0.85, 1.0, 1.15, 1.3)


def test_caps_off_runs_the_bfs_once_per_trigger(fake):
    calls, _ = fake
    polys = [_poly(7, sf) for sf in SIZES for _pct in range(3)]
    assert len(calls) == 1
    assert all(p == polys[0] for p in polys)


def test_a_rectangle_still_scales_with_size_factor(fake):
    calls, propagates = fake
    propagates[7] = False
    polys = {sf: _poly(7, sf) for sf in SIZES for _pct in range(3)}
    assert [p.v for p in polys.values()] == [(7, sf, True) for sf in SIZES]
    assert len(calls) == 1 + len(SIZES)        # one BFS-only probe, one rectangle per size


def test_no_fallback_and_no_propagation_is_none(fake):
    calls, propagates = fake
    propagates[7] = False
    assert all(_poly(7, sf, rect=False) is None for sf in SIZES)
    assert len(calls) == 1


def test_caps_on_keys_by_size_factor(fake, monkeypatch):
    calls, _ = fake
    monkeypatch.setattr(mp, "USE_DISTANCE_CAPS", True)
    polys = {sf: _poly(7, sf) for sf in SIZES for _pct in range(3)}
    assert len(calls) == len(SIZES)            # the depth percentiles still share
    assert [p.v[1] for p in polys.values()] == list(SIZES)


@pytest.mark.parametrize("flag,value", [("USE_MELOCHE_ARREST", False),
                                        ("ARREST_MODE", "energy")])
def test_size_factor_counts_unless_both_hold(fake, monkeypatch, flag, value):
    calls, _ = fake
    monkeypatch.setattr(mp, flag, value)
    for sf in SIZES:
        _poly(7, sf)
    assert len(calls) == len(SIZES)


def test_a_model_param_change_misses_the_cache(fake, monkeypatch):
    calls, _ = fake
    _poly(7, 1.0)
    monkeypatch.setattr(mp, "C_FIT", mp.C_FIT * 2)
    _poly(7, 1.0)
    assert len(calls) == 2


def test_new_inputs_miss_the_cache(fake):
    calls, _ = fake
    _poly(7, 1.0)
    _poly(7, 1.0, meloche_df=object())          # another snapshot's table
    _poly(8, 1.0)                               # another trigger
    assert len(calls) == 3
