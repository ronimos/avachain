"""P(reach road) per trigger and its band (trigger_spread, 2026-12-02).

The band's centre must be the published weighted P: the trigger-weighted mean
of the per-trigger P equals it whenever every run maps back to its scenarios
correctly. These fixtures build release views by hand: a plain set, one with
an identical merge and a near-identical group run twice (avachain
runout_step.merge_view), and a shot set with a shot that did not release.
On 12-02 the mean matched the published weighted P on all 18 live horizons
(Professor, Sisters, Widow; model and shots).
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import trigger_spread as ts  # noqa: E402


def _view(tmp, rows, merged=None):
    v = Path(tmp)
    pd.DataFrame(rows, columns=['scenario_id', 'trigger_cluster', 'weight']).to_csv(
        v / 'summary.csv', index=False)
    if merged:
        (v / 'merged_scenarios.json').write_text(json.dumps(merged))
    return v


def _runs(reached, weights=None):
    return pd.DataFrame({'scenario_id': list(reached), 'reached_road': list(reached.values()),
                         **({'scenario_probability': [weights[k] for k in reached]}
                            if weights else {})})


def _weighted_p(runs, total):
    return (runs['scenario_probability'] * runs['reached_road']).sum() / total


class ModelSet(unittest.TestCase):

    def test_plain_set(self):
        with tempfile.TemporaryDirectory() as d:
            v = _view(d, [('s1', 10, 0.3), ('s2', 10, 0.2), ('s3', 20, 0.5)])
            s = ts.trigger_spread(_runs({'s1': True, 's2': False, 's3': False}), v)
        self.assertEqual(s['per_trigger'], {'10': {'p': 0.6, 'weight': 0.5},
                                            '20': {'p': 0.0, 'weight': 0.5}})
        self.assertAlmostEqual(s['mean'], 0.3)          # = weighted P
        self.assertAlmostEqual(s['sd'], 0.3)
        self.assertEqual(s['band'], [0.0, 0.6])
        self.assertEqual((s['min'], s['max'], s['n_triggers']), (0.0, 0.6, 2))

    def test_merged_runs_map_back_to_their_triggers(self):
        # r1 stands for s1 (trigger 10) and s4 (trigger 20), identical inputs;
        # the near group {s2, s3, s5} runs as s2 and s3, half weight each
        rows = [('s1', 10, 0.1), ('s2', 10, 0.2), ('s3', 20, 0.3), ('s4', 20, 0.15),
                ('s5', 30, 0.25)]
        merged = {'s1': ['s1', 's4'], 's2': ['s2', 's3', 's5'], 's3': ['s2', 's3', 's5']}
        reached = {'s1': True, 's2': True, 's3': False}
        w = {'s1': 0.25, 's2': 0.375, 's3': 0.375}        # merge_view's summed weights
        runs = _runs(reached, w)
        with tempfile.TemporaryDirectory() as d:
            s = ts.trigger_spread(runs, _view(d, rows, merged))
        self.assertAlmostEqual(s['mean'], _weighted_p(runs, 1.0), places=4)
        p = {k: v['p'] for k, v in s['per_trigger'].items()}
        self.assertAlmostEqual(p['10'], (0.1 * 1 + 0.2 * 0.5) / 0.3, places=4)
        self.assertAlmostEqual(p['20'], (0.3 * 0.5 + 0.15 * 1) / 0.45, places=4)
        self.assertAlmostEqual(p['30'], 0.5)

    def test_a_failed_run_drops_its_scenarios(self):
        with tempfile.TemporaryDirectory() as d:
            v = _view(d, [('s1', 10, 0.5), ('s2', 20, 0.25), ('s3', 20, 0.25)])
            s = ts.trigger_spread(_runs({'s1': True, 's2': False}), v)
        self.assertEqual(s['per_trigger']['20'], {'p': 0.0, 'weight': 0.3333})

    def test_one_trigger_has_no_spread(self):
        with tempfile.TemporaryDirectory() as d:
            v = _view(d, [('s1', 10, 0.5), ('s2', 10, 0.5)])
            self.assertIsNone(ts.trigger_spread(_runs({'s1': True, 's2': False}), v))

    def test_no_release_view(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(ts.trigger_spread(_runs({'s1': True}), Path(d)))


class ShotSet(unittest.TestCase):

    def test_a_shot_that_does_not_release_counts_as_zero(self):
        # three shots at 1/3 each; shot 3 released nothing; shot 2 lost one
        # size factor below the depth floor (its weights sum to < 1/3)
        rows = [('s1', 1, 1 / 6), ('s2', 1, 1 / 6), ('s3', 2, 1 / 6)]
        outcomes = {'1': {}, '2': {}, '3': {'n_scenarios': 0}}
        runs = _runs({'s1': True, 's2': True, 's3': True}, {'s1': 1/6, 's2': 1/6, 's3': 1/6})
        with tempfile.TemporaryDirectory() as d:
            s = ts.trigger_spread(runs, _view(d, rows), shot_outcomes=outcomes,
                                  weight_total=1.0)
        self.assertEqual({k: v['p'] for k, v in s['per_trigger'].items()},
                         {'1': 1.0, '2': 0.5, '3': 0.0})
        self.assertAlmostEqual(s['mean'], _weighted_p(runs, 1.0), places=4)


class Horizon(unittest.TestCase):

    def test_reads_the_view_from_the_manifest_source(self):
        with tempfile.TemporaryDirectory() as d:
            v = _view(d, [('s1', 10, 0.5), ('s2', 20, 0.5)])
            (v / 'scenarios').mkdir()
            hz = {'label': 'T_0', 'df': _runs({'s1': True, 's2': False}),
                  'manifest': {'source': str(v / 'scenarios'), 'release': {}}}
            self.assertEqual(ts.horizon_spread(hz)['band'], [0.0, 1.0])

    def test_never_raises(self):
        hz = {'label': 'T_0', 'df': None, 'manifest': {'source': '/nonexistent/scenarios'}}
        self.assertIsNone(ts.horizon_spread(hz))
        self.assertIsNone(ts.horizon_spread({'label': 'T_0', 'manifest': {}, 'df': None}))


if __name__ == '__main__':
    unittest.main()
