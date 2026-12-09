"""How many published scenarios the runs stand for (avalanche_stack.n_represented).

A near-identical group runs twice (avachain runout_step, 2026-12-01) and both
runs list the whole group in merged_scenarios. Summing list lengths counted
the group twice: Professor 12-02 T_0 reported "9 runouts (135)" for a
75-scenario set.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import avalanche_stack as st  # noqa: E402


def sc(sid, merged=None):
    return {'scenario_id': sid, 'params': {'merged_scenarios': merged} if merged else {}}


class NRepresented(unittest.TestCase):

    def test_unmerged_runs_count_themselves(self):
        self.assertEqual(st.n_represented([sc('s1'), sc('s2')]), 2)

    def test_identical_merge(self):
        self.assertEqual(st.n_represented([sc('s1', ['s1', 's2', 's3']), sc('s4')]), 4)

    def test_a_near_group_run_twice_counts_once(self):
        g = ['s1', 's2', 's3', 's4']
        self.assertEqual(st.n_represented([sc('s1', g), sc('s3', g), sc('s5')]), 5)


if __name__ == '__main__':
    unittest.main()
