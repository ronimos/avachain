"""Widow: forest read as 8-12 m of snow is left out of a survey, never inside the start zone."""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src" / "avachain"))
import forcing_pipeline as fp  # noqa: E402
from config import ProjectConfig  # noqa: E402


def test_only_deep_clusters_outside_the_start_zone_are_blanked():
    cmap = np.array([[1, 1, 2, 2], [3, 3, 0, -1]])
    hs = np.array([[9., 10., 9., 9.], [7., 8.5, 11., 11.]])
    zone = np.zeros(cmap.shape, bool)
    zone[0, 3] = True                          # one cell of cluster 2
    out, n = fp.blank_forest(hs, cmap, zone, 8.0)
    assert n == 1 and np.isnan(out[0, :2]).all()
    assert (out[0, 2:] == 9).all() and (out[1] == hs[1]).all()      # start zone, mean 7.75, no cluster
    assert np.isfinite(hs).all()               # the input is not touched


def test_only_widow_turns_it_on():
    lim = {s: ProjectConfig.from_toml(REPO / "slopes" / s / "slope_config.toml").forest_hs_max_m
           for s in ("Widow", "Professor_PTC", "Sisters", "little_prof")}
    assert lim == {"Widow": 8.0, "Professor_PTC": None, "Sisters": None, "little_prof": None}
