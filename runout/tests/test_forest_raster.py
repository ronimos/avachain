"""
test_forest_raster.py - a 0/1 forest raster becomes com1DFA's RES raster.

The grid is the DEM's (Val's masks are offset from it by a fraction of a cell),
canopy gaps stay open (the shapefile route fills them), and a canopy HEIGHT
raster is refused: com1DFA takes every value > 0 as forest.

    cd runout && .venv/bin/python -m unittest tests.test_forest_raster -v
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import avalanche_helpers as h  # noqa: E402


class ForestRaster(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        dem = np.full((50, 60), 3000.0, 'f4')
        dem[:, :5] = -9999
        self.dem = self._write('DEM.tif', dem, 1000.0, 2000.0, nodata=-9999)
        self.out = self.tmp / 'RES' / 'forest.tif'
        self.out.parent.mkdir()

    def _write(self, name, a, x, y, nodata=None):
        with rasterio.open(self.tmp / name, 'w', driver='GTiff', width=a.shape[1],
                           height=a.shape[0], count=1, dtype='float32',
                           crs='EPSG:6342', nodata=nodata,
                           transform=from_origin(x, y, 1, 1)) as d:
            d.write(a, 1)
        return self.tmp / name

    def _ring(self):
        m = np.zeros((60, 70), 'f4')         # larger than the DEM, offset 0.3 m
        m[10:30, 20:40] = 1
        m[15:25, 25:35] = 0                  # gap
        m[:, 0:8] = 1                        # over the DEM's NoData, mostly
        return m

    def test_on_dem_grid_with_the_gap_open(self):
        src = self._write('mask.tif', self._ring(), 999.7, 2000.3)
        h.forest_raster_to_resistance(src, self.dem, self.out)
        with rasterio.open(self.out) as r, rasterio.open(self.dem) as d:
            a = r.read(1)
            self.assertEqual((r.shape, r.transform), (d.shape, d.transform))
        self.assertEqual(set(np.unique(a)), {0.0, 1.0})
        self.assertEqual(a[12, 22], 1)
        self.assertEqual(a[20, 30], 0)       # the gap
        self.assertEqual(a[:, :5].sum(), 0)  # DEM NoData
        self.assertEqual(a[10:30, 20:40].sum(), 400 - 100)

    def test_canopy_height_is_refused(self):
        src = self._write('chm.tif', self._ring() * 9.7, 999.7, 2000.3)
        with self.assertRaisesRegex(ValueError, 'not a 0/1 mask'):
            h.forest_raster_to_resistance(src, self.dem, self.out)

    def test_no_overlap_is_refused(self):
        src = self._write('far.tif', self._ring(), 9000.0, 2000.0)
        with self.assertRaisesRegex(ValueError, 'no forest'):
            h.forest_raster_to_resistance(src, self.dem, self.out)

    def test_viewer_polygons_keep_the_gap(self):
        src = self._write('mask.tif', self._ring(), 999.7, 2000.3)
        g = h.read_forest_polygons(src)
        self.assertEqual(g.crs.to_epsg(), 6342)
        self.assertAlmostEqual(g.area.sum(), self._ring().sum())


if __name__ == '__main__':
    unittest.main()
