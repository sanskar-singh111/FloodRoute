"""Mask areas must ignore the 255 no-data value; tifs must carry nodata=255."""

import numpy as np
import rasterio

from floodroute.raster import NODATA, Grid, mask_area_ha, row_pixel_area_ha, write_mask

GRID = Grid(x0=93.0, y0=26.5, res=0.00017966, width=4, height=3)


def test_area_ignores_nodata():
    mask = np.array([[1, 1, 0, NODATA], [NODATA, NODATA, 0, 0], [0, 1, 0, 0]], dtype="uint8")
    rows = row_pixel_area_ha(GRID)
    assert mask_area_ha(mask, GRID) == np.float64(2 * rows[0] + rows[2])
    assert abs(mask_area_ha(mask, GRID, value=NODATA) - (rows[0] + 2 * rows[1])) < 1e-9


def test_write_mask_sets_nodata(tmp_path):
    mask = np.array([[1, 0, NODATA, 0]] * 3, dtype="uint8")
    path = tmp_path / "m.tif"
    write_mask(path, mask, GRID)
    with rasterio.open(path) as src:
        assert src.nodata == NODATA
        assert (src.read(1) == mask).all()
