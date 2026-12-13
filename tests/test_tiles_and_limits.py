"""Resumable tile downloads and the time limit on single Earth Engine requests (no Earth Engine needed)."""

import time

import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine

from floodroute import earth, raster
from floodroute.settlements import direct_count

GRID = raster.Grid(500_000.0, 3_000_000.0, 10.0, 300, 260, "EPSG:32645")
FULL = (np.arange(GRID.height * GRID.width, dtype="uint32") % 251).astype("uint8").reshape(GRID.height, GRID.width)
MAX_PX = 160 * 150  # the fake Earth Engine refuses bigger tiles: 300x260 -> 150x260 -> 150x130


class FakeEarthEngine:
    """Stands in for raster._fetch_tile: writes the tile from FULL, refuses big ones, can die after n tiles."""

    def __init__(self, die_after=None):
        self.die_after = die_after
        self.requested, self.written = [], []

    def __call__(self, image, grid, col, row, w, h, path):
        self.requested.append((col, row, w, h))
        if w * h > MAX_PX:
            raise raster.TooLarge("Total request size must be less than or equal to ...")
        if self.die_after is not None and len(self.written) == self.die_after:
            raise RuntimeError("connection lost")
        transform = Affine(grid.res, 0, grid.x0 + col * grid.res, 0, -grid.res, grid.y0 - row * grid.res)
        with rasterio.open(path, "w", driver="GTiff", width=w, height=h, count=1, dtype="uint8",
                           crs=grid.crs, transform=transform) as dst:
            dst.write(FULL[row:row + h, col:col + w], 1)
        self.written.append((col, row, w, h))


def quiet(_msg):
    pass


def test_an_interrupted_download_resumes_with_only_the_missing_tiles(tmp_path):
    tile_dir = tmp_path / "tiles" / "masks"
    first = FakeEarthEngine(die_after=2)
    with pytest.raises(RuntimeError, match="connection lost"):
        raster.download_tiles(None, GRID, tile_dir, log=quiet, key="k", fetch=first)
    assert len(first.written) == 2

    second = FakeEarthEngine()
    tiles = raster.download_tiles(None, GRID, tile_dir, log=quiet, key="k", fetch=second)
    # no second request for the whole grid or the halves that were too large: the saved tiles show the split
    assert all(w * h <= MAX_PX for _, _, w, h in second.requested)
    assert set(second.written).isdisjoint(first.written)
    assert len(first.written) + len(second.written) == 4 == len(tiles)
    assert np.array_equal(raster.merge_tiles(tiles, GRID)[0], FULL)


def test_a_finished_cache_needs_no_requests_and_is_removed_afterwards(tmp_path):
    tile_dir = tmp_path / "tiles" / "buildings"
    raster.download_tiles(None, GRID, tile_dir, log=quiet, key="k", fetch=FakeEarthEngine())
    again = FakeEarthEngine()
    tiles = raster.download_tiles(None, GRID, tile_dir, log=quiet, key="k", fetch=again)
    assert again.requested == [] and len(tiles) == 4
    raster.remove_tiles(tile_dir)
    assert not (tmp_path / "tiles").exists()


def test_tiles_for_another_image_or_grid_are_not_reused(tmp_path):
    tile_dir = tmp_path / "tiles" / "masks"
    raster.download_tiles(None, GRID, tile_dir, log=quiet, key="old images", fetch=FakeEarthEngine())
    new = FakeEarthEngine()
    raster.download_tiles(None, GRID, tile_dir, log=quiet, key="new images", fetch=new)
    assert len(new.written) == 4
    other_grid = raster.Grid(GRID.x0 + 10, GRID.y0, GRID.res, 100, 100, GRID.crs)
    small = FakeEarthEngine()
    raster.download_tiles(None, other_grid, tile_dir, log=quiet, key="new images", fetch=small)
    assert small.written == [(0, 0, 100, 100)]


def test_a_half_written_tile_is_not_trusted(tmp_path):
    tile_dir = tmp_path / "tiles" / "masks"
    with pytest.raises(RuntimeError):
        raster.download_tiles(None, GRID, tile_dir, log=quiet, key="k", fetch=FakeEarthEngine(die_after=1))
    (tile_dir / "tile_r0_c150_150x130.tif.part").write_bytes(b"II*\x00 partial")
    second = FakeEarthEngine()
    tiles = raster.download_tiles(None, GRID, tile_dir, log=quiet, key="k", fetch=second)
    assert (150, 0, 150, 130) in second.written
    assert np.array_equal(raster.merge_tiles(tiles, GRID)[0], FULL)


def test_call_with_limit_returns_raises_or_times_out():
    assert earth.call_with_limit(lambda: 42, "answer", limit_s=1) == 42
    with pytest.raises(ValueError, match="bad"):
        earth.call_with_limit(lambda: (_ for _ in ()).throw(ValueError("bad")), "error", limit_s=1)
    start = time.monotonic()
    with pytest.raises(earth.RequestTimeout, match="hanging request: no answer from Earth Engine within"):
        earth.call_with_limit(lambda: time.sleep(5), "hanging request", limit_s=0.2)
    assert time.monotonic() - start < 2


def test_direct_count_records_ok_timed_out_or_failed():
    assert direct_count(lambda: 1234, limit_s=1) == (1234, "ok")
    assert direct_count(lambda: time.sleep(5), limit_s=0.2) == (None, "timed out")
    count, status = direct_count(lambda: (_ for _ in ()).throw(RuntimeError("User memory limit exceeded")), limit_s=1)
    assert count is None and status == "failed: User memory limit exceeded"
