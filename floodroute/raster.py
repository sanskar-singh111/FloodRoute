"""Download Earth Engine masks on a fixed grid, merge tiles, measure and polygonise locally."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import ee
import geopandas as gpd
import numpy as np
import rasterio
import requests
import shapely
from pyproj import Transformer
from rasterio.features import shapes
from rasterio.merge import merge
from rasterio.transform import Affine
from shapely.geometry import shape

CRS = "EPSG:4326"
EQUAL_AREA_CRS = "EPSG:6933"  # WGS 84 / NSIDC EASE-Grid 2.0 Global (equal-area)
METRES_PER_DEGREE = 111319.49079327357  # Earth Engine's degrees <-> metres factor at the equator
MIN_TILE_PX = 128

# Messages that mean "ask for a smaller area", from getDownloadURL or the download itself
TOO_LARGE_HINTS = (
    "must be less than or equal to",
    "request size",
    "too large",
    "too many pixels",
    "memory limit",
    "memory capacity exceeded",
    "timed out",
    "computation timed out",
)


class TooLarge(Exception):
    pass


@dataclass(frozen=True)
class Grid:
    x0: float  # west edge (degrees)
    y0: float  # north edge (degrees)
    res: float  # pixel size (degrees)
    width: int
    height: int
    crs: str = CRS  # degrees for EPSG:4326, metres for a projected CRS

    @property
    def transform(self) -> Affine:
        return Affine(self.res, 0, self.x0, 0, -self.res, self.y0)


def make_grid(bounds: tuple[float, float, float, float], scale_m: float) -> Grid:
    """Grid in EPSG:4326 covering (west, south, east, north), snapped to multiples of res."""
    west, south, east, north = bounds
    res = scale_m / METRES_PER_DEGREE
    x0 = math.floor(west / res) * res
    y0 = math.ceil(north / res) * res
    width = math.ceil((east - x0) / res)
    height = math.ceil((y0 - south) / res)
    return Grid(x0, y0, res, width, height)


def make_grid_projected(bounds: tuple[float, float, float, float], scale_m: float, crs: str) -> Grid:
    """Grid of scale_m x scale_m cells in a projected CRS (metres), snapped to multiples of scale_m."""
    west, south, east, north = bounds
    x0 = math.floor(west / scale_m) * scale_m
    y0 = math.ceil(north / scale_m) * scale_m
    width = math.ceil((east - x0) / scale_m)
    height = math.ceil((y0 - south) / scale_m)
    return Grid(x0, y0, float(scale_m), width, height, crs)


def _looks_too_large(message: str) -> bool:
    m = message.lower()
    return any(h in m for h in TOO_LARGE_HINTS)


def _fetch_tile(image: ee.Image, grid: Grid, col: int, row: int, w: int, h: int, path: Path):
    params = {
        "format": "GEO_TIFF",
        "crs": grid.crs,
        "crs_transform": [grid.res, 0, grid.x0 + col * grid.res, 0, -grid.res, grid.y0 - row * grid.res],
        "dimensions": [w, h],
    }
    try:
        url = image.getDownloadURL(params)
    except ee.EEException as e:
        if _looks_too_large(str(e)):
            raise TooLarge(str(e)) from e
        raise
    resp = requests.get(url, timeout=900)
    if resp.status_code != 200:
        text = resp.text[:500]
        if _looks_too_large(text):
            raise TooLarge(text)
        raise RuntimeError(f"Download failed (HTTP {resp.status_code}): {text}")
    if resp.content[:4] not in (b"II*\x00", b"MM\x00*"):
        raise RuntimeError(f"Download did not return a GeoTIFF: {resp.content[:200]!r}")
    path.write_bytes(resp.content)


def download_tiles(image: ee.Image, grid: Grid, tile_dir: Path, log=print) -> list[Path]:
    """Download the grid in one request, splitting into halves whenever a request is too large."""
    tile_dir.mkdir(parents=True, exist_ok=True)
    pending = [(0, 0, grid.width, grid.height)]
    done: list[Path] = []
    while pending:
        col, row, w, h = pending.pop(0)
        path = tile_dir / f"tile_r{row}_c{col}.tif"
        try:
            log(f"  downloading {w}x{h} px at row {row}, col {col} ...")
            _fetch_tile(image, grid, col, row, w, h, path)
            done.append(path)
        except TooLarge as e:
            if max(w, h) < 2 * MIN_TILE_PX:
                raise RuntimeError(f"Tile {w}x{h} still too large for Earth Engine: {e}") from e
            log(f"  too large ({str(e)[:120]}), splitting")
            if w >= h:
                half = w // 2
                pending += [(col, row, half, h), (col + half, row, w - half, h)]
            else:
                half = h // 2
                pending += [(col, row, w, half), (col, row + half, w, h - half)]
    return done


def merge_tiles(paths: list[Path], grid: Grid) -> np.ndarray:
    """Merge tiles with rasterio onto the full grid. Returns a (bands, rows, cols) array."""
    sources = [rasterio.open(p) for p in paths]
    try:
        bounds = (grid.x0, grid.y0 - grid.height * grid.res, grid.x0 + grid.width * grid.res, grid.y0)
        mosaic, transform = merge(sources, bounds=bounds, res=grid.res, nodata=0)
    finally:
        for s in sources:
            s.close()
    if mosaic.shape[1:] != (grid.height, grid.width):
        raise RuntimeError(f"Merged shape {mosaic.shape[1:]} != grid {(grid.height, grid.width)}")
    if not transform.almost_equals(grid.transform):
        raise RuntimeError(f"Merged transform {transform} != grid {grid.transform}")
    return mosaic


NODATA = 255


def write_mask(path: Path, mask: np.ndarray, grid: Grid) -> None:
    """0 = not water, 1 = water, 255 = no radar data (stored as the GeoTIFF nodata value)."""
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=grid.width,
        height=grid.height,
        count=1,
        dtype="uint8",
        crs=CRS,
        transform=grid.transform,
        compress="deflate",
        tiled=True,
        nodata=NODATA,
    ) as dst:
        dst.write(mask.astype("uint8"), 1)


def row_pixel_area_ha(grid: Grid) -> np.ndarray:
    """Area (ha) of one pixel in each row, exact on the WGS84 ellipsoid via an equal-area projection."""
    to_ea = Transformer.from_crs(CRS, EQUAL_AREA_CRS, always_xy=True)
    lat_edges = grid.y0 - np.arange(grid.height + 1) * grid.res
    _, y = to_ea.transform(np.zeros_like(lat_edges), lat_edges)
    x_left, _ = to_ea.transform(0.0, 0.0)
    x_right, _ = to_ea.transform(grid.res, 0.0)
    return (x_right - x_left) * (y[:-1] - y[1:]) / 10_000


def mask_area_ha(mask: np.ndarray, grid: Grid, value: int = 1) -> float:
    """Area (ha) of pixels equal to `value` (default 1 = water; 255 no-data is never counted)."""
    return float(((mask == value).sum(axis=1) * row_pixel_area_ha(grid)).sum())


def polygonise(mask: np.ndarray, grid: Grid, min_ha: float) -> gpd.GeoDataFrame:
    """Polygons of mask == 1 (8-connected, like connectedPixelCount), dropping those < min_ha."""
    m = mask.astype("uint8")
    geoms = [shape(g) for g, _ in shapes(m, mask=m == 1, connectivity=8, transform=grid.transform)]
    # Pixels joined only at a corner give rings that touch themselves; GEOS calls these
    # invalid. make_valid splits them into MultiPolygons without changing the area.
    geoms = list(shapely.make_valid(np.array(geoms, dtype=object), method="structure"))
    gdf = gpd.GeoDataFrame(geometry=geoms, crs=CRS)
    if gdf.empty:
        gdf["area_ha"] = []
        return gdf
    gdf["area_ha"] = gdf.to_crs(EQUAL_AREA_CRS).area / 10_000
    gdf = gdf[gdf["area_ha"] >= min_ha].reset_index(drop=True)
    gdf["area_ha"] = gdf["area_ha"].round(3)
    return gdf


def write_geojson(gdf: gpd.GeoDataFrame, path: Path) -> None:
    if path.exists():
        path.unlink()
    gdf.to_file(path, driver="GeoJSON")


def log_stderr(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)
