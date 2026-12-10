"""Analysis area and district clipping.

Everything is computed for an ANALYSIS AREA = the district polygon buffered by
BUFFER_KM (5 km, in metres, in the district's UTM zone), so that roads, water and
buildings just across the district line are part of the network. Every statistic is
then reported ONLY inside the true district polygon:

    - raster areas count pixels whose centre lies inside the district
    - road lengths count the part of each edge that lies inside the district
    - building counts use buildings whose centroid lies inside the district
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import shapely
from rasterio.features import geometry_mask
from shapely.geometry import mapping, shape

BUFFER_KM = 5.0
BUFFER_SIMPLIFY_M = 10.0  # simplify the buffered outline by at most 10 m (fewer vertices to send)
DATA_DIR = Path("data")


def slug(text: str) -> str:
    import re

    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def utm_crs(polygon):
    return gpd.GeoSeries([polygon], crs="EPSG:4326").estimate_utm_crs()


def buffer_polygon(polygon, metres: float, simplify_m: float = BUFFER_SIMPLIFY_M):
    """Buffer a lon/lat polygon by `metres` (in its UTM zone) and return it in lon/lat.

    The outline is simplified by at most `simplify_m`; the buffer is then made
    `simplify_m` wider first, so the result still contains every point within
    `metres` of the polygon.
    """
    if metres <= 0:
        return polygon
    crs = utm_crs(polygon)
    s = gpd.GeoSeries([polygon], crs="EPSG:4326").to_crs(crs)
    buffered = s.buffer(metres + simplify_m).simplify(simplify_m)
    return buffered.to_crs("EPSG:4326").iloc[0]


def district_polygon(state: str, district: str, data_dir: Path = DATA_DIR):
    """GAUL 2025 level-2 polygon, fetched from Earth Engine once and cached as GeoJSON."""
    path = data_dir / f"{slug(district)}_{slug(state)}_gaul2025.geojson"
    if path.exists():
        return shape(json.loads(path.read_text())["features"][0]["geometry"])

    from . import earth
    from .flood import init_earth_engine, load_project

    log(f"Fetching the {district} boundary from {earth.GAUL_LEVEL2} (cached afterwards) ...")
    init_earth_engine(load_project())
    try:
        geom = earth.find_district(state, district).getInfo()
    except earth.DistrictNotFound as e:
        sys.exit(str(e))
    save_district(path, geom, state, district, earth.GAUL_LEVEL2)
    return shape(geom)


def save_district(path: Path, geom: dict, state: str, district: str, source: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fc = {
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "properties": {"state": state, "district": district,
                                                       "source": source}, "geometry": geom}],
    }
    path.write_text(json.dumps(fc))


def analysis_polygon(district_poly, buffer_km: float):
    return buffer_polygon(district_poly, buffer_km * 1000.0)


def to_geojson_geometry(polygon) -> dict:
    return mapping(polygon)


# ---------------------------------------------------------------- clipping (unit tested)

def inside_mask(polygon, grid) -> np.ndarray:
    """True for grid pixels whose CENTRE lies inside the polygon (rasterio's default rule)."""
    return geometry_mask([mapping(polygon)], out_shape=(grid.height, grid.width),
                         transform=grid.transform, invert=True, all_touched=False)


def mask_area_in_ha(mask: np.ndarray, grid, inside: np.ndarray, value: int = 1) -> float:
    """Area (ha) of pixels equal to `value` AND inside (pixel centre in the district)."""
    from .raster import mask_area_ha

    return mask_area_ha(((mask == value) & inside).astype("uint8"), grid, 1)


def length_inside_m(geoms, lengths_m, polygon, crs=None) -> np.ndarray:
    """Metres of each line that lie inside `polygon` (all in lon/lat).

    The share inside is measured in the polygon's UTM zone and applied to the edge's
    own length (OSMnx great-circle length), so an edge fully inside keeps its length
    exactly and one fully outside gets 0.
    """
    lengths_m = np.asarray(lengths_m, dtype=float)
    if len(lengths_m) == 0:
        return lengths_m
    crs = crs or utm_crs(polygon)
    lines = gpd.GeoSeries(list(geoms), crs="EPSG:4326").to_crs(crs).values
    poly = gpd.GeoSeries([polygon], crs="EPSG:4326").to_crs(crs).iloc[0]
    shapely.prepare(poly)
    full = shapely.length(lines)
    within = shapely.contains(poly, lines)
    share = np.where(within, 1.0, 0.0)
    partial = ~within & shapely.intersects(poly, lines)
    if partial.any():
        inter = shapely.length(shapely.intersection(lines[partial], poly))
        share[partial] = np.divide(inter, full[partial], out=np.zeros_like(inter), where=full[partial] > 0)
    return np.clip(share, 0.0, 1.0) * lengths_m


def clip_polygons_area_ha(gdf: gpd.GeoDataFrame, polygon) -> float:
    """Total area (ha) of polygons after clipping them to `polygon`."""
    if gdf.empty:
        return 0.0
    from .raster import EQUAL_AREA_CRS

    clipped = shapely.intersection(gdf.geometry.values, polygon)
    return float(gpd.GeoSeries(clipped, crs=gdf.crs).to_crs(EQUAL_AREA_CRS).area.sum() / 10_000)
