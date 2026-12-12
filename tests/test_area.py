"""Buffer and clip-to-district statistics (no network calls)."""

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString, Point, box

from floodroute.area import (
    buffer_polygon, clip_polygons_area_ha, inside_mask, length_inside_m, mask_area_in_ha,
)
from floodroute.raster import Grid, row_pixel_area_ha
from floodroute.roads import BLOCKED, OPEN, add_district_lengths, km_by_status, road_summary

# A ~1.1 km x 1.1 km "district" near Golaghat
DISTRICT = box(93.95, 26.50, 93.96, 26.51)
UTM = "EPSG:32646"


def metres(geom):
    return gpd.GeoSeries([geom], crs="EPSG:4326").to_crs(UTM).iloc[0]


def test_buffer_is_in_metres():
    buf = buffer_polygon(DISTRICT, 5000)
    d, b = metres(DISTRICT), metres(buf)
    # every point 5 km out is inside the buffer, 5.1 km out is not
    east = d.bounds[2]
    mid_y = (d.bounds[1] + d.bounds[3]) / 2
    assert b.contains(Point(east + 4999, mid_y))
    assert not b.contains(Point(east + 5100, mid_y))
    assert buf.contains(DISTRICT)


def test_length_inside_clips_edges_to_the_district():
    lat = 26.505
    inside = LineString([(93.952, lat), (93.958, lat)])
    outside = LineString([(93.97, lat), (93.98, lat)])
    half = LineString([(93.955, lat), (93.965, lat)])  # crosses the east edge (93.96) half way
    got = length_inside_m([inside, outside, half], [600.0, 1000.0, 1000.0], DISTRICT)
    assert got[0] == pytest.approx(600.0)
    assert got[1] == 0.0
    assert got[2] == pytest.approx(500.0, rel=1e-3)


def test_road_km_are_counted_inside_the_district_only():
    lat = 26.505
    edges = gpd.GeoDataFrame({
        "status": [BLOCKED, OPEN, OPEN],
        "main_road": [True, False, False],
        "length_m": [1000.0, 1000.0, 2000.0],
    }, geometry=[
        LineString([(93.955, lat), (93.965, lat)]),  # half inside -> 500 m
        LineString([(93.951, lat), (93.959, lat)]),  # all inside -> 1000 m
        LineString([(93.97, lat), (93.99, lat)]),    # in the buffer only -> 0 m
    ], crs="EPSG:4326")
    add_district_lengths(edges, DISTRICT)
    km = km_by_status(edges)
    assert km["likely_blocked"] == 0.5
    assert km["open"] == 1.0
    assert km["total"] == 1.5
    s = road_summary(edges)
    assert s["main_roads_km"]["total"] == 0.5
    assert s["analysis_area_km_incl_buffer"]["total"] == 4.0
    assert s["edges_touching_district"] == {"likely_blocked": 1, "unknown": 0, "open": 1}


def test_mask_area_counts_pixel_centres_inside_the_district():
    # 4 x 4 grid of 0.005 deg pixels; the district covers the top-left 2 x 2 pixel block
    grid = Grid(x0=93.95, y0=26.51, res=0.005, width=4, height=4)
    district = box(93.95, 26.50, 93.96, 26.51)
    inside = inside_mask(district, grid)
    assert inside.sum() == 4 and inside[:2, :2].all()
    mask = np.array([[1, 1, 1, 1],
                     [1, 255, 1, 0],
                     [1, 1, 1, 1],
                     [0, 0, 0, 0]], dtype="uint8")
    rows = row_pixel_area_ha(grid)
    assert mask_area_in_ha(mask, grid, inside) == pytest.approx(2 * rows[0] + rows[1])
    assert mask_area_in_ha(mask, grid, inside, value=255) == pytest.approx(rows[1])


def test_edge_pixel_with_centre_outside_is_not_counted():
    grid = Grid(x0=93.95, y0=26.51, res=0.005, width=3, height=1)
    # district ends 0.001 deg into the 3rd pixel: that pixel's centre is outside
    district = box(93.95, 26.505, 93.961, 26.51)
    inside = inside_mask(district, grid)
    assert inside.tolist() == [[True, True, False]]


def test_clip_polygons_area():
    gdf = gpd.GeoDataFrame(geometry=[box(93.955, 26.50, 93.965, 26.51)], crs="EPSG:4326")
    full = gdf.to_crs("EPSG:6933").area.iloc[0] / 10_000
    assert clip_polygons_area_ha(gdf, DISTRICT) == pytest.approx(full / 2, rel=1e-6)


# ---------------------------------------------------------------- road network limited to India

def test_limit_to_country_leaves_an_area_inside_the_country_unchanged():
    from shapely.geometry import box

    from floodroute.area import limit_to_country

    analysis = box(93.3, 25.8, 94.2, 26.8)
    out, rec = limit_to_country(analysis, box(90, 20, 97, 29))
    assert out is analysis and rec["clipped"] is False and rec["removed_km2"] == 0
    assert rec["limited_to"] == "India" and "not practical" in rec["why"]


def test_limit_to_country_drops_the_part_across_the_border():
    from shapely.geometry import box

    from floodroute.area import limit_to_country

    analysis = box(84.0, 27.0, 84.1, 27.2)
    out, rec = limit_to_country(analysis, box(80, 20, 90, 27.1))  # the border at 27.1 N
    assert rec["clipped"] is True
    assert out.bounds == pytest.approx((84.0, 27.0, 84.1, 27.1))
    assert rec["removed_km2"] == pytest.approx(9.9 * 11.1, rel=0.03)  # ~0.1 deg x 0.1 deg at 27 N
