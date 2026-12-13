"""FloodRoute Week 2.5: building-based access from Google Open Buildings v3.

OSM has only 58 place nodes in Golaghat, so place-based results mostly measure OSM
gaps. Here every 100 m grid cell with at least one building is a settlement cell:

1. In Earth Engine: Open Buildings v3 polygons with confidence >= 0.75 are reduced to
   their centroids and counted on a 100 m grid (UTM) over the analysis area (district
   + 5 km). Two bands: all buildings, and buildings whose centroid is in the district.
   Only the grid is downloaded (cached in data/), never individual buildings.
2. Each cell centre is attached to the nearest point on the nearest road EDGE of the
   Week 2 network. Routes go from the base to one of that edge's two end nodes and then
   along the edge to the attachment point (the distance along the edge is added).
   On a likely_blocked edge, the edge's 10 m water samples tell which side of the water
   the attachment point is on: only the end node(s) reachable without crossing a blocking
   water run (>= 40 m) may be used on the dry graph. If the attachment point's nearest
   sample is inside a blocking run (or the whole edge is water), the side cannot be told.
3. Each cell gets one status, checked in this order:

    in_flood_water        the cell centre is water in water_after.tif
    no_road_within_500m   the nearest road (any point on any edge) is more than 500 m away; not routed
    on_blocked_road       attached inside the water of a likely_blocked edge: side unknown, not routed
    no_road_route         not reachable even on the normal graph (separate OSM fragment)
    cut_off               reachable normally, not on the dry graph
    long_detour           dry route > 1.5 x normal route
    uses_unknown_roads    reachable, but the dry route uses roads with no radar data
                          (including the stretch of the attachment edge it travels)
    reachable             otherwise

Building counts are reported for the true district only.

Example:
    python -m floodroute.settlements --state Assam --district Golaghat --after-date 2026-08-10
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import rasterio
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import Point

from . import __version__
from .access import (
    CUT_OFF, DETOUR_FACTOR, LONG_DETOUR, NO_ROAD_ROUTE, REACHABLE, Snapper, describe_edge,
    explain, load_places, place_status, resolve_base, route_all,
)
from .area import slug, utm_crs
from .roads import BLOCKED, NODATA, add_common_args, load_and_classify, log, min_run_samples

CELL_M = 100
MAX_ROAD_M = 500.0
MIN_CONFIDENCE = 0.75  # same as earth.MIN_BUILDING_CONFIDENCE (earth needs Earth Engine to import)

IN_WATER = "in_flood_water"
USES_UNKNOWN = "uses_unknown_roads"
NO_ROAD_500 = "no_road_within_500m"
ON_BLOCKED = "on_blocked_road"
SETTLEMENT_STATUSES = (IN_WATER, ON_BLOCKED, CUT_OFF, LONG_DETOUR, USES_UNKNOWN, REACHABLE, NO_ROAD_ROUTE,
                       NO_ROAD_500)


# ---------------------------------------------------------------- pure logic (unit tested)

def blocking_runs(values: np.ndarray, min_run: int) -> list[tuple[int, int]]:
    """Water runs that make an edge likely_blocked, as (first, last + 1) sample indices: runs of
    >= min_run consecutive water samples, or the whole edge when every sample is water
    (the same two rules as roads.classify_samples)."""
    water = np.asarray(values) == 1
    runs, start = [], None
    for i, w in enumerate(water):
        if w and start is None:
            start = i
        if not w and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(water)))
    out = [(a, b) for a, b in runs if b - a >= min_run]
    if not out and len(water) and water.all():
        out = [(0, len(water))]
    return out


@dataclass(frozen=True)
class Sides:
    """Which end nodes of an edge the attachment point can reach on dry road."""
    start_ok: bool
    end_ok: bool
    start_unknown: bool  # a no-data sample between the attachment point and the start node
    end_unknown: bool


def attachment_sides(values: np.ndarray, pos: float, min_run: int, runs=None) -> Sides | None:
    """values: the edge's water samples from the geometry's first point (start node) to its last
    (end node), evenly spaced; pos: the attachment point in sample units (0 .. len(values) - 1).

    A side is dry if no blocking water run lies between the attachment point and that end node.
    Returns None when it cannot be told: the sample nearest the attachment point is part of a
    blocking run (the point is in the water). Water runs shorter than min_run do not block,
    as in the 40 m rule. `runs` may pass blocking_runs(values, min_run) in, to reuse it.
    """
    values = np.asarray(values)
    n = len(values)
    pos = min(max(float(pos), 0.0), n - 1.0)
    if runs is None:
        runs = blocking_runs(values, min_run)
    nearest = int(np.floor(pos + 0.5))
    if any(a <= nearest < b for a, b in runs):
        return None
    lo, hi = int(np.floor(pos)), int(np.ceil(pos))
    return Sides(
        start_ok=not any(b - 1 < pos for a, b in runs),
        end_ok=not any(a > pos for a, b in runs),
        start_unknown=bool((values[:lo + 1] == NODATA).any()),
        end_unknown=bool((values[hi:] == NODATA).any()),
    )


@dataclass(frozen=True)
class Attachment:
    """A cell attached to the nearest point on its nearest road edge."""
    start: object        # end node at the geometry's first point
    end: object          # end node at the geometry's last point
    to_start_m: float    # road distance from the attachment point to `start`
    to_end_m: float
    dist_m: float        # straight-line distance from the cell centre to the attachment point
    sides: Sides | None  # None: attached inside the water of a likely_blocked edge


def attached_route(att: Attachment, normal: dict, dry: dict, uses_unknown: dict):
    """(normal_m, dry_m, dry route uses unknown roads, dry end node) for one attachment.
    The normal route may use either end node; the dry route only the dry side(s)."""
    ends = ((att.start, att.to_start_m), (att.end, att.to_end_m))
    normal_m = min((normal[n] + a for n, a in ends if n in normal), default=None)
    if att.sides is None:
        return normal_m, None, False, None
    options = []
    for (node, along), ok, unknown in ((ends[0], att.sides.start_ok, att.sides.start_unknown),
                                       (ends[1], att.sides.end_ok, att.sides.end_unknown)):
        if ok and node in dry:
            options.append((dry[node] + along, bool(uses_unknown.get(node, False)) or unknown, node))
    if not options:
        return normal_m, None, False, None
    dry_m, unknown, node = min(options, key=lambda o: o[0])
    return normal_m, dry_m, unknown, node


def dry_side_node(att: Attachment):
    """An end node on the dry side of the attachment point (to find its dry 'island'), or None."""
    if att.sides is None:
        return None
    if att.sides.start_ok:
        return att.start
    if att.sides.end_ok:
        return att.end
    return None


def settlement_status(water_value: int, road_dist_m: float, normal_m: float | None, dry_m: float | None,
                      uses_unknown: bool, side_known: bool = True, max_road_m: float = MAX_ROAD_M,
                      factor: float = DETOUR_FACTOR) -> str:
    """One status per cell; the order of the checks is the order in the module docstring."""
    if water_value == 1:
        return IN_WATER
    if road_dist_m > max_road_m:
        return NO_ROAD_500
    if not side_known:
        return ON_BLOCKED
    status = place_status(normal_m, dry_m, factor)
    if status == REACHABLE and uses_unknown:
        return USES_UNKNOWN
    return status


def classify_cells(G: nx.MultiGraph, base, attachments: list[Attachment], water_values,
                   max_road_m: float = MAX_ROAD_M, factor: float = DETOUR_FACTOR) -> dict:
    """Statuses for many cells, one Attachment per cell.

    Returns arrays: status, normal_m, dry_m (NaN where none), uses_unknown, group_node (a dry-side
    end node, for clustering cut-off cells; None if no dry side), and route_all() under "routes".
    """
    r = route_all(G, base)
    n = len(attachments)
    status = np.empty(n, dtype=object)
    normal = np.full(n, np.nan)
    dry = np.full(n, np.nan)
    unknown = np.zeros(n, dtype=bool)
    group = np.empty(n, dtype=object)
    for i, (att, w) in enumerate(zip(attachments, water_values)):
        routed = att.dist_m <= max_road_m
        if routed:
            n_m, d_m, u, _ = attached_route(att, r["normal"], r["dry"], r["uses_unknown"])
        else:
            n_m, d_m, u = None, None, False
        status[i] = settlement_status(int(w), float(att.dist_m), n_m, d_m, u, att.sides is not None,
                                      max_road_m, factor)
        group[i] = dry_side_node(att) if routed else None
        if n_m is not None:
            normal[i] = n_m
        if d_m is not None:
            dry[i] = d_m
        unknown[i] = u and d_m is not None
    return {"status": status, "normal_m": normal, "dry_m": dry, "uses_unknown": unknown,
            "group_node": group, "routes": r}


def buildings_by_status(status: np.ndarray, buildings: np.ndarray) -> dict:
    """Building totals per status; every status is present, so the values add up to buildings.sum()."""
    return {s: int(buildings[status == s].sum()) for s in SETTLEMENT_STATUSES}


def cut_off_clusters(G: nx.MultiGraph, D: nx.MultiGraph, status, nodes, weights, cell_edges=None) -> list[dict]:
    """Group cut-off cells by the dry 'island' (connected part of the dry graph) of their node.

    nodes[i] is a road node on the dry side of cell i's attachment point. All cells in one
    island are sealed off by the same likely_blocked roads. A cell with no dry side (attached
    between two blocking water runs of one edge) has nodes[i] None: it is grouped by its edge
    (cell_edges[i] = (u, v, key)), with that edge as the only cut edge.

    Returns one dict per cluster, largest (by weights) first: island nodes, cell indices, weight,
    and the blocked edges joining the island to the rest of the network.
    """
    comp_of = {}
    clusters = {}
    for i in np.flatnonzero(status == CUT_OFF):
        node = nodes[i]
        if node is None:
            u, v, k = cell_edges[i]
            key = ("edge", frozenset((u, v)), k)
            if key not in clusters:
                clusters[key] = {"island": set(), "cells": [], "weight": 0,
                                 "cut_edges": [(u, v, k, G.edges[u, v, k])]}
        else:
            if node not in comp_of:
                comp = nx.node_connected_component(D, node)
                key = ("island", len(clusters))
                for m in comp:
                    comp_of[m] = key
                clusters[key] = {"island": comp, "cells": [], "weight": 0}
            key = comp_of[node]
        c = clusters[key]
        c["cells"].append(int(i))
        c["weight"] += int(weights[i])
    out = sorted(clusters.values(), key=lambda c: -c["weight"])
    for c in out:
        if "cut_edges" in c:
            continue
        isl = c["island"]
        c["cut_edges"] = [(u, v, k, d) for u, v, k, d in G.edges(keys=True, data=True)
                          if d.get("status") == BLOCKED and ((u in isl) != (v in isl))]
    return out


def attach_cells(G: nx.MultiGraph, edges: gpd.GeoDataFrame, snap: Snapper, points_utm,
                 min_run: int) -> tuple[list[Attachment], dict]:
    """Attach each point to the nearest point on its nearest edge (see the module docstring).

    Returns the attachments and arrays: edge (row in `edges`), edge_key (u, v, key) and point
    (the attachment point, lon/lat)."""
    edge_i, dist = snap.nearest_edges(points_utm)
    lines_utm = snap.edge_geoms[edge_i]
    along = shapely.line_locate_point(lines_utm, points_utm)
    length_utm = shapely.length(lines_utm)
    frac = np.divide(along, length_utm, out=np.zeros(len(along)), where=length_utm > 0)
    p_ll = gpd.GeoSeries(shapely.line_interpolate_point(lines_utm, along), crs=snap.crs).to_crs("EPSG:4326").values
    # Position in the samples' own parametrisation: they were taken at even fractions of the lon/lat line
    frac_ll = shapely.line_locate_point(edges.geometry.values[edge_i], p_ll, normalized=True)

    # The node at each edge geometry's first point (OSMnx geometries may run v -> u)
    first = shapely.get_coordinates(shapely.get_point(edges.geometry.values, 0))
    ux = np.array([(G.nodes[u]["x"], G.nodes[u]["y"]) for u in edges["u"]])
    vx = np.array([(G.nodes[v]["x"], G.nodes[v]["y"]) for v in edges["v"]])
    starts_at_u = ((first - ux) ** 2).sum(1) <= ((first - vx) ** 2).sum(1)

    keys = list(zip(edges["u"], edges["v"], edges["key"]))
    runs_cache: dict[int, list] = {}
    out = []
    for e, f, fl, d in zip(edge_i, frac, frac_ll, dist):
        u, v, k = keys[e]
        data = G.edges[u, v, k]
        vals = data["sample_values"]
        if e not in runs_cache:
            runs_cache[e] = blocking_runs(vals, min_run)
        start, end = (u, v) if starts_at_u[e] else (v, u)
        length = float(data.get("length", 0.0))
        sides = attachment_sides(vals, fl * (len(vals) - 1), min_run, runs_cache[e])
        out.append(Attachment(start, end, f * length, (1 - f) * length, float(d), sides))
    return out, {"edge": edge_i, "edge_key": [keys[e] for e in edge_i], "point": p_ll}


# ---------------------------------------------------------------- building grid (Earth Engine)

def building_grid_path(state: str, district: str, buffer_km: float, data_dir: Path) -> Path:
    return data_dir / f"{slug(district)}_{slug(state)}_buildings_{CELL_M}m_conf{MIN_CONFIDENCE:g}_buf{buffer_km:g}km.tif"


CROSS_CHECK_PENDING = "not run yet"


def load_building_grid(state: str, district_name: str, district, analysis, buffer_km: float,
                       data_dir: Path, tile_dir: Path | None = None) -> tuple[np.ndarray, rasterio.Affine, str, dict]:
    """(counts[2, h, w], transform, crs, meta). Band 1: buildings in the analysis area;
    band 2: buildings whose centroid is in the district. Downloaded once, then cached.

    tile_dir: where download tiles are kept while the grid downloads, so an interrupted download
    resumes (default: data/_building_tiles). The grid is saved before the direct cross-check count,
    and a cross-check that never ran (run stopped during it) is tried again on the next load."""
    path = building_grid_path(state, district_name, buffer_km, data_dir)
    meta_path = path.with_suffix(".json")
    if not path.exists():
        download_building_grid(path, meta_path, district, analysis, tile_dir or data_dir / "_building_tiles")
    if json.loads(meta_path.read_text()).get("cross_check") == CROSS_CHECK_PENDING:
        run_cross_check(meta_path, district, analysis)
    with rasterio.open(path) as src:
        return src.read(), src.transform, str(src.crs), json.loads(meta_path.read_text())


def _ee_areas(district, analysis):
    import ee
    from shapely.geometry import mapping

    to_ee = lambda g: ee.Geometry(json.loads(json.dumps(mapping(g))), None, False)  # noqa: E731
    return to_ee(analysis), to_ee(district)


def download_building_grid(path: Path, meta_path: Path, district, analysis, tile_dir: Path) -> None:
    import hashlib

    import ee

    from . import earth, raster
    from .flood import init_earth_engine, load_project

    init_earth_engine(load_project())
    info = earth.call_with_limit(lambda: ee.data.getAsset(earth.OPEN_BUILDINGS),  # raises if the asset is missing
                                 "looking up the Open Buildings asset")
    area_ee, district_ee = _ee_areas(district, analysis)
    crs = str(utm_crs(district))
    bounds = tuple(gpd.GeoSeries([analysis], crs="EPSG:4326").to_crs(crs).total_bounds)
    grid = raster.make_grid_projected(bounds, CELL_M, crs)
    image = earth.building_count_image(area_ee, district_ee, MIN_CONFIDENCE)
    key = json.dumps({"asset": earth.OPEN_BUILDINGS, "updated": info.get("updateTime"), "conf": MIN_CONFIDENCE,
                      "district": hashlib.sha1(district.wkb).hexdigest(),
                      "analysis": hashlib.sha1(analysis.wkb).hexdigest()})
    log(f"Counting Open Buildings v3 (confidence >= {MIN_CONFIDENCE}) on a {CELL_M} m grid in Earth Engine "
        f"({grid.width}x{grid.height} cells, {crs}) ...")
    tiles = raster.download_tiles(image, grid, tile_dir, log=log, key=key)
    counts = raster.merge_tiles(tiles, grid)

    # Save the grid first: the cross-check below must never cost the download
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", width=grid.width, height=grid.height, count=2,
                       dtype="uint16", crs=crs, transform=grid.transform, compress="deflate") as dst:
        dst.write(counts.astype("uint16"))
        dst.set_band_description(1, "buildings")
        dst.set_band_description(2, "buildings_in_district")
    meta_path.write_text(json.dumps({
        "asset": earth.OPEN_BUILDINGS,
        "asset_updated": info.get("updateTime"),
        "licence": "CC BY 4.0 (Google Open Buildings)",
        "min_confidence": MIN_CONFIDENCE,
        "cell_m": CELL_M,
        "crs": crs,
        "method": "centroid (longitude_latitude property) counted per cell with reduceToImage(sum) in Earth Engine",
        "bands": ["buildings (centroid in analysis area)", "buildings_in_district (centroid in district)"],
        "grid_sum_buildings": int(counts[0].sum()),
        "grid_sum_buildings_in_district": int(counts[1].sum()),
        "direct_count_buildings_in_district": None,
        "cross_check": CROSS_CHECK_PENDING,
        "download_tiles": len(tiles),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=2) + "\n")
    raster.remove_tiles(tile_dir)
    run_cross_check(meta_path, district, analysis)


def direct_count(query, limit_s: float | None = None) -> tuple[int | None, str]:
    """(count, status) for the cross-check: status 'ok', 'timed out' or 'failed: <reason>'."""
    from . import earth

    try:
        return int(earth.call_with_limit(query, "direct building count", limit_s)), "ok"
    except earth.RequestTimeout:
        return None, "timed out"
    except Exception as e:  # noqa: BLE001 - any failure here only loses the cross-check
        return None, f"failed: {str(e)[:150]}"


def run_cross_check(meta_path: Path, district, analysis) -> None:
    """Count the district's buildings directly in Earth Engine (one request, time-limited) and record
    the result in the grid's metadata, which settlements.json copies."""
    from . import earth
    from .flood import init_earth_engine, load_project

    init_earth_engine(load_project())
    area_ee, district_ee = _ee_areas(district, analysis)
    query = earth.building_centroids(area_ee, MIN_CONFIDENCE).filterBounds(district_ee).size().getInfo
    log(f"  cross-check: counting buildings in the district directly in Earth Engine "
        f"(up to {earth.REQUEST_LIMIT_S / 60:g} min) ...")
    count, status = direct_count(query)
    if status != "ok":
        log(f"  cross-check: {status}; carrying on with the grid count")
    meta = json.loads(meta_path.read_text())
    meta.update({"direct_count_buildings_in_district": count, "cross_check": status})
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")


def cell_centres(counts: np.ndarray, transform, crs: str):
    """Cells with >= 1 building: (rows, cols, centres as a lon/lat GeoSeries)."""
    rows, cols = np.nonzero(counts[0] >= 1)
    xs, ys = transform @ (cols + 0.5, rows + 0.5)
    pts = gpd.GeoSeries(gpd.points_from_xy(xs, ys), crs=crs).to_crs("EPSG:4326")
    return rows, cols, pts


# ---------------------------------------------------------------- CLI

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m floodroute.settlements",
                                description="Building-based access (Open Buildings v3, 100 m cells) "
                                            "from a base, using the Week 1 water mask.")
    add_common_args(p)
    p.add_argument("--base", help="Base as LAT,LON (default: geocode 'Golaghat, Assam')")
    p.add_argument("--top", type=int, default=10, help="Cut-off clusters to list (default 10)")
    return p


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    data_dir = Path(args.data_dir)
    out_dir, district, analysis, G, edges = load_and_classify(args)
    buffer_km = float(json.loads((out_dir / "run.json").read_text())["settings"]["analysis_buffer_km"])

    counts, transform, crs, grid_meta = load_building_grid(
        args.state, args.district, district, analysis, buffer_km, data_dir, out_dir / "tiles" / "buildings")
    rows, cols, centres = cell_centres(counts, transform, crs)
    b_all = counts[0][rows, cols].astype(int)
    b_in = counts[1][rows, cols].astype(int)
    log(f"{len(rows):,} cells with buildings; {int(b_in.sum()):,} buildings in the district")

    # Water at each cell centre (same nearest-pixel rule as the road samples)
    from .roads import sample_raster
    xy = np.column_stack([centres.x.values, centres.y.values])
    with rasterio.open(out_dir / "water_after.tif") as src:
        water = sample_raster(xy, src)

    # Base and snapping
    snap = Snapper(G, edges)
    lat, lon, how = resolve_base(args.base, data_dir)
    base_nodes, base_d = snap.nearest_nodes(snap.project(gpd.GeoSeries([Point(lon, lat)], crs="EPSG:4326")))
    base = base_nodes[0]
    c_proj = snap.project(centres)
    min_run = min_run_samples(args.min_water_run_m)
    log("Attaching cells to the nearest point on the nearest road edge ...")
    atts, att_info = attach_cells(G, edges, snap, c_proj, min_run)
    road_m = np.array([a.dist_m for a in atts])
    _, junction_m = snap.nearest_nodes(c_proj)  # the earlier nearest-junction rule, for comparison only
    log(f"Base {lat:.5f},{lon:.5f} ({how}) -> node {base}, {float(base_d[0]):,.0f} m away")

    log("Routing from the base to every road node (normal and dry graphs) ...")
    res = classify_cells(G, base, atts, water)
    status = res["status"]

    # Nearest OSM place (labels only)
    places, _ = load_places(args.state, args.district, district, data_dir, args.osm)
    p_utm = places.geometry.to_crs(snap.crs)
    kd = cKDTree(np.column_stack([p_utm.x.values, p_utm.y.values]))
    c_utm = centres.to_crs(snap.crs)
    p_dist, p_idx = kd.query(np.column_stack([c_utm.x.values, c_utm.y.values]))

    # Statistics: district only
    in_d = b_in > 0
    by_status = buildings_by_status(status, b_in)
    cells_by_status = {s: int(((status == s) & in_d).sum()) for s in SETTLEMENT_STATUSES}
    total = int(b_in.sum())
    assert sum(by_status.values()) == total, (by_status, total)
    assert sum(cells_by_status.values()) == int(in_d.sum())
    at_base = Attachment(base, base, 0.0, 0.0, 0.0, Sides(True, True, False, False))
    assert classify_cells(G, base, [at_base], [0])["status"][0] == REACHABLE  # base reaches itself

    # Attachment edges: status and which side(s) of the water the cell is on
    edge_status = np.array([G.edges[k].get("status") for k in att_info["edge_key"]], dtype=object)
    side = np.array(["cannot_tell" if a.sides is None else
                     "both" if a.sides.start_ok and a.sides.end_ok else
                     "one" if a.sides.start_ok or a.sides.end_ok else "none" for a in atts], dtype=object)
    routed = road_m <= MAX_ROAD_M
    on_blocked_edge = routed & (edge_status == BLOCKED) & (water != 1)
    attachment = {
        "buildings_attached_to_likely_blocked_edges": int(b_in[on_blocked_edge].sum()),
        "of_which_dry_side_one_end": int(b_in[on_blocked_edge & (side == "one")].sum()),
        "of_which_between_two_water_runs": int(b_in[on_blocked_edge & (side == "none")].sum()),
        "of_which_in_the_water_cannot_tell": int(b_in[on_blocked_edge & (side == "cannot_tell")].sum()),
        # what the earlier rule (nearest junction node > 500 m, checked after in_flood_water) gave
        "previous_rule_no_road_within_500m": int(b_in[(junction_m > MAX_ROAD_M) & (water != 1)].sum()),
        "previous_rule_no_road_within_500m_but_road_within_500m":
            int(b_in[(junction_m > MAX_ROAD_M) & (water != 1) & routed].sum()),
    }

    # Cut-off clusters (by dry island), ranked by buildings in the district
    nodes = res["group_node"]
    clusters = cut_off_clusters(G, res["routes"]["dry_graph"], status, nodes, b_in, att_info["edge_key"])
    base_comp = nx.node_connected_component(res["routes"]["dry_graph"], base)
    cluster_id = np.full(len(status), -1)
    top = []
    for rank, c in enumerate(clusters):
        idx = np.array(c["cells"])
        cluster_id[idx] = rank
        if rank >= args.top or c["weight"] == 0:
            continue
        w = np.maximum(b_in[idx], 1)
        cx = float(np.average(c_utm.x.values[idx], weights=w))
        cy = float(np.average(c_utm.y.values[idx], weights=w))
        d, j = kd.query([cx, cy])
        centre_ll = gpd.GeoSeries([Point(cx, cy)], crs=snap.crs).to_crs("EPSG:4326").iloc[0]
        cut = sorted(c["cut_edges"], key=lambda e: -e[3].get("water_run_m", 0))
        top.append({
            "rank": rank + 1,
            "buildings_in_district": int(c["weight"]),
            "cells": int(len(idx)),
            "centre_lat": round(centre_ll.y, 5), "centre_lon": round(centre_ll.x, 5),
            "nearest_place": places.at[j, "name"], "nearest_place_km": round(d / 1000, 2),
            "normal_km_min": round(float(np.nanmin(res["normal_m"][idx])) / 1000, 2),
            "island_road_nodes": len(c["island"]),
            "sealed_by_likely_blocked_roads": len(cut),
            "blocked_roads": [
                {"description": describe_edge(G, u, v, k, e),
                 "to_base_network": (u in base_comp) or (v in base_comp)}
                for u, v, k, e in cut[:15]
            ],
        })

    # Largest cluster: blocked roads on the normal route from the base too
    largest = None
    if top:
        c0 = clusters[0]
        i0 = max(c0["cells"], key=lambda i: b_in[i])
        ex = explain(G, base, nodes[i0] if nodes[i0] is not None else atts[i0].start)
        largest = dict(top[0])
        largest["example_cell"] = {"lat": round(centres.y.values[i0], 5), "lon": round(centres.x.values[i0], 5),
                                   "buildings": int(b_all[i0])}
        largest["blocked_on_normal_route"] = [describe_edge(G, *e) for e in ex["blocked_on_normal_route"]]

    # Save
    gdf = gpd.GeoDataFrame({
        "buildings": b_all,
        "buildings_in_district": b_in,
        "in_district": in_d,
        "status": status.astype(str),
        "normal_km": np.round(res["normal_m"] / 1000, 2),
        "dry_km": np.round(res["dry_m"] / 1000, 2),
        "route_uses_unknown_roads": res["uses_unknown"],
        "water_at_centre": np.where(water == NODATA, "no_data", np.where(water == 1, "water", "dry")),
        "road_m": np.round(road_m, 1),
        "road_edge_status": edge_status.astype(str),
        "dry_side": side.astype(str),
        "nearest_junction_m": np.round(junction_m, 1),
        "nearest_place": places["name"].values[p_idx],
        "nearest_place_km": np.round(p_dist / 1000, 2),
        "cut_off_cluster": cluster_id + 1,  # 0 = not cut off; 1 = largest cluster
    }, geometry=centres.values, crs="EPSG:4326")
    s_out = out_dir / "settlements.geojson"
    if s_out.exists():
        s_out.unlink()
    gdf.to_file(s_out, driver="GeoJSON")

    summary = {
        "tool": "floodroute.settlements",
        "version": __version__,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "radar estimate, not validated",
        "inputs": {"state": args.state, "district": args.district, "after_date": args.after_date,
                   "water_mask": str(out_dir / "water_after.tif"), "building_grid": grid_meta,
                   "osm": args.osm_record},
        "settings": {
            "cell_m": CELL_M, "cell_crs": crs, "min_building_confidence": MIN_CONFIDENCE,
            "max_cell_to_road_m": MAX_ROAD_M,
            "attachment": "nearest point on the nearest road edge; routes via the edge's end nodes plus the "
                          "distance along the edge; on likely_blocked edges only end nodes on the dry side of "
                          "the water samples are used",
            "detour_factor": DETOUR_FACTOR,
            "likely_blocked_min_water_run_m": args.min_water_run_m,
            "likely_blocked_consecutive_water_samples": min_run_samples(args.min_water_run_m),
            "analysis_buffer_km": buffer_km,
            "statistics_area": "buildings whose centroid is inside the true district",
            "status_order": list(SETTLEMENT_STATUSES),
        },
        "base": {"lat": lat, "lon": lon, "source": how, "node": str(base), "snap_m": round(float(base_d[0]), 1)},
        "buildings_in_district": {"total": total, "by_status": by_status,
                                  "attachment": attachment},
        "cells_with_district_buildings": {"total": int(in_d.sum()), "by_status": cells_by_status},
        "analysis_area_incl_buffer": {"buildings": int(b_all.sum()), "cells": int(len(b_all))},
        "cut_off_clusters": {"count": int(sum(1 for c in clusters if c["weight"] > 0)), "top": top},
        "largest_cut_off_cluster": largest,
        "files": ["settlements.geojson", "settlements.json"],
    }
    (out_dir / "settlements.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")

    print(f"Buildings in {args.district} (Open Buildings v3, confidence >= {MIN_CONFIDENCE}): {total:,}"
          f" in {int(in_d.sum()):,} cells of {CELL_M} m")
    if grid_meta.get("direct_count_buildings_in_district") is not None:
        print(f"  (direct Earth Engine count: {grid_meta['direct_count_buildings_in_district']:,})")
    elif grid_meta.get("cross_check"):
        print(f"  (direct Earth Engine cross-check: {grid_meta['cross_check']})")
    for s in SETTLEMENT_STATUSES:
        print(f"  {s:<22}{by_status[s]:>10,} buildings ({100 * by_status[s] / max(total, 1):5.1f}%)"
              f"{cells_by_status[s]:>8,} cells")
    print(f"  attached to a likely_blocked road: {attachment['buildings_attached_to_likely_blocked_edges']:,} "
          f"(dry side at one end {attachment['of_which_dry_side_one_end']:,}; between two water runs "
          f"{attachment['of_which_between_two_water_runs']:,}; in the water {attachment['of_which_in_the_water_cannot_tell']:,})")
    print(f"  (earlier nearest-junction rule: {attachment['previous_rule_no_road_within_500m']:,} buildings "
          f"in {NO_ROAD_500})")
    print()
    print(f"Largest cut-off clusters ({summary['cut_off_clusters']['count']} in all):")
    for t in top:
        print(f"  #{t['rank']:<3}{t['buildings_in_district']:>7,} buildings {t['cells']:>5} cells  near "
              f"{t['nearest_place']} ({t['nearest_place_km']:.1f} km), centre {t['centre_lat']},{t['centre_lon']}; "
              f"sealed by {t['sealed_by_likely_blocked_roads']} blocked road(s)")
    if largest:
        print()
        print("Largest cluster, blocked roads that seal it off (most water first):")
        for b in largest["blocked_roads"]:
            print(f"  - {b['description']}{'' if b['to_base_network'] else '  [leads to another cut-off area]'}")
        print("Blocked roads on its normal route from the base:")
        for b in largest["blocked_on_normal_route"]:
            print(f"  - {b}")
    print()
    print(f"Saved {s_out} and settlements.json  (radar estimate, not validated)")


if __name__ == "__main__":
    main()
