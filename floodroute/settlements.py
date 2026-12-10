"""FloodRoute Week 2.5: building-based access from Google Open Buildings v3.

OSM has only 58 place nodes in Golaghat, so place-based results mostly measure OSM
gaps. Here every 100 m grid cell with at least one building is a settlement cell:

1. In Earth Engine: Open Buildings v3 polygons with confidence >= 0.75 are reduced to
   their centroids and counted on a 100 m grid (UTM) over the analysis area (district
   + 5 km). Two bands: all buildings, and buildings whose centroid is in the district.
   Only the grid is downloaded (cached in data/), never individual buildings.
2. Each cell centre is snapped to the nearest road node of the Week 2 network.
3. Each cell gets one status, checked in this order:

    in_flood_water        the cell centre is water in water_after.tif
    no_road_within_500m   the nearest road node is more than 500 m away; not routed
    no_road_route         not reachable even on the normal graph (separate OSM fragment)
    cut_off               reachable normally, not on the dry graph
    long_detour           dry route > 1.5 x normal route
    uses_unknown_roads    reachable, but the dry route uses roads with no radar data
    reachable             otherwise

Building counts are reported for the true district only.

Example:
    python -m floodroute.settlements --state Assam --district Golaghat --after-date 2026-08-10
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import rasterio
from scipy.spatial import cKDTree
from shapely.geometry import Point

from . import __version__
from .access import (
    CUT_OFF, DETOUR_FACTOR, LONG_DETOUR, NO_ROAD_ROUTE, REACHABLE, Snapper, describe_edge,
    explain, load_places, place_status, resolve_base, route_all,
)
from .area import slug, utm_crs
from .roads import BLOCKED, NODATA, add_common_args, load_and_classify, log, min_run_samples

CELL_M = 100
MAX_NODE_M = 500.0
MIN_CONFIDENCE = 0.75  # same as earth.MIN_BUILDING_CONFIDENCE (earth needs Earth Engine to import)

IN_WATER = "in_flood_water"
USES_UNKNOWN = "uses_unknown_roads"
NO_ROAD_500 = "no_road_within_500m"
SETTLEMENT_STATUSES = (IN_WATER, CUT_OFF, LONG_DETOUR, USES_UNKNOWN, REACHABLE, NO_ROAD_ROUTE, NO_ROAD_500)


# ---------------------------------------------------------------- pure logic (unit tested)

def settlement_status(water_value: int, node_dist_m: float, normal_m: float | None, dry_m: float | None,
                      uses_unknown: bool, max_node_m: float = MAX_NODE_M,
                      factor: float = DETOUR_FACTOR) -> str:
    """One status per cell; the order of the checks is the order in the module docstring."""
    if water_value == 1:
        return IN_WATER
    if node_dist_m > max_node_m:
        return NO_ROAD_500
    status = place_status(normal_m, dry_m, factor)
    if status == REACHABLE and uses_unknown:
        return USES_UNKNOWN
    return status


def classify_cells(G: nx.MultiGraph, base, nodes, node_dist_m, water_values,
                   max_node_m: float = MAX_NODE_M, factor: float = DETOUR_FACTOR) -> dict:
    """Statuses for many cells: nodes[i] is cell i's nearest road node.

    Returns arrays: status, normal_m, dry_m (NaN where none), uses_unknown, and the
    route_all() result under "routes".
    """
    r = route_all(G, base)
    n = len(nodes)
    status = np.empty(n, dtype=object)
    normal = np.full(n, np.nan)
    dry = np.full(n, np.nan)
    unknown = np.zeros(n, dtype=bool)
    for i, (node, dist, w) in enumerate(zip(nodes, node_dist_m, water_values)):
        routed = dist <= max_node_m
        n_m = r["normal"].get(node) if routed else None
        d_m = r["dry"].get(node) if routed else None
        u = bool(r["uses_unknown"].get(node, False)) if routed else False
        status[i] = settlement_status(int(w), float(dist), n_m, d_m, u, max_node_m, factor)
        if n_m is not None:
            normal[i] = n_m
        if d_m is not None:
            dry[i] = d_m
        unknown[i] = u and d_m is not None
    return {"status": status, "normal_m": normal, "dry_m": dry, "uses_unknown": unknown, "routes": r}


def buildings_by_status(status: np.ndarray, buildings: np.ndarray) -> dict:
    """Building totals per status; every status is present, so the values add up to buildings.sum()."""
    return {s: int(buildings[status == s].sum()) for s in SETTLEMENT_STATUSES}


def cut_off_clusters(G: nx.MultiGraph, D: nx.MultiGraph, status, nodes, weights) -> list[dict]:
    """Group cut-off cells by the dry 'island' (connected part of the dry graph) of their node.

    All cells in one island are sealed off by the same likely_blocked roads. Returns one
    dict per island, largest (by weights) first: island nodes, cell indices, weight, and
    the blocked edges joining the island to the rest of the network.
    """
    comp_of = {}
    clusters = {}
    for i in np.flatnonzero(status == CUT_OFF):
        node = nodes[i]
        if node not in comp_of:
            comp = nx.node_connected_component(D, node)
            cid = len(clusters)
            for m in comp:
                comp_of[m] = cid
            clusters[cid] = {"island": comp, "cells": [], "weight": 0}
        c = clusters[comp_of[node]]
        c["cells"].append(int(i))
        c["weight"] += int(weights[i])
    out = sorted(clusters.values(), key=lambda c: -c["weight"])
    for c in out:
        isl = c["island"]
        c["cut_edges"] = [(u, v, k, d) for u, v, k, d in G.edges(keys=True, data=True)
                          if d.get("status") == BLOCKED and ((u in isl) != (v in isl))]
    return out


# ---------------------------------------------------------------- building grid (Earth Engine)

def building_grid_path(state: str, district: str, buffer_km: float, data_dir: Path) -> Path:
    return data_dir / f"{slug(district)}_{slug(state)}_buildings_{CELL_M}m_conf{MIN_CONFIDENCE:g}_buf{buffer_km:g}km.tif"


def load_building_grid(state: str, district_name: str, district, analysis, buffer_km: float,
                       data_dir: Path) -> tuple[np.ndarray, rasterio.Affine, str, dict]:
    """(counts[2, h, w], transform, crs, meta). Band 1: buildings in the analysis area;
    band 2: buildings whose centroid is in the district. Downloaded once, then cached."""
    path = building_grid_path(state, district_name, buffer_km, data_dir)
    meta_path = path.with_suffix(".json")
    if not path.exists():
        download_building_grid(path, meta_path, district, analysis)
    with rasterio.open(path) as src:
        return src.read(), src.transform, str(src.crs), json.loads(meta_path.read_text())


def download_building_grid(path: Path, meta_path: Path, district, analysis) -> None:
    import ee
    from shapely.geometry import mapping

    from . import earth, raster
    from .flood import init_earth_engine, load_project

    init_earth_engine(load_project())
    info = ee.data.getAsset(earth.OPEN_BUILDINGS)  # raises if the asset is missing
    to_ee = lambda g: ee.Geometry(json.loads(json.dumps(mapping(g))), None, False)  # noqa: E731
    area_ee, district_ee = to_ee(analysis), to_ee(district)
    crs = str(utm_crs(district))
    bounds = tuple(gpd.GeoSeries([analysis], crs="EPSG:4326").to_crs(crs).total_bounds)
    grid = raster.make_grid_projected(bounds, CELL_M, crs)
    image = earth.building_count_image(area_ee, district_ee, MIN_CONFIDENCE)
    tile_dir = path.parent / "_building_tiles"
    if tile_dir.exists():
        shutil.rmtree(tile_dir)
    log(f"Counting Open Buildings v3 (confidence >= {MIN_CONFIDENCE}) on a {CELL_M} m grid in Earth Engine "
        f"({grid.width}x{grid.height} cells, {crs}) ...")
    tiles = raster.download_tiles(image, grid, tile_dir, log=log)
    counts = raster.merge_tiles(tiles, grid)
    shutil.rmtree(tile_dir)

    log("  cross-check: counting buildings in the district directly in Earth Engine ...")
    try:
        direct = int(earth.building_centroids(area_ee, MIN_CONFIDENCE).filterBounds(district_ee).size().getInfo())
    except Exception as e:  # a time-out here must not lose the downloaded grid
        direct = None
        log(f"  (direct count failed: {str(e)[:150]})")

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
        "direct_count_buildings_in_district": direct,
        "download_tiles": len(tiles),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=2) + "\n")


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
        args.state, args.district, district, analysis, buffer_km, data_dir)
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
    nodes, node_dist = snap.nearest_nodes(c_proj)
    edge_dist = snap.road_distance(c_proj)  # nearest point on any road (diagnostic only)
    log(f"Base {lat:.5f},{lon:.5f} ({how}) -> node {base}, {float(base_d[0]):,.0f} m away")

    log("Routing from the base to every road node (normal and dry graphs) ...")
    res = classify_cells(G, base, nodes, node_dist, water)
    status = res["status"]

    # Nearest OSM place (labels only)
    places, _ = load_places(args.state, args.district, district, data_dir)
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
    assert classify_cells(G, base, [base], [0.0], [0])["status"][0] == REACHABLE  # base reaches itself
    # The 500 m rule is on the nearest road NODE (junctions and dead ends of the simplified
    # OSM graph). Split that bucket by the distance to the nearest point on any road.
    far = status == NO_ROAD_500
    no_road_split = {
        "road_within_500m_but_nearest_node_farther": int(b_in[far & (edge_dist <= MAX_NODE_M)].sum()),
        "no_road_at_all_within_500m": int(b_in[far & (edge_dist > MAX_NODE_M)].sum()),
    }

    # Cut-off clusters (by dry island), ranked by buildings in the district
    clusters = cut_off_clusters(G, res["routes"]["dry_graph"], status, nodes, b_in)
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
        ex = explain(G, base, nodes[i0])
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
        "road_node_m": np.round(node_dist, 1),
        "road_edge_m": np.round(edge_dist, 1),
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
                   "water_mask": str(out_dir / "water_after.tif"), "building_grid": grid_meta},
        "settings": {
            "cell_m": CELL_M, "cell_crs": crs, "min_building_confidence": MIN_CONFIDENCE,
            "max_cell_to_road_node_m": MAX_NODE_M, "detour_factor": DETOUR_FACTOR,
            "likely_blocked_min_water_run_m": args.min_water_run_m,
            "likely_blocked_consecutive_water_samples": min_run_samples(args.min_water_run_m),
            "analysis_buffer_km": buffer_km,
            "statistics_area": "buildings whose centroid is inside the true district",
            "status_order": list(SETTLEMENT_STATUSES),
        },
        "base": {"lat": lat, "lon": lon, "source": how, "node": str(base), "snap_m": round(float(base_d[0]), 1)},
        "buildings_in_district": {"total": total, "by_status": by_status,
                                  "no_road_within_500m_split": no_road_split},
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
    for s in SETTLEMENT_STATUSES:
        print(f"  {s:<22}{by_status[s]:>10,} buildings ({100 * by_status[s] / max(total, 1):5.1f}%)"
              f"{cells_by_status[s]:>8,} cells")
    print(f"    of {NO_ROAD_500}: {no_road_split['road_within_500m_but_nearest_node_farther']:,} have a road "
          f"within 500 m but no road node; {no_road_split['no_road_at_all_within_500m']:,} have no road at all")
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
