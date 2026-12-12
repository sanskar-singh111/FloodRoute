"""FloodRoute Week 2: which places are cut off from a base, and dry routes to them.

Normal graph = every OSM drive road. Dry graph = the same without likely_blocked roads
(unknown roads are kept, but a route that uses them is flagged). For each OSM place
(village, hamlet, town) the shortest road distance from the base is computed in both
graphs with Dijkstra (weight = length in metres):

    cut_off        reachable normally, not reachable in the dry graph
    long_detour    dry km > 1.5 x normal km
    reachable      otherwise
    no_road_route  not reachable even on the normal graph (separate road fragment)
    skipped_far_from_road  more than 500 m from any road; not routed

Example:
    python -m floodroute.access --state Assam --district Golaghat --after-date 2026-08-10 \\
        [--base LAT,LON] [--to "Place name"]
"""

from __future__ import annotations

import argparse
import difflib
import json
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import Point

from . import __version__
from .roads import (
    BLOCKED, UNKNOWN, add_common_args, edge_geometry, load_and_classify, log,
    min_run_samples, print_road_summary, road_summary, slug, write_roads_geojson, _configure_osmnx,
)

DETOUR_FACTOR = 1.5
MAX_SNAP_M = 500.0
NEARBY_M = 1000.0
PLACE_TYPES = ("village", "hamlet", "town")
DEFAULT_BASE_QUERY = "Golaghat, Assam"

CUT_OFF, LONG_DETOUR, REACHABLE = "cut_off", "long_detour", "reachable"
NO_ROAD_ROUTE, SKIPPED = "no_road_route", "skipped_far_from_road"
PLACE_STATUSES = (CUT_OFF, LONG_DETOUR, REACHABLE, NO_ROAD_ROUTE, SKIPPED)


# ---------------------------------------------------------------- pure graph logic (unit tested)

def dry_graph(G: nx.MultiGraph) -> nx.MultiGraph:
    """Copy of G without likely_blocked edges. Every node is kept."""
    D = G.copy()
    D.remove_edges_from([(u, v, k) for u, v, k, s in G.edges(keys=True, data="status") if s == BLOCKED])
    return D


def place_status(normal_m: float | None, dry_m: float | None, factor: float = DETOUR_FACTOR) -> str:
    if normal_m is None:
        return NO_ROAD_ROUTE
    if dry_m is None:
        return CUT_OFF
    if dry_m > factor * normal_m:
        return LONG_DETOUR
    return REACHABLE


def best_edge(G: nx.MultiGraph, a, b) -> tuple:
    """The shortest of the parallel edges between a and b: (key, data)."""
    return min(G[a][b].items(), key=lambda kv: kv[1].get("length", 0.0))


def path_from_preds(preds: dict, base, target) -> list | None:
    if target != base and not preds.get(target):
        return None
    path = [target]
    while path[-1] != base:
        path.append(preds[path[-1]][0])
    return path[::-1]


def path_edges(G: nx.MultiGraph, path: list) -> list[tuple]:
    """(u, v, key, data) for each step of a node path, using the shortest parallel edge."""
    out = []
    for a, b in zip(path[:-1], path[1:]):
        k, d = best_edge(G, a, b)
        out.append((a, b, k, d))
    return out


def assess(G: nx.MultiGraph, base, targets: dict, factor: float = DETOUR_FACTOR) -> dict:
    """Route from base to each target node in the normal and dry graphs.

    targets: {place_id: node}. Returns {place_id: {...}} with status, normal_m, dry_m,
    route_uses_unknown_roads and the dry path (list of nodes) when one exists.
    """
    D = dry_graph(G)
    normal = nx.single_source_dijkstra_path_length(G, base, weight="length")
    preds, dry = nx.dijkstra_predecessor_and_distance(D, base, weight="length")
    out = {}
    for pid, node in targets.items():
        n_m, d_m = normal.get(node), dry.get(node)
        status = place_status(n_m, d_m, factor)
        path = path_from_preds(preds, base, node) if d_m is not None else None
        uses_unknown = bool(path) and any(d.get("status") == UNKNOWN for *_, d in path_edges(D, path))
        out[pid] = {
            "status": status,
            "normal_m": n_m,
            "dry_m": d_m,
            "route_uses_unknown_roads": uses_unknown,
            "dry_path": path,
        }
    return out


def route_all(G: nx.MultiGraph, base) -> dict:
    """Distances from base to EVERY node, for many targets at once (same rules as assess).

    Returns {"normal": {node: m}, "dry": {node: m}, "uses_unknown": {node: bool},
    "dry_graph": D, "preds": preds}. uses_unknown[n] is True when the dry route that
    assess() would report (predecessor chain preds[n][0], shortest parallel edge per
    step) uses an unknown road.
    """
    D = dry_graph(G)
    normal = nx.single_source_dijkstra_path_length(G, base, weight="length")
    preds, dry = nx.dijkstra_predecessor_and_distance(D, base, weight="length")
    uses = {base: False}
    for start in dry:
        chain = []
        n = start
        while n not in uses:
            chain.append(n)
            n = preds[n][0]
        flag = uses[n]
        for m in reversed(chain):
            _, d = best_edge(D, preds[m][0], m)
            flag = flag or d.get("status") == UNKNOWN
            uses[m] = flag
    return {"normal": normal, "dry": dry, "uses_unknown": uses, "dry_graph": D, "preds": preds}


def explain(G: nx.MultiGraph, base, node) -> dict:
    """Which likely_blocked edges cause a place's status.

    - blocked_on_normal_route: blocked edges on the normal shortest route
    - cut_edges (only when cut off): blocked edges joining the place's dry 'island'
      (its connected part of the dry graph) to the rest of the network
    """
    D = dry_graph(G)
    normal_path = nx.shortest_path(G, base, node, weight="length")
    on_route = [(a, b, k, d) for a, b, k, d in path_edges(G, normal_path) if d.get("status") == BLOCKED]
    info = {"normal_path": normal_path, "blocked_on_normal_route": on_route}
    if not nx.has_path(D, base, node):
        island = nx.node_connected_component(D, node)
        info["island_nodes"] = island
        info["cut_edges"] = [
            (u, v, k, d) for u, v, k, d in G.edges(keys=True, data=True)
            if d.get("status") == BLOCKED and ((u in island) != (v in island))
        ]
    return info


# ---------------------------------------------------------------- OSM places and snapping

QUERY_SIMPLIFY_DEG = 0.01
MAIN_OVERPASS = "https://overpass-api.de/api"
MIRROR_OVERPASS = "https://overpass.kumi.systems/api"


def places_query_polygon(polygon, tol: float = QUERY_SIMPLIFY_DEG):
    """Few-vertex polygon for the Overpass query that still covers the whole district.

    Simplifying can move the edge inward by up to `tol`, so buffer by `tol` first.
    Results are clipped to the exact district polygon afterwards.
    """
    return polygon.buffer(tol).simplify(tol)


def _fetch_places_once(ox, query_poly, url: str):
    ox.settings.overpass_url = url
    ox.settings.overpass_rate_limit = url == MAIN_OVERPASS  # the mirror has no /status endpoint
    return ox.features_from_polygon(query_poly, tags={"place": list(PLACE_TYPES)})


def load_places(state: str, district: str, polygon, data_dir: Path, source=None) -> tuple[gpd.GeoDataFrame, int]:
    """OSM nodes tagged place=village/hamlet/town inside the polygon (cached). Returns (places, non_node_count).

    source: an osm.OsmSource. From a Geofabrik extract, the place nodes inside the query polygon are read
    from the file. From Overpass (the default when no source is given): one request for a simplified
    polygon (OSMnx is told not to split it), retried once on a mirror if the main server fails. Either
    way the nodes are then clipped to the exact district polygon.
    """
    from .osm import OsmSource, place_nodes

    source = source or OsmSource("overpass")
    path = data_dir / f"{slug(district)}_{slug(state)}_places{source.cache_tag}.geojson"
    meta = path.with_suffix(".json")
    if path.exists():
        return gpd.read_file(path), json.loads(meta.read_text())["non_node_places"]

    query_poly = places_query_polygon(polygon)
    if source.kind == "geofabrik":
        log(f"Reading OSM places (village, hamlet, town) from {source.describe()} ...")
        rows, non_nodes = place_nodes(source.pbfs, query_poly, PLACE_TYPES)
        lon = np.array([r["lon"] for r in rows], dtype=float)
        lat = np.array([r["lat"] for r in rows], dtype=float)
        inside = shapely.contains_xy(polygon, lon, lat) if rows else np.zeros(0, bool)
        log(f"  {len(rows)} place nodes in the query area, {int(inside.sum())} inside the district polygon")
        kept = [r for r, ok in zip(rows, inside) if ok]
        places = gpd.GeoDataFrame(
            {
                "osm_id": [f"node/{r['id']}" for r in kept],
                "name": [r["name"] or r["name:en"] or "(unnamed)" for r in kept],
                "place": [r["place"] for r in kept],
            },
            geometry=gpd.points_from_xy([r["lon"] for r in kept], [r["lat"] for r in kept]),
            crs="EPSG:4326",
        )
        used, n_query = source.record(), len(rows)
        query = (f"place in {list(PLACE_TYPES)}, nodes in the district polygon buffered+simplified "
                 f"{QUERY_SIMPLIFY_DEG} deg, read from the extract; non-node count is ways only")
    else:
        places, non_nodes, used, n_query, inside = _places_from_overpass(polygon, query_poly, data_dir)
        query = (f"place in {list(PLACE_TYPES)}, district polygon buffered+simplified {QUERY_SIMPLIFY_DEG} deg, "
                 "one request")

    data_dir.mkdir(parents=True, exist_ok=True)
    places.to_file(path, driver="GeoJSON")
    meta.write_text(json.dumps({
        "non_node_places": non_nodes,
        "overpass_url" if source.kind == "overpass" else "osm": used,
        "query": query,
        "nodes_in_query_area": int(n_query),
        "nodes_inside_district": int(np.sum(inside)),
    }, indent=2))
    return places, non_nodes


def _places_from_overpass(polygon, query_poly, data_dir: Path):
    ox = _configure_osmnx(data_dir)
    ox.settings.max_query_area_size = 1e12  # m2; large enough that OSMnx sends a single query
    ox.settings.requests_timeout = 300
    log(f"Downloading OSM places (village, hamlet, town) in one Overpass request "
        f"({len(query_poly.exterior.coords) if query_poly.geom_type == 'Polygon' else '?'} vertices) ...")
    used = MAIN_OVERPASS
    try:
        feats = _fetch_places_once(ox, query_poly, MAIN_OVERPASS)
    except Exception as e:  # timeouts and HTTP errors surface as several exception types
        log(f"  main Overpass server failed ({type(e).__name__}: {str(e)[:150]}); retrying once on {MIRROR_OVERPASS}")
        used = MIRROR_OVERPASS
        feats = _fetch_places_once(ox, query_poly, MIRROR_OVERPASS)
    finally:
        ox.settings.overpass_url = MAIN_OVERPASS
        ox.settings.overpass_rate_limit = True

    feats = feats[feats["place"].isin(PLACE_TYPES)]
    is_node = feats.index.get_level_values(0) == "node"
    nodes = feats[is_node].copy()
    inside = nodes.geometry.within(polygon).values
    log(f"  {len(nodes)} place nodes in the query area, {int(inside.sum())} inside the district polygon")
    nodes = nodes[inside]
    name = nodes["name"] if "name" in nodes else None
    if "name:en" in nodes:
        name = name.fillna(nodes["name:en"]) if name is not None else nodes["name:en"]
    places = gpd.GeoDataFrame(
        {
            "osm_id": [f"node/{i}" for i in nodes.index.get_level_values(1)],
            "name": (name.fillna("(unnamed)") if name is not None else "(unnamed)"),
            "place": nodes["place"].values,
        },
        geometry=nodes.geometry.values,
        crs="EPSG:4326",
    ).reset_index(drop=True)
    return places, int((~is_node).sum()), used, len(inside), inside


class Snapper:
    """Nearest graph node and distance to the nearest road, in a local UTM projection."""

    def __init__(self, G: nx.MultiGraph, edges: gpd.GeoDataFrame):
        self.crs = edges.estimate_utm_crs()
        node_ids = list(G.nodes)
        pts = gpd.GeoSeries([Point(G.nodes[n]["x"], G.nodes[n]["y"]) for n in node_ids], crs="EPSG:4326")
        self.node_ids = np.array(node_ids, dtype=object)
        self.node_xy = shapely.get_coordinates(pts.to_crs(self.crs).values)
        self.kd = cKDTree(self.node_xy)
        self.edge_geoms = edges.geometry.to_crs(self.crs).values
        self.tree = shapely.STRtree(self.edge_geoms)

    def project(self, geoms: gpd.GeoSeries) -> np.ndarray:
        return geoms.to_crs(self.crs).values

    def nearest_nodes(self, geoms_utm) -> tuple[np.ndarray, np.ndarray]:
        dist, idx = self.kd.query(shapely.get_coordinates(geoms_utm))
        return self.node_ids[idx], dist

    def nearest_edges(self, geoms_utm) -> tuple[np.ndarray, np.ndarray]:
        """Row index (in `edges`) of the nearest edge to each point, and the distance in metres."""
        idx_in, idx_tree = self.tree.query_nearest(geoms_utm, return_distance=False, all_matches=False)
        edge = np.full(len(geoms_utm), -1, dtype=int)
        edge[idx_in] = idx_tree
        if (edge < 0).any():
            raise RuntimeError("Some points have no nearest road edge")
        return edge, shapely.distance(geoms_utm, self.edge_geoms[edge])

    def road_distance(self, geoms_utm) -> np.ndarray:
        idx_in, idx_tree = self.tree.query_nearest(geoms_utm, return_distance=False, all_matches=False)
        out = np.full(len(geoms_utm), np.inf)
        out[idx_in] = shapely.distance(geoms_utm[idx_in], self.edge_geoms[idx_tree])
        return out

    def edges_within(self, geoms_utm, radius_m: float) -> np.ndarray:
        idx_in, _ = self.tree.query(geoms_utm, predicate="dwithin", distance=radius_m)
        return np.bincount(idx_in, minlength=len(geoms_utm))


def resolve_base(base_arg: str | None, data_dir: Path) -> tuple[float, float, str]:
    if base_arg:
        try:
            lat, lon = (float(x) for x in base_arg.split(","))
        except ValueError:
            raise SystemExit(f"--base must be LAT,LON (e.g. 26.52,93.96), got {base_arg!r}")
        return lat, lon, "given with --base"
    ox = _configure_osmnx(data_dir)
    lat, lon = ox.geocode(DEFAULT_BASE_QUERY)
    return float(lat), float(lon), f"geocoded '{DEFAULT_BASE_QUERY}' with OSMnx (Nominatim)"


# ---------------------------------------------------------------- outputs

def route_gdf(G: nx.MultiGraph, path: list, route_type: str) -> gpd.GeoDataFrame:
    rows = []
    for seq, (a, b, k, d) in enumerate(path_edges(G, path)):
        geom = edge_geometry(G, a, b, d)
        # orient the segment from a to b
        ax, ay = G.nodes[a]["x"], G.nodes[a]["y"]
        x0, y0 = geom.coords[0]
        if (x0 - ax) ** 2 + (y0 - ay) ** 2 > 1e-12:
            geom = shapely.reverse(geom)
        rows.append({"seq": seq, "route": route_type, "from_node": str(a), "to_node": str(b),
                     "name": str(d.get("name", "") or ""), "highway": d.get("highway_class", ""),
                     "status": d.get("status", ""), "length_m": round(float(d.get("length", 0.0)), 1),
                     "geometry": geom})
    return gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")


def describe_edge(G, u, v, k, d) -> str:
    name = d.get("name") or "(no name)"
    if isinstance(name, list):
        name = "; ".join(name)
    y = (G.nodes[u]["y"] + G.nodes[v]["y"]) / 2
    x = (G.nodes[u]["x"] + G.nodes[v]["x"]) / 2
    return (f"{name} [{d.get('highway_class', '?')}], {d.get('length', 0):,.0f} m, "
            f"{d.get('water_run_m', 0):,.0f} m under water, near {y:.4f},{x:.4f}")


def find_place(places: gpd.GeoDataFrame, name: str) -> int:
    hits = places.index[places["name"].str.lower() == name.lower()].tolist()
    if not hits:
        close = difflib.get_close_matches(name, places["name"].unique().tolist(), n=8, cutoff=0.6)
        raise SystemExit(f"No place named {name!r}. Closest names: {', '.join(close) or '(none)'}")
    if len(hits) > 1:
        routed = [i for i in hits if places.at[i, "status"] not in (SKIPPED,)]
        log(f"Note: {len(hits)} places are named {name!r}; using {places.at[(routed or hits)[0], 'osm_id']}.")
        return (routed or hits)[0]
    return hits[0]


# ---------------------------------------------------------------- CLI

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m floodroute.access",
                                description="Cut-off places and dry routes from a base, using the Week 1 water mask.")
    add_common_args(p)
    p.add_argument("--base", help=f"Base as LAT,LON (default: geocode '{DEFAULT_BASE_QUERY}')")
    p.add_argument("--to", help="Place name: save its dry route to route.geojson and explain its status")
    return p


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    data_dir = Path(args.data_dir)
    out_dir, polygon, _, G, edges = load_and_classify(args)
    snap = Snapper(G, edges)

    # Base
    lat, lon, how = resolve_base(args.base, data_dir)
    base_utm = snap.project(gpd.GeoSeries([Point(lon, lat)], crs="EPSG:4326"))
    base_nodes, base_dist = snap.nearest_nodes(base_utm)
    base, base_dist = base_nodes[0], float(base_dist[0])
    touching = [(u, v, k, d) for u, v, k, d in G.edges(base, keys=True, data=True) if d.get("status") == BLOCKED]
    log(f"Base {lat:.5f},{lon:.5f} ({how}) -> node {base}, {base_dist:,.0f} m away")
    if touching:
        print(f"WARNING: the base node touches {len(touching)} likely_blocked road(s):")
        for e in touching:
            print(f"  - {describe_edge(G, *e)}")

    # Places
    places, non_nodes = load_places(args.state, args.district, polygon, data_dir, args.osm)
    utm = snap.project(places.geometry)
    nodes, node_dist = snap.nearest_nodes(utm)
    places["node"] = nodes
    places["node_dist_m"] = node_dist.round(1)
    places["road_dist_m"] = snap.road_distance(utm).round(1)
    places["roads_within_1km"] = snap.edges_within(utm, NEARBY_M)
    routed = places["road_dist_m"] <= MAX_SNAP_M

    results = assess(G, base, {i: places.at[i, "node"] for i in places.index[routed]})
    places["status"] = SKIPPED
    places["normal_km"] = np.nan
    places["dry_km"] = np.nan
    places["route_uses_unknown_roads"] = False
    for i, r in results.items():
        places.at[i, "status"] = r["status"]
        places.at[i, "normal_km"] = None if r["normal_m"] is None else round(r["normal_m"] / 1000, 2)
        places.at[i, "dry_km"] = None if r["dry_m"] is None else round(r["dry_m"] / 1000, 2)
        places.at[i, "route_uses_unknown_roads"] = r["route_uses_unknown_roads"]

    # Sanity checks
    self_check = assess(G, base, {"base": base})["base"]
    assert self_check["status"] == REACHABLE and self_check["normal_m"] == 0 and self_check["dry_m"] == 0, self_check
    counts = {s: int((places["status"] == s).sum()) for s in PLACE_STATUSES}
    assert sum(counts.values()) == len(places), (counts, len(places))

    # Save
    write_roads_geojson(edges, out_dir / "roads.geojson")
    p_out = out_dir / "places.geojson"
    if p_out.exists():
        p_out.unlink()
    places.assign(node=places["node"].astype(str)).to_file(p_out, driver="GeoJSON")

    rsum = road_summary(edges)
    cut = places[places["status"] == CUT_OFF].sort_values(["roads_within_1km", "normal_km"], ascending=[False, True])
    top10 = cut.head(10)
    unknown_routes = int(places["route_uses_unknown_roads"].sum())
    summary = {
        "tool": "floodroute.access",
        "version": __version__,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "radar estimate, not validated",
        "inputs": {"state": args.state, "district": args.district, "after_date": args.after_date,
                   "water_mask": str(out_dir / "water_after.tif"), "osm": args.osm.record()},
        "settings": {
            "osm_network": "OSMnx network_type='drive', simplified, undirected, all fragments kept",
            "sample_spacing_m": 10, "likely_blocked_min_water_run_m": args.min_water_run_m,
            "likely_blocked_consecutive_water_samples": min_run_samples(args.min_water_run_m),
            "detour_factor": DETOUR_FACTOR, "max_place_to_road_m": MAX_SNAP_M,
            "place_types": list(PLACE_TYPES), "nearby_roads_radius_m": NEARBY_M,
        },
        "base": {"lat": lat, "lon": lon, "source": how, "node": str(base), "snap_m": round(base_dist, 1),
                 "touches_likely_blocked": bool(touching)},
        "roads": rsum,
        "places": {"role": "secondary output: OSM place nodes are sparse (about 58 for ~1,000 villages); "
                           "the building-based results are in settlements.geojson / settlements.json",
                   "total": len(places), "by_status": counts,
                   "route_uses_unknown_roads": unknown_routes,
                   "non_node_place_features_ignored": non_nodes},
        "top_cut_off": [
            {"name": r["name"], "place": r["place"], "osm_id": r["osm_id"],
             "roads_within_1km": int(r["roads_within_1km"]), "normal_km": r["normal_km"]}
            for _, r in top10.iterrows()
        ],
        "files": ["roads.geojson", "places.geojson", "access.json"],
    }

    print()
    print_road_summary(rsum)
    print()
    print(f"Places (OSM village/hamlet/town nodes): {len(places)}")
    for s in PLACE_STATUSES:
        print(f"  {s:<24}{counts[s]:>6}")
    print(f"  routes using unknown roads: {unknown_routes}")
    print()
    print("Cut-off places with the most roads within 1 km:")
    for _, r in top10.iterrows():
        print(f"  {r['name']:<28} {r['place']:<8} {int(r['roads_within_1km']):>3} roads   "
              f"normally {r['normal_km']:.1f} km from base")

    if args.to:
        i = find_place(places, args.to)
        r = places.loc[i]
        print()
        print(f"{r['name']} ({r['place']}, {r['osm_id']}): {r['status']}")
        if r["status"] in (SKIPPED, NO_ROAD_ROUTE):
            print("  No route to explain.")
        else:
            res = results[i]
            print(f"  normal route {r['normal_km']:.2f} km, dry route "
                  + ("none" if res["dry_path"] is None else f"{r['dry_km']:.2f} km")
                  + (" (uses unknown roads)" if r["route_uses_unknown_roads"] else ""))
            ex = explain(G, base, r["node"])
            print(f"  likely_blocked roads on the normal route: {len(ex['blocked_on_normal_route'])}")
            for e in ex["blocked_on_normal_route"]:
                print(f"    - {describe_edge(G, *e)}")
            if "cut_edges" in ex:
                print(f"  dry 'island' around it: {len(ex['island_nodes'])} road nodes, sealed by "
                      f"{len(ex['cut_edges'])} likely_blocked road(s):")
                for e in ex["cut_edges"][:15]:
                    print(f"    - {describe_edge(G, *e)}")
            D = dry_graph(G)
            path, kind = (res["dry_path"], "dry") if res["dry_path"] else (ex["normal_path"], "normal (no dry route exists)")
            rg = route_gdf(D if res["dry_path"] else G, path, kind)
            r_out = out_dir / "route.geojson"
            if r_out.exists():
                r_out.unlink()
            rg.to_file(r_out, driver="GeoJSON")
            summary["route"] = {"to": r["name"], "osm_id": r["osm_id"], "type": kind,
                                "km": round(float(rg["length_m"].sum()) / 1000, 2)}
            summary["files"].append("route.geojson")
            print(f"  saved {kind} route to {r_out}")

    (out_dir / "access.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print()
    print(f"Saved to {out_dir}/  (radar estimate, not validated)")


if __name__ == "__main__":
    main()
