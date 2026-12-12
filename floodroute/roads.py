"""FloodRoute Week 2: road status from the Week 1 water mask.

Builds the OpenStreetMap drivable road network for the analysis area (the GAUL
district buffered by the same distance as the Week 1 masks, 5 km by default) with
OSMnx, from a local Geofabrik extract (default, see osm.py) or the Overpass API
(--osm-source overpass), cached in data/; then samples the unfiltered water_after.tif along every road
edge, about every 10 m, and gives each edge a status:

    likely_blocked  water covers at least MIN_WATER_RUN_M (40 m) of continuous road:
                    4 or more consecutive ~10 m samples are water; or EVERY sample on
                    the edge is water (short edges under 40 m)
    unknown         any sample is no-data (255) and the edge is not likely_blocked
    open            otherwise

Road lengths are reported for the part of each edge inside the true district only.

Example:
    python -m floodroute.roads --state Assam --district Golaghat --after-date 2026-08-10
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import sys
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import rasterio
import shapely
from shapely.geometry import LineString

from .area import analysis_polygon, length_inside_m
from .area import district_polygon  # noqa: F401  (re-exported for older callers)

NODATA = 255
SAMPLE_SPACING_M = 10.0
MIN_WATER_RUN_M = 40.0

DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")

BLOCKED, UNKNOWN, OPEN = "likely_blocked", "unknown", "open"
STATUSES = (BLOCKED, UNKNOWN, OPEN)

# Main roads, for comparison with the GRIP4 main-roads check. *_link ramps are included.
MAIN_CLASSES = ("trunk", "primary", "secondary")
# Order used when an edge carries several highway tags (after OSMnx simplification)
CLASS_RANK = [
    "motorway", "trunk", "primary", "secondary", "tertiary",
    "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link",
    "unclassified", "residential", "living_street", "service", "road",
]


def slug(text: str) -> str:
    import re

    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- inputs

def outputs_dir(district: str, after_date: str, root: Path = OUTPUT_DIR) -> Path:
    return root / f"{slug(district)}_{after_date}"


def flood_command(state: str, district: str, after_date: str) -> str:
    from datetime import date, timedelta

    nxt = (date.fromisoformat(after_date) + timedelta(days=1)).isoformat()
    return (
        f".venv/bin/python -m floodroute.flood --state {state} --district {district} "
        f"--before <BEFORE_START> <BEFORE_END> --after {after_date} {nxt}"
    )


def require_flood_outputs(state: str, district: str, after_date: str, root: Path = OUTPUT_DIR) -> Path:
    out = outputs_dir(district, after_date, root)
    tif = out / "water_after.tif"
    if not tif.exists():
        sys.exit(
            f"No Week 1 output at {tif}.\n"
            "Run the flood pipeline for this district and date first, for example:\n"
            f"  {flood_command(state, district, after_date)}\n"
            "(choose a dry-season before window, e.g. 2026-07-15 2026-07-31 for Golaghat).\n"
            "The output folder is named after the actual after-image date, so --after-date "
            "must match it."
        )
    return out


def _configure_osmnx(data_dir: Path):
    import osmnx as ox

    ox.settings.use_cache = True
    ox.settings.cache_folder = str(data_dir / "osmnx_cache")
    ox.settings.log_console = False
    return ox


def graph_cache_path(state: str, district: str, buffer_km: float, data_dir: Path = DATA_DIR,
                     cache_tag: str = "") -> Path:
    return data_dir / f"{slug(district)}_{slug(state)}_drive_buf{buffer_km:g}km{cache_tag}.graphml"


def road_graph(state: str, district: str, polygon, data_dir: Path = DATA_DIR,
               buffer_km: float = 0.0, source=None, area_tag: str = "") -> nx.MultiGraph:
    """Undirected OSM drive network inside the (analysis-area) polygon; cached as GraphML in data/.

    source: an osm.OsmSource (default: Overpass, as before). area_tag: added to the cache name when
    the polygon is not the plain analysis area (e.g. '_india' when clipped to India)."""
    from .osm import OsmSource, graph_from_extract

    source = source or OsmSource("overpass")
    ox = _configure_osmnx(data_dir)
    path = graph_cache_path(state, district, buffer_km, data_dir, area_tag + source.cache_tag)
    if path.exists():
        log(f"Loading cached road network {path} ...")
        G = ox.load_graphml(path)
    elif source.kind == "geofabrik":
        log(f"Building the OpenStreetMap drive network from {source.describe()} (cached afterwards) ...")
        G = graph_from_extract(source.pbfs, polygon, network_type="drive", simplify=True, retain_all=True)
        data_dir.mkdir(parents=True, exist_ok=True)
        ox.save_graphml(G, path)
    else:
        log("Downloading the OpenStreetMap drive network with OSMnx (Overpass; cached afterwards) ...")
        G = ox.graph_from_polygon(polygon, network_type="drive", simplify=True, retain_all=True)
        data_dir.mkdir(parents=True, exist_ok=True)
        ox.save_graphml(G, path)
    # One-way rules do not matter for rescue access
    return ox.convert.to_undirected(G)


# ---------------------------------------------------------------- per-edge sampling

def highway_class(value) -> str:
    """One class per edge. Lists (from simplification) keep the most important class."""
    if isinstance(value, str) and value.startswith("["):
        value = ast.literal_eval(value)
    if isinstance(value, (list, tuple)):
        ranked = sorted(value, key=lambda v: CLASS_RANK.index(v) if v in CLASS_RANK else len(CLASS_RANK))
        return ranked[0]
    return str(value)


def is_main(cls: str) -> bool:
    return cls.removesuffix("_link") in MAIN_CLASSES


def edge_geometry(G, u, v, data) -> LineString:
    geom = data.get("geometry")
    if geom is None:
        geom = LineString([(G.nodes[u]["x"], G.nodes[u]["y"]), (G.nodes[v]["x"], G.nodes[v]["y"])])
    elif isinstance(geom, str):
        geom = shapely.from_wkt(geom)
    return geom


def sample_count(length_m: float, spacing_m: float = SAMPLE_SPACING_M) -> int:
    """Evenly spaced samples, both ends included, no more than spacing_m apart."""
    return max(2, math.ceil(length_m / spacing_m) + 1)


def longest_run(flags: np.ndarray) -> int:
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return best


def min_run_samples(min_run_m: float = MIN_WATER_RUN_M, spacing_m: float = SAMPLE_SPACING_M) -> int:
    """Consecutive water samples needed for likely_blocked: 40 m / 10 m = 4."""
    return max(1, math.ceil(min_run_m / spacing_m - 1e-9))


def classify_samples(values: np.ndarray, min_run_m: float = MIN_WATER_RUN_M,
                     spacing_m: float = SAMPLE_SPACING_M) -> tuple[str, int]:
    """Status of one edge from its samples (0 dry, 1 water, 255 no data), applied in this order:

    likely_blocked  >= min_run_m / spacing_m consecutive water samples (4 for 40 m),
                    or every sample is water (an edge too short for 4 samples)
    unknown         any no-data sample
    open            otherwise

    Returns (status, longest run of consecutive water samples).
    """
    water = values == 1
    run = longest_run(water)
    if run >= min_run_samples(min_run_m, spacing_m) or (len(values) > 0 and water.all()):
        return BLOCKED, run
    if (values == NODATA).any():
        return UNKNOWN, run
    return OPEN, run


def sample_raster(points_xy: np.ndarray, src) -> np.ndarray:
    """Nearest-pixel values at lon/lat points; points off the grid read as no-data."""
    band = src.read(1)
    inv = ~src.transform
    cols, rows = inv * (points_xy[:, 0], points_xy[:, 1])
    cols = np.floor(cols).astype(int)
    rows = np.floor(rows).astype(int)
    inside = (rows >= 0) & (rows < src.height) & (cols >= 0) & (cols < src.width)
    out = np.full(len(points_xy), NODATA, dtype=np.uint8)
    out[inside] = band[rows[inside], cols[inside]]
    return out


def classify_edges(G: nx.MultiGraph, water_tif: Path, min_run_m: float = MIN_WATER_RUN_M,
                   spacing_m: float = SAMPLE_SPACING_M) -> gpd.GeoDataFrame:
    """Sample every edge and write status/highway_class/water_run_m onto the graph edges.

    Returns a GeoDataFrame with one row per edge.
    """
    keys, geoms, lengths, counts = [], [], [], []
    for u, v, k, d in G.edges(keys=True, data=True):
        geom = edge_geometry(G, u, v, d)
        length = float(d.get("length", 0.0))
        keys.append((u, v, k))
        geoms.append(geom)
        lengths.append(length)
        counts.append(sample_count(length, spacing_m))

    fractions = np.concatenate([np.linspace(0.0, 1.0, n) for n in counts])
    owners = np.repeat(np.arange(len(geoms)), counts)
    pts = shapely.line_interpolate_point(np.array(geoms, dtype=object)[owners], fractions, normalized=True)
    xy = shapely.get_coordinates(pts)
    with rasterio.open(water_tif) as src:
        values = sample_raster(xy, src)

    rows = []
    start = 0
    for (u, v, k), geom, length, n in zip(keys, geoms, lengths, counts):
        vals = values[start:start + n]
        start += n
        status, run = classify_samples(vals, min_run_m, spacing_m)
        run_m = run * length / (n - 1)  # metres of road those samples stand for
        d = G.edges[u, v, k]
        cls = highway_class(d.get("highway", "road"))
        # sample_values: 0/1/255 from the geometry's first point to its last (used to attach settlements)
        d.update(status=status, highway_class=cls, water_run_m=run_m, sample_values=vals.copy())
        rows.append({
            "u": u, "v": v, "key": k,
            "osmid": str(d.get("osmid", "")),
            "name": _text(d.get("name")),
            "highway": cls,
            "main_road": is_main(cls),
            "length_m": round(length, 1),
            "status": status,
            "water_run_samples": int(run),
            "water_run_m": round(run_m, 1),
            "water_samples": int((vals == 1).sum()),
            "nodata_samples": int((vals == NODATA).sum()),
            "samples": int(n),
            "geometry": geom,
        })
    return gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")


def _text(value) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if isinstance(value, (list, tuple)):
        return "; ".join(map(str, value))
    return str(value)


def add_district_lengths(edges: gpd.GeoDataFrame, district) -> gpd.GeoDataFrame:
    """length_in_district_m: the part of each edge inside the true district (0 if outside)."""
    edges["length_in_district_m"] = length_inside_m(edges.geometry.values, edges["length_m"].values,
                                                    district).round(1)
    return edges


def km_by_status(edges: gpd.GeoDataFrame, column: str = "length_in_district_m") -> dict:
    """km per status, counting only the part of each edge inside the district."""
    col = column if column in edges else "length_m"
    out = {s: round(float(edges.loc[edges["status"] == s, col].sum()) / 1000, 1) for s in STATUSES}
    out["total"] = round(float(edges[col].sum()) / 1000, 1)
    return out


def road_summary(edges: gpd.GeoDataFrame) -> dict:
    inside = edges["length_in_district_m"] > 0 if "length_in_district_m" in edges else edges["length_m"] >= 0
    return {
        "note": "lengths are the parts of edges inside the true district",
        "all_roads_km": km_by_status(edges),
        "main_roads_km": km_by_status(edges[edges["main_road"]]),
        "main_road_classes": [f"{c}, {c}_link" for c in MAIN_CLASSES],
        "edges_touching_district": {s: int(((edges["status"] == s) & inside).sum()) for s in STATUSES},
        "analysis_area_km_incl_buffer": km_by_status(edges, "length_m"),
    }


def print_road_summary(summary: dict) -> None:
    def line(label, d):
        tot = d["total"] or 1
        print(f"{label:<26}{d['total']:>9,.1f} km   "
              + "   ".join(f"{s} {d[s]:,.1f} km ({100 * d[s] / tot:.1f}%)" for s in STATUSES))

    line("All OSM drive roads:", summary["all_roads_km"])
    line("Trunk/primary/secondary:", summary["main_roads_km"])
    print("  (km inside the district only; the network itself includes the buffer)")
    print("  (for reference: the earlier GRIP4 main-roads check had 35 of 471 km, 7.4%, in water;"
          " OSM is a different road set)")


def write_roads_geojson(edges: gpd.GeoDataFrame, path: Path) -> None:
    if path.exists():
        path.unlink()
    edges.drop(columns=["u", "v", "key"]).assign(
        u=edges["u"].astype(str), v=edges["v"].astype(str)
    ).to_file(path, driver="GeoJSON")


# ---------------------------------------------------------------- CLI

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m floodroute.roads",
                                description="Road status (open / likely_blocked / unknown) from the Week 1 water mask.")
    add_common_args(p)
    return p


def add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--state", required=True, help="GAUL1_NAME, e.g. Assam")
    p.add_argument("--district", required=True, help="GAUL2_NAME, e.g. Golaghat")
    p.add_argument("--after-date", required=True, help="After image date of the Week 1 run, YYYY-MM-DD")
    p.add_argument("--outdir", default=str(OUTPUT_DIR), help="Parent folder of Week 1 outputs (default: outputs)")
    p.add_argument("--data-dir", default=str(DATA_DIR), help="Cache folder for OSM data (default: data)")
    p.add_argument("--min-water-run-m", type=float, default=MIN_WATER_RUN_M,
                   help=f"Continuous water along a road for likely_blocked, metres; "
                        f"/ {SAMPLE_SPACING_M:g} m = consecutive samples (default {MIN_WATER_RUN_M:g} m = 4 samples)")
    add_osm_source_arg(p)


def add_osm_source_arg(p: argparse.ArgumentParser, default: str | None = None) -> None:
    from .osm import DEFAULT_SOURCE, SOURCES

    p.add_argument("--osm-source", choices=SOURCES, default=default or DEFAULT_SOURCE,
                   help="Where OpenStreetMap roads and places come from: a local Geofabrik extract, downloaded "
                        "once into data/osm/ (default), or the Overpass API")


def mask_buffer_km(out_dir: Path) -> float:
    """The buffer the Week 1 masks were made with (run.json). Roads use the same one."""
    run = json.loads((out_dir / "run.json").read_text())
    km = run.get("settings", {}).get("analysis_buffer_km")
    if km is None:
        sys.exit(
            f"{out_dir / 'run.json'} has no analysis_buffer_km: these masks were made before Week 2.5 "
            "and stop at the district line. Rerun floodroute.flood (it now maps the district + 5 km)."
        )
    return float(km)


def record_osm_source(out_dir: Path, record: dict) -> None:
    """Note in run.json where the OSM data came from (and the extract date) and the road network area."""
    path = out_dir / "run.json"
    run = json.loads(path.read_text())
    if run.get("osm") != record:
        run["osm"] = record
        path.write_text(json.dumps(run, indent=2) + "\n")


def load_and_classify(args):
    """Shared by roads, access and settlements: returns (out_dir, district, analysis, G, edges).

    The road network covers the analysis area minus any part outside India (area.road_network_area).
    Also sets args.osm (the osm.OsmSource used) and args.osm_record, and records them in run.json."""
    from . import osm
    from .area import road_network_area

    out_dir = require_flood_outputs(args.state, args.district, args.after_date, Path(args.outdir))
    data_dir = Path(args.data_dir)
    buffer_km = mask_buffer_km(out_dir)
    district = district_polygon(args.state, args.district, data_dir)
    analysis = analysis_polygon(district, buffer_km)
    roads_area, limit = road_network_area(args.state, args.district, analysis, buffer_km, data_dir)
    if limit["clipped"]:
        log(f"Road network limited to {limit['limited_to']}: {limit['removed_km2']:,.1f} km2 of the buffer is "
            "outside it and left out")
    args.osm = osm.resolve(getattr(args, "osm_source", None) or osm.DEFAULT_SOURCE, roads_area, data_dir)
    log(f"OpenStreetMap source: {args.osm.describe()}")
    args.osm_record = {**args.osm.record(), "road_network_area": limit}
    record_osm_source(out_dir, args.osm_record)
    G = road_graph(args.state, args.district, roads_area, data_dir, buffer_km, args.osm,
                   "_india" if limit["clipped"] else "")
    log(f"Sampling water_after.tif along {G.number_of_edges():,} road edges every ~{SAMPLE_SPACING_M:g} m ...")
    edges = classify_edges(G, out_dir / "water_after.tif", args.min_water_run_m)
    add_district_lengths(edges, district)
    return out_dir, district, analysis, G, edges


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    out_dir, _, _, _, edges = load_and_classify(args)
    write_roads_geojson(edges, out_dir / "roads.geojson")
    print_road_summary(road_summary(edges))
    print(f"Saved {out_dir / 'roads.geojson'}  (radar estimate, not validated)")


if __name__ == "__main__":
    main()
