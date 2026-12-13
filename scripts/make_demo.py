"""Build demo/<district>/: the files the Streamlit app reads, small enough to commit.

Reads a finished pipeline run for any district (outputs/<district>_<date>/ and the
cached road network in data/) and writes simplified copies. Nothing is recomputed except
the routes to each OSM place, which use the same functions as floodroute.access (no
Earth Engine, no network calls). The app lists every folder in demo/.

    .venv/bin/python scripts/make_demo.py --state Assam --district Golaghat --after-date 2026-08-10 \
        --base-name "Golaghat town" --default-place "Uriamghāt"
    .venv/bin/python scripts/make_demo.py --state Bihar --district "Pashchimi Champaran" \
        --after-date 2026-09-29 --name "West Champaran"

The folder is demo/<name in lower case>/ (name defaults to the district). It must stay
under 25 MB; the script stops if it is larger.

Files written:
    district.geojson      district outline (FAO GAUL 2025), simplified
    water.geojson         surface water polygons, simplified
    new_water.geojson     new water polygons, simplified
    roads.geojson         road edges with status, simplified
    settlements.csv.gz    one row per 100 m settlement cell: centre, buildings, status
    places.geojson        OSM places with status, normal_km and dry_km
    routes.geojson        dry route (and normal route) from the base to each routed place
    run.json, access.json, settlements.json   summaries, copied unchanged
    accuracy.json         the headline scores from eval/results.json
    demo.json             what the app shows about this run: names, dates, base, default place
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import geopandas as gpd
import networkx as nx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from floodroute.access import assess, dry_graph, route_gdf  # noqa: E402
from floodroute.roads import load_and_classify, slug  # noqa: E402

PRECISION = 5  # decimal places of degrees, about 1 m
WATER_TOL = 0.0001  # degrees, about 10 m (half a 20 m mask pixel)
LINE_TOL = 0.00003  # degrees, about 3 m
DISTRICT_TOL = 0.0002
MAX_MB = 25.0
# A large district may not fit MAX_MB at the tolerances above: its display copies are then simplified
# by these factors in turn (the numbers in the app come from the JSON files, not from these shapes).
DISPLAY_SCALES = (1, 1.5, 2, 3)


ROAD_ORDER = {"open": 0, "unknown": 1, "likely_blocked": 2}
ROAD_LABEL = {"open": "open", "unknown": "no radar data", "likely_blocked": "likely blocked"}


def road_tip(r) -> str:
    name = r.name or "Unnamed road"
    tip = f"{name} ({r.highway}), {r.length_m:,} m<br>Status: {ROAD_LABEL[r.status]}"
    if r.water_run_m > 0:
        tip += f", longest stretch under water {r.water_run_m:,} m"
    return tip


def write_geojson(gdf: gpd.GeoDataFrame, path: Path) -> None:
    if path.exists():
        path.unlink()
    gdf.to_file(path, driver="GeoJSON", COORDINATE_PRECISION=PRECISION, RFC7946="YES")
    # GDAL pads every coordinate with spaces; rewrite compactly (one feature per line)
    fc = json.loads(path.read_text())
    lines = [json.dumps(f, separators=(",", ":"), ensure_ascii=False) for f in fc["features"]]
    path.write_text('{"type":"FeatureCollection","features":[\n' + ",\n".join(lines) + "\n]}\n")


def simplified(gdf: gpd.GeoDataFrame, tol: float) -> gpd.GeoDataFrame:
    out = gdf.copy()
    out["geometry"] = out.geometry.simplify(tol, preserve_topology=True)
    return out[~out.geometry.is_empty]


def merge_routes(routes: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """One feature per continuous piece of each route (osm_id, route), instead of one per road edge:
    the same lines, without per-edge properties the app does not read."""
    import shapely

    rows = []
    for (pid, route), g in routes.groupby(["osm_id", "route"], sort=False):
        merged = shapely.line_merge(shapely.MultiLineString(list(g.geometry.explode(index_parts=False))))
        for line in getattr(merged, "geoms", [merged]):
            rows.append({"osm_id": pid, "route": route, "geometry": line})
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=routes.crs)


def build_routes(args, base_node: str, places: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    _, _, _, G, _ = load_and_classify(args)
    by_str = {str(n): n for n in G.nodes}
    base = by_str[base_node]
    routed = places[places["status"] != "skipped_far_from_road"]
    targets = {i: by_str[str(places.at[i, "node"])] for i in routed.index}
    results = assess(G, base, targets)
    D = dry_graph(G)
    parts = []
    for i, r in results.items():
        pid = places.at[i, "osm_id"]
        # Same distances as places.geojson, to 10 m
        assert abs(round(r["normal_m"] / 1000, 2) - places.at[i, "normal_km"]) < 0.011, (pid, r["normal_m"])
        normal_path = nx.shortest_path(G, base, targets[i], weight="length")
        if len(normal_path) > 1:
            parts.append(route_gdf(G, normal_path, "normal").assign(osm_id=pid))
        if r["dry_path"] and len(r["dry_path"]) > 1:
            assert abs(round(r["dry_m"] / 1000, 2) - places.at[i, "dry_km"]) < 0.011, (pid, r["dry_m"])
            parts.append(route_gdf(D, r["dry_path"], "dry").assign(osm_id=pid))
    routes = pd.concat(parts, ignore_index=True)
    routes = gpd.GeoDataFrame(routes, geometry="geometry", crs="EPSG:4326")
    return routes[["osm_id", "route", "seq", "name", "highway", "status", "length_m", "geometry"]]


def base_name(src: Path, access: dict) -> str:
    """The base as the user named it: choice.json (floodroute.run), else the geocoded query, else 'Base'."""
    choice = src / "choice.json"
    if choice.exists():
        return json.loads(choice.read_text())["base"]["name"]
    how = access["base"]["source"]
    if how.startswith("geocoded '"):
        return how.split("'")[1]
    return "Base"


def pick_default_place(places: gpd.GeoDataFrame, sett: dict, name: str | None) -> str | None:
    """osm_id of the place the route picker opens on: the one named, else the place nearest the largest
    cut-off cluster among, in turn, named cut-off places, named long-detour places, any cut-off place."""
    if name:
        hits = places[places["name"] == name]
        if hits.empty:
            sys.exit(f"--default-place {name!r} is not an OSM place in this district")
        return str(hits.iloc[0]["osm_id"])
    top = sett.get("largest_cut_off_cluster")
    if not top:
        return None
    named = ~places["name"].fillna("").str.strip().isin(["", "(unnamed)"])
    for pick in (named & (places["status"] == "cut_off"), named & (places["status"] == "long_detour"),
                 places["status"] == "cut_off"):
        cand = places[pick]
        if not cand.empty:
            d = (cand.geometry.x - top["centre_lon"]) ** 2 + (cand.geometry.y - top["centre_lat"]) ** 2
            return str(cand.loc[d.idxmin(), "osm_id"])
    return None


def accuracy_record(district: str) -> dict:
    ev = json.loads((ROOT / "eval" / "results.json").read_text())["results"]["rule_-22dB"]
    rec = {
        "source": "eval/results.json (floodroute.evaluate on Sen1Floods11 hand-labelled chips)",
        "rule": "single-date water, smoothed VH < -22 dB",
        "test": {k: ev["test"][k] for k in ("iou", "precision", "recall", "f1")},
    }
    if district == "Golaghat":  # the only district with Sen1Floods11 chips scored separately
        rec["golaghat_chips"] = {k: ev["district_overlap"][k] for k in ("iou", "precision", "recall", "f1")}
        rec["golaghat_chips_note"] = "11 Sen1Floods11 chips (Assam, Aug 2016) that touch the district, any split"
    return rec


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Copy one district's results into demo/<name>/ for the app.")
    p.add_argument("--state", required=True, help="As given to floodroute (GAUL1_NAME)")
    p.add_argument("--district", required=True, help="As given to floodroute (GAUL2_NAME)")
    p.add_argument("--after-date", required=True, help="The after image date: outputs/<district>_<date>/")
    p.add_argument("--name", help="Name shown in the app and used for the folder (default: the district)")
    p.add_argument("--base-name", help="What to call the base in the app (default: as given to floodroute.run)")
    p.add_argument("--default-place", help="OSM place the route picker opens on (default: the cut-off "
                                           "place nearest the largest cut-off cluster)")
    p.add_argument("--outdir", default="outputs")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--min-water-run-m", type=float, default=40.0)
    p.add_argument("--demo-dir", default="demo", type=Path)
    args = p.parse_args(argv)

    src = Path(args.outdir) / f"{slug(args.district)}_{args.after_date}"
    if not (src / "settlements.json").exists():
        sys.exit(f"{src}/ has no finished run (settlements.json is missing). Run floodroute.run first.")
    # Rebuild the routes on the same road network as the run (runs before Geofabrik used Overpass)
    args.osm_source = json.loads((src / "run.json").read_text()).get("osm", {}).get("source", "overpass")
    display = args.name or args.district
    dst = args.demo_dir / slug(display).lower()
    dst.mkdir(parents=True, exist_ok=True)

    for f in ("run.json", "access.json", "settlements.json"):
        shutil.copy(src / f, dst / f)
    (dst / "accuracy.json").write_text(json.dumps(accuracy_record(args.district), indent=2) + "\n")

    district = gpd.read_file(Path(args.data_dir) / f"{slug(args.district)}_{slug(args.state)}_gaul2025.geojson")
    write_geojson(simplified(district[["geometry"]], DISTRICT_TOL), dst / "district.geojson")

    water = {}
    for name, out, label in (("water_after", "water", "Surface water"), ("new_water", "new_water", "New water")):
        g = gpd.read_file(src / f"{name}.geojson")
        g["area_ha"] = g["area_ha"].round(1)
        g["tip"] = [f"{label}, {a:,.1f} ha" for a in g["area_ha"]]
        water[out] = g

    roads = gpd.read_file(src / "roads.geojson")
    roads = roads[["name", "highway", "status", "length_m", "water_run_m", "geometry"]].copy()
    for c in ("length_m", "water_run_m"):
        roads[c] = roads[c].round(0).astype(int)
    roads["name"] = roads["name"].fillna("")
    roads["tip"] = [road_tip(r) for r in roads.itertuples()]
    roads = roads[["status", "tip", "geometry"]]  # all the app reads; the rest is in the tip
    # open roads first, so blocked and unknown roads are drawn on top
    roads = roads.iloc[roads["status"].map(ROAD_ORDER).argsort(kind="stable")]

    cells = gpd.read_file(src / "settlements.geojson")
    table = pd.DataFrame({
        "lon": cells.geometry.x.round(PRECISION),
        "lat": cells.geometry.y.round(PRECISION),
        "buildings": cells["buildings"].astype(int),
        "buildings_in_district": cells["buildings_in_district"].astype(int),
        "status": cells["status"],
        "normal_km": cells["normal_km"].round(1),
        "dry_km": cells["dry_km"].round(1),
        "cluster": cells["cut_off_cluster"].astype("Int64"),
        "nearest_place": cells["nearest_place"],
    })
    table.to_csv(dst / "settlements.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})

    places = gpd.read_file(src / "places.geojson")
    keep = ["osm_id", "name", "place", "status", "normal_km", "dry_km", "route_uses_unknown_roads", "geometry"]
    write_geojson(places[keep], dst / "places.geojson")

    base_node = json.loads((src / "access.json").read_text())["base"]["node"]
    routes = build_routes(args, base_node, places)
    routes = merge_routes(routes)

    for scale in DISPLAY_SCALES:
        for out, g in water.items():
            write_geojson(simplified(g, WATER_TOL * scale), dst / f"{out}.geojson")
        write_geojson(simplified(roads, LINE_TOL * scale), dst / "roads.geojson")
        write_geojson(simplified(routes, LINE_TOL * scale), dst / "routes.geojson")
        total = sum(f.stat().st_size for f in dst.iterdir() if f.name != "demo.json")
        if total / 1e6 <= MAX_MB - 0.1:
            break
        if scale != DISPLAY_SCALES[-1]:
            print(f"{total / 1e6:.1f} MB at {scale:g}x the display tolerances; simplifying more")

    run = json.loads((src / "run.json").read_text())
    access = json.loads((src / "access.json").read_text())
    sett = json.loads((src / "settlements.json").read_text())
    choice = json.loads((src / "choice.json").read_text()) if (src / "choice.json").exists() else {}
    west, south, east, north = district.total_bounds
    (dst / "demo.json").write_text(json.dumps({
        "name": display,
        "district": args.district,
        "state": args.state,
        "event_date": choice.get("event_date"),
        "before_date": run["selection"]["before_dates"][0],
        "after_date": run["selection"]["after_dates"][0],
        "pass": run["selection"]["pass"],
        "track": run["selection"]["track"],
        "base_name": args.base_name or base_name(src, access),
        "default_place": pick_default_place(places, sett, args.default_place),
        "bounds": [round(float(v), 4) for v in (west, south, east, north)],
        "display_simplification_m": {"water": round(WATER_TOL * scale * 1e5), "lines": round(LINE_TOL * scale * 1e5)},
    }, indent=2, ensure_ascii=False) + "\n")

    total = 0
    for f in sorted(dst.iterdir()):
        total += f.stat().st_size
        print(f"{f.stat().st_size / 1e6:7.2f} MB  {f}")
    print(f"{total / 1e6:7.2f} MB  total")
    if total / 1e6 > MAX_MB:
        sys.exit(f"{dst}/ is {total / 1e6:.1f} MB, over the {MAX_MB:g} MB limit for a demo folder.")


if __name__ == "__main__":
    main()
