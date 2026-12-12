"""OpenStreetMap data from local Geofabrik extracts instead of the Overpass API.

The India extracts on download.geofabrik.de are split into six zones. The zone whose
boundary (.poly) contains the road network area (district + buffer, limited to India) is
used; where that area runs into a second zone, the fewest zones that together cover it are
read as one. Each .osm.pbf is downloaded once into data/osm/ and checked against
Geofabrik's MD5. Where the GAUL border of India lies a little beyond Geofabrik's zone
boundary (which follows the OpenStreetMap border), thin slivers are left uncovered: up to
MAX_UNCOVERED of the area is accepted and its size recorded.

The road network is built exactly as osmnx.graph_from_polygon(network_type="drive")
builds it from Overpass: the same 'drive' way filter (OSMnx's own PBF matcher), the
ways with a node inside the polygon buffered by 500 m together with all their nodes
(what Overpass returns for `way[...](poly); >;`), then the same OSMnx steps:
_create_graph, truncate to the buffered polygon, simplify, truncate to the polygon.
Only where the elements come from changes.
"""

from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Polygon

GEOFABRIK = "https://download.geofabrik.de"
GEOFABRIK_INDIA = f"{GEOFABRIK}/asia/india"
ZONES = ("central-zone", "eastern-zone", "north-eastern-zone", "northern-zone", "southern-zone", "western-zone")
SOURCES = ("geofabrik", "overpass")
DEFAULT_SOURCE = "geofabrik"
COVER_TOLERANCE = 1e-6  # share of the area treated as covered (boundary rounding)
MAX_UNCOVERED = 0.005   # share that may stay uncovered: slivers where the GAUL and OSM borders differ


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def region_url(region: str, suffix: str) -> str:
    """URL of a region's file, e.g. ('eastern-zone', '-latest.osm.pbf') or ('nepal', '.poly')."""
    if region in ZONES:
        return f"{GEOFABRIK_INDIA}/{region}/{region}{suffix}"
    return f"{GEOFABRIK}/asia/{region}{suffix}"


# ---------------------------------------------------------------- source description

@dataclass(frozen=True)
class Extract:
    region: str
    pbf: Path
    timestamp: str  # osmosis_replication_timestamp (UTC)


@dataclass(frozen=True)
class OsmSource:
    kind: str                            # "geofabrik" or "overpass"
    extracts: tuple[Extract, ...] = ()
    uncovered_km2: float = 0.0           # part of the area that no extract covers

    @property
    def pbfs(self) -> list[Path]:
        return [e.pbf for e in self.extracts]

    @property
    def regions(self) -> str:
        return "+".join(e.region for e in self.extracts)

    @property
    def timestamp(self) -> str | None:
        """The oldest extract's timestamp: the data are at least this recent."""
        return min(e.timestamp for e in self.extracts) if self.extracts else None

    @property
    def extract_date(self) -> str | None:
        return self.timestamp[:10] if self.timestamp else None

    @property
    def cache_tag(self) -> str:
        """Suffix for cached files; empty for Overpass so earlier caches keep their names."""
        if self.kind == "overpass":
            return ""
        return f"_{self.regions}_{self.extract_date.replace('-', '')}"

    def record(self) -> dict:
        if self.kind == "overpass":
            return {"source": "overpass", "note": "OpenStreetMap via the Overpass API at the time of the run"}
        return {"source": "geofabrik", "zone": self.regions, "extract_date": self.extract_date,
                "extract_timestamp_utc": self.timestamp,
                "extracts": [{"region": e.region, "url": region_url(e.region, "-latest.osm.pbf"),
                              "file": str(e.pbf), "timestamp_utc": e.timestamp} for e in self.extracts],
                "area_not_in_any_extract_km2": round(self.uncovered_km2, 1)}

    def describe(self) -> str:
        if self.kind == "overpass":
            return "OpenStreetMap via the Overpass API"
        return "OpenStreetMap, Geofabrik " + ", ".join(
            f"{e.region} extract of {e.timestamp.replace('T', ' ').rstrip('Z')} UTC" for e in self.extracts)


# ---------------------------------------------------------------- regions (unit tested)

def read_poly(text: str):
    """Shapely (Multi)Polygon from an Osmosis .poly file. Rings starting with '!' are holes."""
    lines = [ln.strip() for ln in text.splitlines()]
    i, rings = 1, []  # line 0 is the name
    while i < len(lines) and lines[i] != "END":
        header = lines[i]
        i += 1
        coords = []
        while lines[i] != "END":
            if lines[i]:
                x, y = lines[i].split()[:2]
                coords.append((float(x), float(y)))
            i += 1
        i += 1
        rings.append((header.startswith("!"), coords))
    polys = []
    for hole, coords in rings:
        if hole:
            polys[-1] = Polygon(polys[-1].exterior.coords, [*(r.coords for r in polys[-1].interiors), coords])
        else:
            polys.append(Polygon(coords))
    return polys[0] if len(polys) == 1 else MultiPolygon(polys)


def pick_regions(area, region_polys: dict, max_uncovered: float = COVER_TOLERANCE) -> list[str] | None:
    """The fewest regions that cover the area: one that contains it if there is one (in the order
    given), else regions added largest-overlap first until the area is covered or no region adds
    anything. None if more than `max_uncovered` of the area is still left."""
    for name, poly in region_polys.items():
        if poly.contains(area):
            return [name]
    left, chosen = area, []
    while left.area > COVER_TOLERANCE * area.area:
        gains = {n: shapely.intersection(p, left).area for n, p in region_polys.items() if n not in chosen}
        best = max(gains, key=gains.get, default=None)
        if best is None or gains[best] == 0:
            break
        chosen.append(best)
        left = shapely.difference(left, region_polys[best])
    if not chosen or left.area > max(max_uncovered, COVER_TOLERANCE) * area.area:
        return None
    return chosen


# ---------------------------------------------------------------- downloads

def _download(url: str, path: Path, tries: int = 3) -> None:
    import requests

    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    for attempt in range(1, tries + 1):
        try:
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length", 0))
                done, shown = 0, -1
                with open(part, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        done += len(chunk)
                        pct = int(100 * done / total) // 10 * 10 if total else 0
                        if total > 10_000_000 and pct != shown:
                            log(f"  {pct}% of {total / 1e6:,.0f} MB")
                            shown = pct
            part.replace(path)
            return
        except requests.exceptions.RequestException as e:
            log(f"  download failed ({type(e).__name__}: {str(e)[:120]}), try {attempt} of {tries}")
            if attempt == tries:
                sys.exit(f"Could not download {url}: {e}\nCheck the connection and run the command again.")


def region_polygons(names, osm_dir: Path) -> dict:
    out = {}
    for name in names:
        path = osm_dir / f"{name}.poly"
        if not path.exists():
            _download(region_url(name, ".poly"), path)
        out[name] = read_poly(path.read_text())
    return out


def ensure_extract(region: str, osm_dir: Path) -> Path:
    """data/osm/<region>-latest.osm.pbf, downloaded once and checked against Geofabrik's MD5."""
    pbf = osm_dir / f"{region}-latest.osm.pbf"
    if pbf.exists():
        return pbf
    url = region_url(region, "-latest.osm.pbf")
    log(f"Downloading the Geofabrik {region} extract once into {osm_dir}/ (a few hundred MB) ...")
    md5_path = pbf.with_name(pbf.name + ".md5")
    _download(url + ".md5", md5_path)
    _download(url, pbf)
    want = md5_path.read_text().split()[0]
    h = hashlib.md5()
    with open(pbf, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    if h.hexdigest() != want:
        pbf.unlink()
        sys.exit(f"The downloaded {pbf.name} does not match Geofabrik's MD5; it was deleted. Run again.")
    return pbf


def extract_timestamp(pbf: Path) -> str:
    import osmium

    header = osmium.io.Reader(str(pbf), osmium.osm.osm_entity_bits.NOTHING).header()
    return header.get("osmosis_replication_timestamp")


def resolve(kind: str, area, data_dir: Path) -> OsmSource:
    """The OSM source for an analysis area (downloads the Geofabrik extracts it needs)."""
    if kind == "overpass":
        return OsmSource("overpass")
    if kind != "geofabrik":
        raise ValueError(f"--osm-source must be one of {SOURCES}, got {kind!r}")
    osm_dir = data_dir / "osm"
    polys = region_polygons(ZONES, osm_dir)
    regions = pick_regions(area, polys, MAX_UNCOVERED)
    if regions is None:
        sys.exit("Geofabrik's India zone extracts do not cover this district and its buffer. "
                 "Use --osm-source overpass.")
    left = area
    for r in regions:
        left = shapely.difference(left, polys[r])
    import geopandas as gpd

    crs = gpd.GeoSeries([area], crs="EPSG:4326").estimate_utm_crs()
    uncovered = float(gpd.GeoSeries([left], crs="EPSG:4326").to_crs(crs).area.iloc[0] / 1e6) if not left.is_empty else 0.0
    if len(regions) > 1:
        log(f"The district and its buffer need {len(regions)} Geofabrik extracts: {', '.join(regions)}")
    if uncovered >= 0.05:
        log(f"  {uncovered:,.1f} km2 of the area is in no India zone extract (where the GAUL and OpenStreetMap "
            "borders differ); roads there, if any, are missing")
    extracts = []
    for r in regions:
        pbf = ensure_extract(r, osm_dir)
        extracts.append(Extract(r, pbf, extract_timestamp(pbf)))
    return OsmSource("geofabrik", tuple(extracts), uncovered)


# ---------------------------------------------------------------- reading the extracts

def _any_inside(polygon, bounds, lons: np.ndarray, lats: np.ndarray) -> bool:
    w, s, e, n = bounds
    near = (lons >= w) & (lons <= e) & (lats >= s) & (lats <= n)
    return bool(near.any()) and bool(shapely.contains_xy(polygon, lons[near], lats[near]).any())


def network_elements(pbfs, polygon, network_type: str = "drive") -> dict:
    """Overpass-like JSON: ways passing OSMnx's `network_type` filter with at least one node inside
    `polygon`, and every node of those ways (with tags), as `way[filter](poly); >;` returns them.
    Several extracts are read as one (an element in two extracts is kept once)."""
    import osmium
    from osmnx import _overpass

    pbfs = [pbfs] if isinstance(pbfs, (str, Path)) else list(pbfs)
    shapely.prepare(polygon)
    bounds = polygon.bounds
    ways, node_ids = {}, set()
    for pbf in pbfs:
        located = (osmium.FileProcessor(str(pbf), osmium.osm.NODE | osmium.osm.WAY).with_locations()
                   .with_filter(osmium.filter.KeyFilter("highway")))
        for w in located:
            if not w.is_way() or w.id in ways:
                continue
            tags = dict(w.tags)
            if not _overpass._network_filter_matches(network_type, tags):
                continue
            refs, lons, lats = [], [], []
            for n in w.nodes:
                refs.append(n.ref)
                if n.location.valid():
                    lons.append(n.location.lon)
                    lats.append(n.location.lat)
            if len(refs) < 2 or not lons or not _any_inside(polygon, bounds, np.array(lons), np.array(lats)):
                continue
            ways[w.id] = {"type": "way", "id": w.id, "nodes": refs, "tags": tags}
            node_ids.update(refs)

    nodes = {}
    for pbf in pbfs:
        for n in osmium.FileProcessor(str(pbf), osmium.osm.NODE).with_filter(osmium.filter.IdFilter(node_ids)):
            if n.id in nodes:
                continue
            node = {"type": "node", "id": n.id, "lat": n.location.lat, "lon": n.location.lon}
            if len(n.tags):
                node["tags"] = dict(n.tags)
            nodes[n.id] = node
    complete = [w for w in ways.values() if all(r in nodes for r in w["nodes"])]
    if len(complete) < len(ways):
        log(f"  {len(ways) - len(complete)} way(s) dropped: nodes missing from the extracts")
    return {"elements": complete + list(nodes.values())}


def graph_from_extract(pbfs, polygon, network_type: str = "drive", simplify: bool = True,
                       retain_all: bool = False, truncate_by_edge: bool = False):
    """osmnx.graph_from_polygon (OSMnx 2.2), step for step, with the elements read from the extracts."""
    import networkx as nx
    from osmnx import projection, settings, simplification, stats, truncate
    from osmnx.graph import _create_graph

    poly_proj, crs_utm = projection.project_geometry(polygon)
    poly_buff, _ = projection.project_geometry(poly_proj.buffer(500), crs=crs_utm, to_latlong=True)
    response_jsons = [network_elements(pbfs, poly_buff, network_type)]
    bidirectional = network_type in settings.bidirectional_network_types
    G_buff = _create_graph(response_jsons, bidirectional)
    G_buff = truncate.truncate_graph_polygon(G_buff, poly_buff, truncate_by_edge=truncate_by_edge)
    if not retain_all:
        G_buff = truncate.largest_component(G_buff, strongly=False)
    if simplify:
        G_buff = simplification.simplify_graph(G_buff)
    G = truncate.truncate_graph_polygon(G_buff, polygon, truncate_by_edge=truncate_by_edge)
    if not retain_all:
        G = truncate.largest_component(G, strongly=False)
    spn = stats.count_streets_per_node(G_buff, nodes=G.nodes)
    nx.set_node_attributes(G, values=spn, name="street_count")
    return G


def place_nodes(pbfs, polygon, place_types) -> tuple[list[dict], int]:
    """OSM nodes tagged place=<one of place_types> inside `polygon`: [{id, lon, lat, place, name, name:en}],
    and the number of ways with such a tag and a node inside the polygon (not used, only counted)."""
    import osmium

    pbfs = [pbfs] if isinstance(pbfs, (str, Path)) else list(pbfs)
    shapely.prepare(polygon)
    bounds = polygon.bounds
    tag_filter = osmium.filter.TagFilter(*[("place", t) for t in place_types])
    nodes, ways = {}, set()
    for pbf in pbfs:
        for o in (osmium.FileProcessor(str(pbf), osmium.osm.NODE | osmium.osm.WAY).with_locations()
                  .with_filter(tag_filter)):
            if o.is_node():
                lon, lat = o.location.lon, o.location.lat
                if o.id not in nodes and shapely.contains_xy(polygon, lon, lat):
                    nodes[o.id] = {"id": o.id, "lon": lon, "lat": lat, "place": o.tags.get("place"),
                                   "name": o.tags.get("name"), "name:en": o.tags.get("name:en")}
            elif o.id not in ways:
                pts = [(n.location.lon, n.location.lat) for n in o.nodes if n.location.valid()]
                if pts and _any_inside(polygon, bounds, *map(np.array, zip(*pts))):
                    ways.add(o.id)
    return sorted(nodes.values(), key=lambda n: n["id"]), len(ways)
