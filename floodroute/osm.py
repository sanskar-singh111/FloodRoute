"""OpenStreetMap data from a local Geofabrik extract instead of the Overpass API.

The India extracts on download.geofabrik.de are split into six zones. The zone whose
boundary (.poly) contains the analysis area is used; its .osm.pbf is downloaded once
into data/osm/ and checked against Geofabrik's MD5.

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

GEOFABRIK_INDIA = "https://download.geofabrik.de/asia/india"
ZONES = ("central-zone", "eastern-zone", "north-eastern-zone", "northern-zone", "southern-zone", "western-zone")
SOURCES = ("geofabrik", "overpass")
DEFAULT_SOURCE = "geofabrik"


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- source description

@dataclass(frozen=True)
class OsmSource:
    kind: str                    # "geofabrik" or "overpass"
    zone: str | None = None
    pbf: Path | None = None
    timestamp: str | None = None  # osmosis_replication_timestamp of the extract (UTC)

    @property
    def extract_date(self) -> str | None:
        return self.timestamp[:10] if self.timestamp else None

    @property
    def cache_tag(self) -> str:
        """Suffix for cached files; empty for Overpass so earlier caches keep their names."""
        if self.kind == "overpass":
            return ""
        return f"_{self.zone}_{self.extract_date.replace('-', '')}"

    def record(self) -> dict:
        if self.kind == "overpass":
            return {"source": "overpass", "note": "OpenStreetMap via the Overpass API at the time of the run"}
        return {"source": "geofabrik", "extract": f"{GEOFABRIK_INDIA}/{self.zone}/{self.zone}-latest.osm.pbf",
                "zone": self.zone, "file": str(self.pbf), "extract_timestamp_utc": self.timestamp,
                "extract_date": self.extract_date}

    def describe(self) -> str:
        if self.kind == "overpass":
            return "OpenStreetMap via the Overpass API"
        return f"OpenStreetMap, Geofabrik {self.zone} extract of {self.timestamp.replace('T', ' ').rstrip('Z')} UTC"


# ---------------------------------------------------------------- zones (unit tested)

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
            polys[-1] = Polygon(polys[-1].exterior.coords, [*map(lambda r: r.coords, polys[-1].interiors), coords])
        else:
            polys.append(Polygon(coords))
    return polys[0] if len(polys) == 1 else MultiPolygon(polys)


def pick_zone(area, zone_polys: dict) -> str:
    """The zone whose boundary contains the whole area. Exits with an explanation if none does."""
    inside = [z for z, poly in zone_polys.items() if poly.contains(area)]
    if inside:
        return inside[0]
    touching = {z: shapely.intersection(poly, area).area / area.area for z, poly in zone_polys.items()}
    touching = {z: s for z, s in touching.items() if s > 0}
    if not touching:
        sys.exit("This area is outside every Geofabrik India zone. Use --osm-source overpass.")
    shares = ", ".join(f"{z} {s:.0%}" for z, s in sorted(touching.items(), key=lambda kv: -kv[1]))
    sys.exit(f"The district and its buffer cross the border of two Geofabrik India zones ({shares}); one "
             "extract would miss roads. Use --osm-source overpass for this district.")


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


def zone_polygons(osm_dir: Path) -> dict:
    out = {}
    for z in ZONES:
        path = osm_dir / f"{z}.poly"
        if not path.exists():
            _download(f"{GEOFABRIK_INDIA}/{z}/{z}.poly", path)
        out[z] = read_poly(path.read_text())
    return out


def ensure_extract(zone: str, osm_dir: Path) -> Path:
    """data/osm/<zone>-latest.osm.pbf, downloaded once and checked against Geofabrik's MD5."""
    pbf = osm_dir / f"{zone}-latest.osm.pbf"
    if pbf.exists():
        return pbf
    url = f"{GEOFABRIK_INDIA}/{zone}/{zone}-latest.osm.pbf"
    log(f"Downloading the Geofabrik {zone} extract once into {osm_dir}/ (a few hundred MB) ...")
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
    """The OSM source for an analysis area (downloads the Geofabrik extract if needed)."""
    if kind == "overpass":
        return OsmSource("overpass")
    if kind != "geofabrik":
        raise ValueError(f"--osm-source must be one of {SOURCES}, got {kind!r}")
    osm_dir = data_dir / "osm"
    zone = pick_zone(area, zone_polygons(osm_dir))
    pbf = ensure_extract(zone, osm_dir)
    return OsmSource("geofabrik", zone, pbf, extract_timestamp(pbf))


# ---------------------------------------------------------------- reading the extract

def _any_inside(polygon, bounds, lons: np.ndarray, lats: np.ndarray) -> bool:
    w, s, e, n = bounds
    near = (lons >= w) & (lons <= e) & (lats >= s) & (lats <= n)
    return bool(near.any()) and bool(shapely.contains_xy(polygon, lons[near], lats[near]).any())


def network_elements(pbf: Path, polygon, network_type: str = "drive") -> dict:
    """Overpass-like JSON: ways passing OSMnx's `network_type` filter with at least one node inside
    `polygon`, and every node of those ways (with tags), as `way[filter](poly); >;` returns them."""
    import osmium
    from osmnx import _overpass

    shapely.prepare(polygon)
    bounds = polygon.bounds
    ways, node_ids = [], set()
    located = (osmium.FileProcessor(str(pbf), osmium.osm.NODE | osmium.osm.WAY).with_locations()
               .with_filter(osmium.filter.KeyFilter("highway")))
    for w in located:
        if not w.is_way():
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
        ways.append({"type": "way", "id": w.id, "nodes": refs, "tags": tags})
        node_ids.update(refs)

    nodes = []
    for n in osmium.FileProcessor(str(pbf), osmium.osm.NODE).with_filter(osmium.filter.IdFilter(node_ids)):
        node = {"type": "node", "id": n.id, "lat": n.location.lat, "lon": n.location.lon}
        if len(n.tags):
            node["tags"] = dict(n.tags)
        nodes.append(node)
    found = {n["id"] for n in nodes}
    complete = [w for w in ways if all(r in found for r in w["nodes"])]
    if len(complete) < len(ways):
        log(f"  {len(ways) - len(complete)} way(s) dropped: nodes missing from the extract")
    return {"elements": complete + nodes}


def graph_from_extract(pbf: Path, polygon, network_type: str = "drive", simplify: bool = True,
                       retain_all: bool = False, truncate_by_edge: bool = False):
    """osmnx.graph_from_polygon (OSMnx 2.2), step for step, with the elements read from the extract."""
    import networkx as nx
    from osmnx import projection, settings, simplification, stats, truncate
    from osmnx.graph import _create_graph

    poly_proj, crs_utm = projection.project_geometry(polygon)
    poly_buff, _ = projection.project_geometry(poly_proj.buffer(500), crs=crs_utm, to_latlong=True)
    response_jsons = [network_elements(pbf, poly_buff, network_type)]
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


def place_nodes(pbf: Path, polygon, place_types) -> tuple[list[dict], int]:
    """OSM nodes tagged place=<one of place_types> inside `polygon`: [{id, lon, lat, place, name, name:en}],
    and the number of ways with such a tag and a node inside the polygon (not used, only counted)."""
    import osmium

    shapely.prepare(polygon)
    bounds = polygon.bounds
    tag_filter = osmium.filter.TagFilter(*[("place", t) for t in place_types])
    nodes, ways = [], 0
    for o in (osmium.FileProcessor(str(pbf), osmium.osm.NODE | osmium.osm.WAY).with_locations()
              .with_filter(tag_filter)):
        if o.is_node():
            lon, lat = o.location.lon, o.location.lat
            if shapely.contains_xy(polygon, lon, lat):
                nodes.append({"id": o.id, "lon": lon, "lat": lat, "place": o.tags.get("place"),
                              "name": o.tags.get("name"), "name:en": o.tags.get("name:en")})
        else:
            pts = [(n.location.lon, n.location.lat) for n in o.nodes if n.location.valid()]
            if pts and _any_inside(polygon, bounds, *map(np.array, zip(*pts))):
                ways += 1
    return nodes, ways
