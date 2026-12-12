"""Reading roads and places from a local OSM extract (a tiny PBF written here; no network)."""

from pathlib import Path

import osmium
import pytest
from shapely.geometry import box

from floodroute import osm

AREA = box(84.0, 26.0, 84.1, 26.1)


def write_pbf(path):
    """Nodes 1-4 inside AREA, 5-6 outside; ways of several highway types; two place nodes."""
    w = osmium.SimpleWriter(str(path))
    coords = {1: (84.01, 26.01), 2: (84.02, 26.02), 3: (84.03, 26.03), 4: (84.05, 26.05),
              5: (84.20, 26.20), 6: (84.30, 26.30)}
    tags = {4: {"highway": "traffic_signals"}}
    for i, (lon, lat) in coords.items():
        w.add_node(osmium.osm.mutable.Node(id=i, location=(lon, lat), tags=tags.get(i, {})))
    w.add_node(osmium.osm.mutable.Node(id=10, location=(84.04, 26.04),
                                       tags={"place": "village", "name": "Inside"}))
    w.add_node(osmium.osm.mutable.Node(id=11, location=(84.50, 26.50), tags={"place": "town", "name": "Far"}))
    w.add_node(osmium.osm.mutable.Node(id=12, location=(84.06, 26.06), tags={"place": "city", "name": "Big"}))
    ways = [
        (100, [1, 2, 3], {"highway": "residential"}),          # inside: kept
        (101, [3, 4], {"highway": "footway"}),                  # not drivable
        (102, [4, 5, 6], {"highway": "primary"}),               # crosses the edge: kept with all nodes
        (103, [5, 6], {"highway": "secondary"}),                # outside
        (104, [2, 4], {"highway": "service", "access": "private"}),  # private: OSMnx drive drops it
        (105, [1, 4], {"highway": "service", "service": "parking_aisle"}),  # dropped by the drive filter
    ]
    for i, nodes, t in ways:
        w.add_way(osmium.osm.mutable.Way(id=i, nodes=nodes, tags=t))
    w.close()


@pytest.fixture
def pbf(tmp_path):
    path = tmp_path / "tiny.osm.pbf"
    write_pbf(path)
    return path


def test_network_elements_uses_the_osmnx_drive_filter_and_complete_ways(pbf):
    els = osm.network_elements(pbf, AREA, "drive")["elements"]
    ways = {e["id"]: e for e in els if e["type"] == "way"}
    nodes = {e["id"]: e for e in els if e["type"] == "node"}
    assert sorted(ways) == [100, 102]
    assert sorted(nodes) == [1, 2, 3, 4, 5, 6]  # nodes 5 and 6 come with way 102, as Overpass's '>' gives
    assert nodes[4]["tags"] == {"highway": "traffic_signals"} and "tags" not in nodes[1]
    assert nodes[5]["lon"] == pytest.approx(84.2)


def test_graph_from_extract_truncates_to_the_polygon(pbf):
    G = osm.graph_from_extract(pbf, AREA, "drive", simplify=True, retain_all=True)
    assert set(G.nodes) <= {1, 2, 3, 4}  # 5 and 6 are beyond the polygon + 500 m
    assert 4 in G.nodes and 1 in G.nodes


def test_place_nodes_inside_the_polygon_only(pbf):
    nodes, ways = osm.place_nodes(pbf, AREA, ("village", "hamlet", "town"))
    assert [(n["id"], n["name"], n["place"]) for n in nodes] == [(10, "Inside", "village")]
    assert ways == 0


def test_read_poly_with_a_hole_and_two_parts():
    text = "\n".join([
        "none", "1", " 0 0", " 10 0", " 10 10", " 0 10", " 0 0", "END",
        "!1h", " 4 4", " 6 4", " 6 6", " 4 6", " 4 4", "END",
        "2", " 20 0", " 21 0", " 21 1", " 20 0", "END", "END"])
    poly = osm.read_poly(text)
    assert poly.geom_type == "MultiPolygon"
    assert poly.area == pytest.approx(100 - 4 + 0.5)


def test_pick_regions_prefers_one_region_that_contains_the_area():
    zones = {"eastern-zone": box(80, 20, 90, 28), "north-eastern-zone": box(89, 21, 98, 30)}
    assert osm.pick_regions(box(84, 26, 85, 27), zones) == ["eastern-zone"]
    assert osm.pick_regions(box(93, 26, 94, 27), zones) == ["north-eastern-zone"]
    assert osm.pick_regions(box(89.2, 25, 89.8, 26), zones) == ["eastern-zone"]  # inside both: first listed


def test_pick_regions_adds_regions_until_the_area_is_covered():
    regions = {"eastern-zone": box(80, 20, 90, 27.3), "central-zone": box(70, 20, 84, 27),
               "nepal": box(80, 27.2, 89, 31)}
    area = box(83.8, 26.9, 84.9, 27.6)  # crosses into Nepal and a little into the central zone
    assert osm.pick_regions(area, regions) == ["eastern-zone", "nepal"]
    assert osm.pick_regions(box(75, 21, 76, 22), regions) == ["central-zone"]
    assert osm.pick_regions(box(95, 25, 96, 26), regions) is None


def test_pick_regions_accepts_a_small_uncovered_sliver():
    zones = {"eastern-zone": box(80, 20, 90, 27.3)}
    area = box(84, 26.3, 85, 27.302)  # 0.2% of it is north of the zone
    assert osm.pick_regions(area, zones) is None
    assert osm.pick_regions(area, zones, max_uncovered=0.005) == ["eastern-zone"]
    assert osm.pick_regions(box(84, 26.3, 85, 27.4), zones, max_uncovered=0.005) is None  # 10%: too much


def test_network_elements_reads_several_extracts_as_one(tmp_path):
    a, b = tmp_path / "a.osm.pbf", tmp_path / "b.osm.pbf"
    write_pbf(a)
    write_pbf(b)  # the same elements in both files: each kept once
    els = osm.network_elements([a, b], AREA, "drive")["elements"]
    assert sorted(e["id"] for e in els if e["type"] == "way") == [100, 102]
    assert len([e for e in els if e["type"] == "node"]) == 6
    nodes, _ = osm.place_nodes([a, b], AREA, ("village",))
    assert [n["id"] for n in nodes] == [10]


def test_source_record_and_cache_names():
    e = osm.Extract("eastern-zone", Path("data/osm/eastern-zone-latest.osm.pbf"), "2026-12-11T21:21:20Z")
    n = osm.Extract("nepal", Path("data/osm/nepal-latest.osm.pbf"), "2026-12-10T20:00:00Z")
    one, two = osm.OsmSource("geofabrik", (e,)), osm.OsmSource("geofabrik", (e, n))
    assert one.extract_date == "2026-12-11" and one.cache_tag == "_eastern-zone_20261211"
    assert one.record()["extracts"][0]["url"].endswith("/asia/india/eastern-zone/eastern-zone-latest.osm.pbf")
    assert two.extract_date == "2026-12-10"  # the oldest of the extracts
    assert two.cache_tag == "_eastern-zone+nepal_20261210"
    assert two.record()["extracts"][1]["url"] == "https://download.geofabrik.de/asia/nepal-latest.osm.pbf"
    assert osm.OsmSource("overpass").cache_tag == ""  # earlier Overpass caches keep their names
