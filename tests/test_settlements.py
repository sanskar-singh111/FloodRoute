"""Settlement-cell status logic on small hand-made graphs (no network calls)."""

import geopandas as gpd
import networkx as nx
import numpy as np
import pytest
from rasterio.transform import from_origin
from shapely.geometry import LineString, Point

from floodroute.access import CUT_OFF, LONG_DETOUR, NO_ROAD_ROUTE, REACHABLE, Snapper, assess, dry_graph, route_all
from floodroute.roads import BLOCKED, NODATA, OPEN, UNKNOWN
from floodroute.settlements import (
    IN_WATER, NO_ROAD_500, ON_BLOCKED, SETTLEMENT_STATUSES, USES_UNKNOWN, Attachment, Sides, attach_cells,
    attachment_sides, blocking_runs, buildings_by_status, cell_centres, classify_cells, cut_off_clusters,
    settlement_status,
)

MIN_RUN = 4  # 40 m at 10 m sample spacing
BOTH = Sides(True, True, False, False)


def at_node(node, dist_m):
    """A cell attached exactly at a road node (as the earlier nearest-node rule did)."""
    return Attachment(node, node, 0.0, 0.0, dist_m, BOTH)


def samples(n, water=(), nodata=()):
    """n evenly spaced edge samples (0 dry), with water / no-data at the given index ranges."""
    v = np.zeros(n, dtype="uint8")
    for a, b in water:
        v[a:b] = 1
    for a, b in nodata:
        v[a:b] = NODATA
    return v


def graph(edges):
    G = nx.MultiGraph()
    for u, v, length, status in edges:
        G.add_edge(u, v, length=length, status=status)
    return G


# Same layout as test_access.py, plus a two-node island (F, F2) behind one blocked road
#  B - a = C (blocked), detour a - d - C (3 km)
#  B - e = F (blocked) - F2
#  B - g ~ H (unknown)
#  J - K separate fragment
ROADS = graph([
    ("B", "a", 1000, OPEN),
    ("a", "C", 1000, BLOCKED),
    ("a", "d", 1500, OPEN),
    ("d", "C", 1500, OPEN),
    ("B", "e", 1000, OPEN),
    ("e", "F", 500, BLOCKED),
    ("F", "F2", 300, OPEN),
    ("B", "g", 400, OPEN),
    ("g", "H", 600, UNKNOWN),
    ("J", "K", 100, OPEN),
])


@pytest.mark.parametrize("water,dist,normal,dry,unknown,known,want", [
    (1, 10, 1000, 1000, False, True, IN_WATER),          # water at the centre wins over everything
    (1, 900, None, None, False, False, IN_WATER),
    (0, 501, 1000, 1000, False, True, NO_ROAD_500),       # > 500 m from any road: not routed
    (0, 501, 1000, None, False, False, NO_ROAD_500),
    (0, 500, 1000, 1000, False, True, REACHABLE),         # exactly 500 m is still routed
    (0, 10, 1000, None, False, False, ON_BLOCKED),        # side of the water cannot be told
    (0, 10, None, None, False, True, NO_ROAD_ROUTE),
    (0, 10, 1000, None, False, True, CUT_OFF),
    (0, 10, 1000, 1600, True, True, LONG_DETOUR),         # a long detour stays long_detour even with unknown roads
    (0, 10, 1000, 1000, True, True, USES_UNKNOWN),
    (NODATA, 10, 1000, 1000, False, True, REACHABLE),     # no radar data at the centre is not water
])
def test_settlement_status_order(water, dist, normal, dry, unknown, known, want):
    assert settlement_status(water, dist, normal, dry, unknown, known) == want


def test_route_all_matches_assess():
    r = route_all(ROADS, "B")
    per_place = assess(ROADS, "B", {n: n for n in ROADS.nodes})
    for n, a in per_place.items():
        assert r["normal"].get(n) == a["normal_m"]
        assert r["dry"].get(n) == a["dry_m"]
        if a["dry_m"] is not None:
            assert r["uses_unknown"][n] == a["route_uses_unknown_roads"], n


def test_route_all_flags_routes_beyond_an_unknown_road():
    G = ROADS.copy()
    G.add_edge("H", "H2", length=200, status=OPEN)  # open road behind the unknown one
    r = route_all(G, "B")
    assert r["uses_unknown"]["H2"] is True
    assert r["uses_unknown"]["C"] is False


def test_classify_cells_and_counts_add_up():
    nodes = ["a", "C", "F", "F2", "H", "K", "a", "a"]
    dist = [10, 20, 30, 40, 50, 60, 700, 10]
    water = [0, 0, 0, 0, 0, 0, 0, 1]
    buildings = np.array([5, 7, 11, 13, 17, 19, 23, 29])
    res = classify_cells(ROADS, "B", [at_node(n, d) for n, d in zip(nodes, dist)], water)
    assert list(res["status"]) == [REACHABLE, LONG_DETOUR, CUT_OFF, CUT_OFF, USES_UNKNOWN,
                                   NO_ROAD_ROUTE, NO_ROAD_500, IN_WATER]
    assert res["normal_m"][1] == 2000 and res["dry_m"][1] == 4000
    assert np.isnan(res["dry_m"][2]) and res["normal_m"][2] == 1500
    assert np.isnan(res["normal_m"][6])  # not routed
    counts = buildings_by_status(res["status"], buildings)
    assert set(counts) == set(SETTLEMENT_STATUSES)
    assert sum(counts.values()) == buildings.sum()
    assert counts[CUT_OFF] == 24 and counts[IN_WATER] == 29 and counts[NO_ROAD_500] == 23


def test_buildings_outside_the_district_are_not_counted():
    status = np.array([CUT_OFF, CUT_OFF, REACHABLE], dtype=object)
    in_district = np.array([4, 0, 3])  # the second cell's buildings are all across the line
    counts = buildings_by_status(status, in_district)
    assert counts[CUT_OFF] == 4 and counts[REACHABLE] == 3
    assert sum(counts.values()) == 7


def test_cut_off_cells_cluster_by_dry_island():
    nodes = ["F", "F2", "F", "C"]
    status = np.array([CUT_OFF, CUT_OFF, CUT_OFF, LONG_DETOUR], dtype=object)
    weights = np.array([3, 4, 5, 100])
    clusters = cut_off_clusters(ROADS, dry_graph(ROADS), status, nodes, weights)
    assert len(clusters) == 1
    c = clusters[0]
    assert c["island"] == {"F", "F2"}
    assert sorted(c["cells"]) == [0, 1, 2] and c["weight"] == 12
    assert {frozenset((u, v)) for u, v, *_ in c["cut_edges"]} == {frozenset(("e", "F"))}


def test_two_islands_are_ranked_by_buildings():
    G = ROADS.copy()
    G.add_edge("B", "q", length=100, status=OPEN)
    G.add_edge("q", "Q", length=100, status=BLOCKED)
    nodes = ["F", "Q"]
    status = np.array([CUT_OFF, CUT_OFF], dtype=object)
    clusters = cut_off_clusters(G, dry_graph(G), status, nodes, np.array([2, 9]))
    assert [c["island"] for c in clusters] == [{"Q"}, {"F", "F2"}]


def test_cell_centres_only_cells_with_buildings():
    counts = np.zeros((2, 3, 4), dtype="uint16")
    counts[0, 0, 0] = 2
    counts[0, 2, 3] = 1
    transform = from_origin(500000, 2930000, 100, 100)  # UTM 46N metres
    rows, cols, pts = cell_centres(counts, transform, "EPSG:32646")
    assert rows.tolist() == [0, 2] and cols.tolist() == [0, 3]
    back = pts.to_crs("EPSG:32646")
    assert back.x.round(6).tolist() == [500050, 500350]
    assert back.y.round(6).tolist() == [2929950, 2929750]


# ---------------------------------------------------------------- attaching cells to road edges
# Edge a - C (1,000 m, likely_blocked) has 101 samples, 10 m apart, from a (sample 0) to C (sample 100).
# The water is at samples 30-40 (110 m), so a is on one side of it and C on the other.
AC = samples(101, water=[(30, 41)])


def on_ac(pos):
    return Attachment("a", "C", pos * 10.0, (100 - pos) * 10.0, 40.0, attachment_sides(AC, pos, MIN_RUN))


def test_blocking_runs_follow_the_40_m_rule():
    assert blocking_runs(samples(20, water=[(3, 6)]), MIN_RUN) == []            # 30 m: does not block
    assert blocking_runs(samples(20, water=[(3, 7), (10, 12)]), MIN_RUN) == [(3, 7)]
    assert blocking_runs(samples(3, water=[(0, 3)]), MIN_RUN) == [(0, 3)]       # short edge, all water


def test_point_on_an_open_edge_uses_either_end_plus_the_distance_along_it():
    # Edge d - C (1,500 m, open), attached 200 m from d. Normal: via d 2,500 + 200 or via C 2,000 + 1,300.
    att = Attachment("d", "C", 200.0, 1300.0, 35.0, attachment_sides(samples(151), 20, MIN_RUN))
    assert att.sides == BOTH
    res = classify_cells(ROADS, "B", [att], [0])
    assert res["status"][0] == REACHABLE
    assert res["normal_m"][0] == 2700 and res["dry_m"][0] == 2700
    # Attached 1,400 m from d: the normal route comes in from C (2,000 + 100); the dry route can only
    # come in from d (2,500 + 1,400), because C is reached only by the detour (4,000 + 100).
    att = Attachment("d", "C", 1400.0, 100.0, 35.0, BOTH)
    res = classify_cells(ROADS, "B", [att], [0])
    assert res["normal_m"][0] == 2100 and res["dry_m"][0] == 3900
    assert res["status"][0] == LONG_DETOUR


def test_point_on_the_dry_side_of_a_blocked_edge():
    att = on_ac(10)  # 100 m from a; the water starts 300 m from a
    assert att.sides == Sides(start_ok=True, end_ok=False, start_unknown=False, end_unknown=False)
    res = classify_cells(ROADS, "B", [att], [0])
    assert res["status"][0] == REACHABLE
    assert res["normal_m"][0] == 1100 and res["dry_m"][0] == 1100  # B - a 1,000 + 100 along the edge
    assert res["group_node"][0] == "a"


def test_point_beyond_the_water_on_a_blocked_edge():
    att = on_ac(80)  # 800 m from a, 200 m from C: the water is between it and a
    assert att.sides == Sides(start_ok=False, end_ok=True, start_unknown=False, end_unknown=False)
    res = classify_cells(ROADS, "B", [att], [0])
    # Normal: via a, 1,000 + 800. Dry: a is across the water, so only via C (detour 4,000) + 200.
    assert res["normal_m"][0] == 1800 and res["dry_m"][0] == 4200
    assert res["status"][0] == LONG_DETOUR
    assert res["group_node"][0] == "C"


def test_point_in_the_water_on_a_blocked_edge_is_on_blocked_road():
    for pos in (30, 35, 40, 29.6, 40.4):  # the nearest sample is a water sample of the blocking run
        att = on_ac(pos)
        assert att.sides is None, pos
        res = classify_cells(ROADS, "B", [att], [0])
        assert res["status"][0] == ON_BLOCKED
        assert np.isnan(res["dry_m"][0]) and res["normal_m"][0] > 0
    assert on_ac(29.4).sides.start_ok and on_ac(40.6).sides.end_ok  # nearest sample dry: side is known


def test_point_between_two_water_runs_is_cut_off():
    vals = samples(101, water=[(10, 20), (60, 70)])
    att = Attachment("a", "C", 400.0, 600.0, 20.0, attachment_sides(vals, 40, MIN_RUN))
    assert att.sides == Sides(False, False, False, False)
    res = classify_cells(ROADS, "B", [att], [0])
    assert res["status"][0] == CUT_OFF and res["group_node"][0] is None
    clusters = cut_off_clusters(ROADS, dry_graph(ROADS), res["status"], res["group_node"], np.array([6]),
                                [("a", "C", 0)])
    assert len(clusters) == 1 and clusters[0]["weight"] == 6
    assert [(u, v) for u, v, *_ in clusters[0]["cut_edges"]] == [("a", "C")]


def test_short_water_on_a_blocked_edge_does_not_block_and_no_data_on_the_way_is_flagged():
    # A 20 m puddle next to the point does not block; no-data between the point and a is flagged.
    vals = samples(101, water=[(30, 41), (8, 10)], nodata=[(2, 3)])
    sides = attachment_sides(vals, 9, MIN_RUN)
    assert sides == Sides(start_ok=True, end_ok=False, start_unknown=True, end_unknown=False)
    res = classify_cells(ROADS, "B", [Attachment("a", "C", 90.0, 910.0, 10.0, sides)], [0])
    assert res["status"][0] == USES_UNKNOWN


def test_cell_beyond_500_m_from_any_road_is_not_routed():
    att = Attachment("a", "C", 0.0, 1000.0, 501.0, attachment_sides(AC, 0, MIN_RUN))
    res = classify_cells(ROADS, "B", [att], [0])
    assert res["status"][0] == NO_ROAD_500 and np.isnan(res["normal_m"][0])


def test_attach_cells_finds_the_dry_side_when_the_geometry_runs_backwards():
    # One 1 km east-west edge u - v whose geometry is stored from v to u (OSMnx does this).
    # The water is at the v end. A cell 50 m north of a point 200 m from u is on u's (dry) side.
    G = nx.MultiGraph()
    G.add_node("u", x=94.0, y=26.0)
    G.add_node("v", x=94.01, y=26.0)
    geom = LineString([(94.01, 26.0), (94.0, 26.0)])
    vals = samples(101, water=[(0, 12)])  # sample 0 is at the geometry's first point, i.e. v
    G.add_edge("u", "v", key=0, length=1000.0, status=BLOCKED, geometry=geom, sample_values=vals)
    edges = gpd.GeoDataFrame({"u": ["u"], "v": ["v"], "key": [0]}, geometry=[geom], crs="EPSG:4326")
    snap = Snapper(G, edges)
    cell = gpd.GeoSeries([Point(94.002, 26.00045)], crs="EPSG:4326")
    (att,), info = attach_cells(G, edges, snap, snap.project(cell), MIN_RUN)
    assert (att.start, att.end) == ("v", "u")
    assert att.to_end_m == pytest.approx(200, abs=2) and att.to_start_m == pytest.approx(800, abs=2)
    assert att.dist_m == pytest.approx(50, abs=1)
    assert att.sides == Sides(start_ok=False, end_ok=True, start_unknown=False, end_unknown=False)
    assert info["edge_key"] == [("u", "v", 0)]
