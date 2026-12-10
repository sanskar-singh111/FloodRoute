"""Settlement-cell status logic on small hand-made graphs (no network calls)."""

import networkx as nx
import numpy as np
import pytest
from rasterio.transform import from_origin

from floodroute.access import CUT_OFF, LONG_DETOUR, NO_ROAD_ROUTE, REACHABLE, assess, dry_graph, route_all
from floodroute.roads import BLOCKED, NODATA, OPEN, UNKNOWN
from floodroute.settlements import (
    IN_WATER, NO_ROAD_500, SETTLEMENT_STATUSES, USES_UNKNOWN, buildings_by_status, cell_centres,
    classify_cells, cut_off_clusters, settlement_status,
)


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


@pytest.mark.parametrize("water,dist,normal,dry,unknown,want", [
    (1, 10, 1000, 1000, False, IN_WATER),          # water at the centre wins over everything
    (1, 900, None, None, False, IN_WATER),
    (0, 501, 1000, 1000, False, NO_ROAD_500),       # > 500 m from a road node: not routed
    (0, 500, 1000, 1000, False, REACHABLE),         # exactly 500 m is still routed
    (0, 10, None, None, False, NO_ROAD_ROUTE),
    (0, 10, 1000, None, False, CUT_OFF),
    (0, 10, 1000, 1600, True, LONG_DETOUR),         # a long detour stays long_detour even with unknown roads
    (0, 10, 1000, 1000, True, USES_UNKNOWN),
    (NODATA, 10, 1000, 1000, False, REACHABLE),     # no radar data at the centre is not water
])
def test_settlement_status_order(water, dist, normal, dry, unknown, want):
    assert settlement_status(water, dist, normal, dry, unknown) == want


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
    res = classify_cells(ROADS, "B", nodes, dist, water)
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
