"""Routing status on small hand-made graphs (no network calls)."""

import networkx as nx
import numpy as np
import pytest

from floodroute.access import (
    CUT_OFF, LONG_DETOUR, NO_ROAD_ROUTE, REACHABLE, assess, dry_graph, explain, place_status,
)
from floodroute.roads import (
    BLOCKED, NODATA, OPEN, UNKNOWN, classify_samples, highway_class, min_run_samples, sample_count,
)


def graph(edges):
    """edges: (u, v, length_m, status)."""
    G = nx.MultiGraph()
    for u, v, length, status in edges:
        G.add_edge(u, v, length=length, status=status)
    return G


#        1 km      1 km
#  B ------- a ---------- C          a-C is blocked; detour a-d-C is 3 km
#             \__ d ____/
#  B ------- e ===== F               e-F is the only road to F, and it is blocked
#  B --- g ~~~~ H                    g-H is unknown (no radar data)
#  J --- K                           separate fragment
ROADS = graph([
    ("B", "a", 1000, OPEN),
    ("a", "C", 1000, BLOCKED),
    ("a", "d", 1500, OPEN),
    ("d", "C", 1500, OPEN),
    ("B", "e", 1000, OPEN),
    ("e", "F", 500, BLOCKED),
    ("B", "g", 400, OPEN),
    ("g", "H", 600, UNKNOWN),
    ("J", "K", 100, OPEN),
])


def test_long_detour():
    r = assess(ROADS, "B", {"C": "C"})["C"]
    assert r["normal_m"] == 2000
    assert r["dry_m"] == 4000  # 4 km > 1.5 x 2 km
    assert r["status"] == LONG_DETOUR
    assert r["dry_path"] == ["B", "a", "d", "C"]
    assert not r["route_uses_unknown_roads"]


def test_short_detour_is_reachable():
    G = ROADS.copy()
    G["a"]["d"][0]["length"] = 400
    G["d"]["C"][0]["length"] = 500  # the dry way round is now 1.9 km, the shortest route anyway
    r = assess(G, "B", {"C": "C"})["C"]
    assert r["status"] == REACHABLE


def test_cut_off_and_explanation():
    r = assess(ROADS, "B", {"F": "F"})["F"]
    assert r["status"] == CUT_OFF
    assert r["normal_m"] == 1500 and r["dry_m"] is None and r["dry_path"] is None
    ex = explain(ROADS, "B", "F")
    assert [(u, v) for u, v, *_ in ex["blocked_on_normal_route"]] == [("e", "F")]
    assert ex["island_nodes"] == {"F"}
    assert {frozenset((u, v)) for u, v, *_ in ex["cut_edges"]} == {frozenset(("e", "F"))}


def test_unknown_roads_are_kept_but_flagged():
    r = assess(ROADS, "B", {"H": "H", "C": "C"})
    assert r["H"]["status"] == REACHABLE
    assert r["H"]["dry_m"] == 1000
    assert r["H"]["route_uses_unknown_roads"] is True
    assert r["C"]["route_uses_unknown_roads"] is False


def test_parallel_edges_use_the_shorter_one_for_flags():
    G = graph([("B", "x", 100, UNKNOWN), ("B", "x", 300, OPEN)])
    assert assess(G, "B", {"x": "x"})["x"]["route_uses_unknown_roads"] is True
    G = graph([("B", "x", 300, UNKNOWN), ("B", "x", 100, OPEN)])
    assert assess(G, "B", {"x": "x"})["x"]["route_uses_unknown_roads"] is False


def test_base_is_not_cut_off_from_itself():
    G = graph([("B", "a", 100, BLOCKED)])  # even when every road at the base is blocked
    r = assess(G, "B", {"self": "B"})["self"]
    assert r["status"] == REACHABLE and r["normal_m"] == 0 and r["dry_m"] == 0


def test_separate_fragment_has_no_road_route():
    assert assess(ROADS, "B", {"K": "K"})["K"]["status"] == NO_ROAD_ROUTE


def test_dry_graph_keeps_nodes_and_unknown_edges():
    D = dry_graph(ROADS)
    assert set(D.nodes) == set(ROADS.nodes)
    assert D.number_of_edges() == ROADS.number_of_edges() - 2
    assert D.has_edge("g", "H")


@pytest.mark.parametrize("normal,dry,want", [
    (1000, 1500, REACHABLE), (1000, 1501, LONG_DETOUR), (1000, None, CUT_OFF), (None, None, NO_ROAD_ROUTE),
])
def test_place_status_thresholds(normal, dry, want):
    assert place_status(normal, dry) == want


# ---------------------------------------------------------------- edge sampling rules

def test_sample_count_is_about_every_10_m():
    assert sample_count(100) == 11
    assert sample_count(3) == 2
    assert sample_count(95) == 11


def test_classify_samples_40_m_rule():
    w = lambda *v: np.array(v, dtype=np.uint8)  # noqa: E731
    assert min_run_samples() == 4  # 40 m / 10 m
    assert classify_samples(w(0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0))[0] == BLOCKED  # 4 in a row
    assert classify_samples(w(0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0))[0] == OPEN  # runs of 3 and 2
    assert classify_samples(w(0, 0, 0, 0, 0, NODATA, 0, 0, 0, 0, 0))[0] == UNKNOWN
    # blocked wins over unknown (rules are applied in this order)
    assert classify_samples(w(1, 1, 1, 1, NODATA, 0, 0, 0, 0, 0, 0))[0] == BLOCKED
    # three water samples in a row on a longer edge are not enough
    assert classify_samples(w(0, 1, 1, 1, 0, 0))[0] == OPEN
    assert classify_samples(w(1, 1, 1, NODATA))[0] == UNKNOWN


def test_short_edge_entirely_under_water_is_blocked():
    """A 20 m edge has only 3 samples; if all are water it is blocked despite being < 40 m."""
    w = lambda *v: np.array(v, dtype=np.uint8)  # noqa: E731
    assert sample_count(20) == 3
    assert classify_samples(w(1, 1, 1))[0] == BLOCKED
    assert classify_samples(w(1, 1))[0] == BLOCKED  # a few metres long
    assert classify_samples(w(1, 1, 0))[0] == OPEN  # not all water


def test_classify_samples_20_m_sensitivity():
    w = lambda *v: np.array(v, dtype=np.uint8)  # noqa: E731
    assert min_run_samples(20) == 2
    assert classify_samples(w(0, 1, 1, 0), min_run_m=20)[0] == BLOCKED
    assert classify_samples(w(0, 1, 0, 1), min_run_m=20)[0] == OPEN


def test_highway_class_picks_the_most_important():
    assert highway_class("primary") == "primary"
    assert highway_class(["residential", "secondary"]) == "secondary"
    assert highway_class("['tertiary', 'trunk']") == "trunk"
