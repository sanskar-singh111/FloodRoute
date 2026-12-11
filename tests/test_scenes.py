"""Listing Sentinel-1 passes, with Earth Engine mocked (no network, no login)."""

from datetime import datetime, timezone

import pytest
from shapely.geometry import box

from floodroute import scenes
from floodroute.selection import Window

# A district of 1 x 1 degree near Bettiah
DISTRICT = box(84.0, 26.8, 85.0, 27.8)


def ms(text: str) -> int:
    return int(datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp() * 1000)


def feature(index, when, orbit_pass, track, west, south, east, north, ring=False):
    """One feature as returned by fetch_scene_features(...) (FeatureCollection.getInfo())."""
    coords = [[west, south], [east, south], [east, north], [west, north], [west, south]]
    geom = {"type": "LinearRing", "coordinates": coords} if ring else {"type": "Polygon", "coordinates": [coords]}
    return {"type": "Feature", "geometry": geom,
            "properties": {"id": index, "time": ms(when), "pass": orbit_pass, "track": track}}


FC = {"type": "FeatureCollection", "features": [
    # track 19: one slice covering the whole district
    feature("D19_0929", "2026-09-29T00:21:00", "DESCENDING", 19, 83.5, 26.0, 85.5, 28.5),
    # track 158: two slices, each covering half, with the seam at 27.3 N
    feature("A158_0926_b", "2026-09-26T12:31:30", "ASCENDING", 158, 83.0, 27.3, 86.0, 28.5),
    feature("A158_0926_a", "2026-09-26T12:31:05", "ASCENDING", 158, 83.0, 26.0, 86.0, 27.3, ring=True),
    # track 85: only the western 60%
    feature("A85_1003", "2026-10-03T12:40:00", "ASCENDING", 85, 80.0, 26.0, 84.6, 28.5),
]}


def test_parse_features_reads_ids_times_and_footprints():
    rows = scenes.parse_features(FC)
    assert [s.image_id for s, _ in rows] == ["D19_0929", "A158_0926_b", "A158_0926_a", "A85_1003"]
    scene, fp = rows[2]
    assert (scene.orbit_pass, scene.track) == ("ASCENDING", 158)
    assert fp.geom_type == "Polygon" and fp.bounds == (83.0, 26.0, 86.0, 27.3)


def test_group_passes_one_per_date_and_track_sorted_by_time():
    passes = scenes.group_passes(scenes.parse_features(FC), DISTRICT)
    assert [(p.date, p.orbit_pass, p.track, len(p.scenes)) for p in passes] == [
        ("2026-09-26", "ASCENDING", 158, 2),
        ("2026-09-29", "DESCENDING", 19, 1),
        ("2026-10-03", "ASCENDING", 85, 1),
    ]
    # slices sorted by time within a pass
    assert [s.image_id for s in passes[0].scenes] == ["A158_0926_a", "A158_0926_b"]


def test_coverage_is_the_union_of_slices_inside_the_district():
    cov = {p.track: p.coverage for p in scenes.group_passes(scenes.parse_features(FC), DISTRICT)}
    assert cov[19] == pytest.approx(1.0)
    assert cov[158] == pytest.approx(1.0)  # two halves together
    assert cov[85] == pytest.approx(0.6, abs=0.01)


def test_coverage_of_no_footprints_is_zero():
    assert scenes.coverage([], DISTRICT) == 0.0


def test_pass_date_is_the_utc_date():
    late = {"type": "FeatureCollection", "features": [
        feature("x", "2026-09-28T23:59:00", "DESCENDING", 19, 83, 26, 86, 29)]}
    (p,) = scenes.group_passes(scenes.parse_features(late), DISTRICT)
    assert p.date == "2026-09-28"


def test_inclusive_window_includes_the_end_date():
    w = scenes.inclusive_window("2026-09-01", "2026-09-30")
    assert (w.start_str, w.end_str) == ("2026-09-01", "2026-10-01")
    assert scenes.inclusive_window("2026-09-01", "2026-09-01").end_str == "2026-09-02"
    with pytest.raises(ValueError, match="before --start"):
        scenes.inclusive_window("2026-09-30", "2026-09-01")


def test_main_prints_the_table_with_mocked_earth_engine(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(scenes, "connect", lambda state, district: (DISTRICT, "district-ee"))

    def fake_fetch(district_ee, window):
        calls.append((district_ee, window))
        return FC

    monkeypatch.setattr(scenes, "fetch_scene_features", fake_fetch)
    scenes.main(["--state", "Bihar", "--district", "Pashchimi Champaran",
                 "--start", "2026-09-20", "--end", "2026-10-05"])
    out = capsys.readouterr().out
    assert calls == [("district-ee", Window(*(datetime.fromisoformat(d).date()
                                               for d in ("2026-09-20", "2026-10-06"))))]
    lines = out.splitlines()
    assert lines[1].split() == ["Date", "Pass", "Track", "Slices", "District", "covered"]
    assert lines[2].split() == ["2026-09-26", "ASCENDING", "158", "2", "100%"]
    assert lines[3].split() == ["2026-09-29", "DESCENDING", "19", "1", "100%"]
    assert lines[4].split() == ["2026-10-03", "ASCENDING", "85", "1", "60%"]


def test_main_says_when_there_are_no_passes(monkeypatch, capsys):
    monkeypatch.setattr(scenes, "connect", lambda state, district: (DISTRICT, None))
    monkeypatch.setattr(scenes, "fetch_scene_features", lambda d, w: {"features": []})
    scenes.main(["--state", "Bihar", "--district", "X", "--start", "2026-09-01", "--end", "2026-09-02"])
    assert "none found" in capsys.readouterr().out


def test_main_rejects_end_before_start(monkeypatch):
    monkeypatch.setattr(scenes, "connect", lambda *a: pytest.fail("must not reach Earth Engine"))
    with pytest.raises(SystemExit):
        scenes.main(["--state", "Bihar", "--district", "X", "--start", "2026-09-10", "--end", "2026-09-01"])
