"""Pass/track selection, fed with mocked Earth Engine responses (no network, no login)."""

from datetime import datetime, timezone

import pytest

from floodroute import earth
from floodroute.selection import SelectionError, choose_pass, parse_rows, parse_window

BEFORE = parse_window("2026-07-15", "2026-07-31", "before")
AFTER = parse_window("2026-08-10", "2026-08-11", "after")


def ms(text: str) -> int:
    return int(datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp() * 1000)


def row(index, when, orbit_pass, track):
    """One row as returned by reduceColumns(toList(4), [index, time, pass, track])."""
    return [index, ms(when), orbit_pass, track]


def mock_fetch(before_rows, after_rows):
    """Stand-in for earth.fetch_scene_rows: returns what ee.Dictionary(...).getInfo() returns."""
    calls = []

    def fetch(s1, before, after):
        calls.append((before, after))
        return {"before": before_rows, "after": after_rows}

    fetch.calls = calls
    return fetch


# Two consecutive descending slices on track 4 for each date, plus other passes/tracks
GOLAGHAT_BEFORE = [
    row("S1A_D4_0717_a", "2026-07-17T23:31:10", "DESCENDING", 4),
    row("S1A_D4_0729_a", "2026-07-29T23:31:10", "DESCENDING", 4),
    row("S1A_D4_0729_b", "2026-07-29T23:31:35", "DESCENDING", 4),
    row("S1A_D150_0724", "2026-07-24T23:39:00", "DESCENDING", 150),
    row("S1A_A143_0727", "2026-07-27T11:50:00", "ASCENDING", 143),
]
GOLAGHAT_AFTER = [
    row("S1A_D4_0810_b", "2026-08-10T23:31:35", "DESCENDING", 4),
    row("S1A_D4_0810_a", "2026-08-10T23:31:10", "DESCENDING", 4),
]


def test_golaghat_like_selection():
    fetch = mock_fetch(GOLAGHAT_BEFORE, GOLAGHAT_AFTER)
    sel = earth.select_images(None, BEFORE, AFTER, fetch=fetch)

    assert fetch.calls == [(BEFORE, AFTER)]
    assert sel.orbit_pass == "DESCENDING"
    assert sel.track == 4
    assert sel.after_dates == ["2026-08-10"]
    assert sel.before_dates == ["2026-07-29"]
    # latest before date only: both 29 July slices, not 17 July, not the other track
    assert [s.image_id for s in sel.before_scenes] == ["S1A_D4_0729_a", "S1A_D4_0729_b"]
    # after images sorted by time, track taken from the first one
    assert [s.image_id for s in sel.after_scenes] == ["S1A_D4_0810_a", "S1A_D4_0810_b"]


def test_ascending_when_no_descending_after_image():
    after = [row("A_0810", "2026-08-10T11:50:00", "ASCENDING", 143)]
    sel = earth.select_images(None, BEFORE, AFTER, fetch=mock_fetch(GOLAGHAT_BEFORE, after))
    assert sel.orbit_pass == "ASCENDING"
    assert sel.track == 143
    assert sel.before_dates == ["2026-07-27"]


def test_ascending_when_no_descending_before_image():
    before = [r for r in GOLAGHAT_BEFORE if r[2] == "ASCENDING"]
    after = GOLAGHAT_AFTER + [row("A_0810", "2026-08-10T11:50:00", "ASCENDING", 143)]
    sel = earth.select_images(None, BEFORE, AFTER, fetch=mock_fetch(before, after))
    assert sel.orbit_pass == "ASCENDING"
    assert [s.image_id for s in sel.after_scenes] == ["A_0810"]


def test_track_comes_from_earliest_after_image_even_if_listed_later():
    after = [
        row("D150_late", "2026-08-10T23:39:00", "DESCENDING", 150),
        row("D4_early", "2026-08-10T00:10:00", "DESCENDING", 4),
    ]
    sel = earth.select_images(None, BEFORE, parse_window("2026-08-10", "2026-08-12", "after"),
                              fetch=mock_fetch(GOLAGHAT_BEFORE, after))
    assert sel.track == 4
    assert [s.image_id for s in sel.after_scenes] == ["D4_early"]


def test_after_images_only_from_the_before_track():
    """An after image on the same pass but another relative orbit must not be mosaicked."""
    after = GOLAGHAT_AFTER + [
        row("S1A_D150_0810", "2026-08-10T23:39:00", "DESCENDING", 150),
        row("S1A_A143_0810", "2026-08-10T11:50:00", "ASCENDING", 143),
    ]
    sel = earth.select_images(None, BEFORE, AFTER, fetch=mock_fetch(GOLAGHAT_BEFORE, after))
    assert sel.track == 4
    assert {s.track for s in sel.after_scenes} == {4}
    assert {s.track for s in sel.before_scenes} == {4}
    assert [s.image_id for s in sel.after_scenes] == ["S1A_D4_0810_a", "S1A_D4_0810_b"]


def test_before_window_is_latest_plus_minus_one_day():
    before = [
        row("D4_0728_late", "2026-07-28T23:40:00", "DESCENDING", 4),  # within 1 day of latest
        row("D4_0728_early", "2026-07-28T22:00:00", "DESCENDING", 4),  # more than 1 day before
        row("D4_0729", "2026-07-29T23:31:10", "DESCENDING", 4),
    ]
    sel = earth.select_images(None, BEFORE, AFTER, fetch=mock_fetch(before, GOLAGHAT_AFTER))
    assert [s.image_id for s in sel.before_scenes] == ["D4_0728_late", "D4_0729"]
    assert sel.before_dates == ["2026-07-28", "2026-07-29"]
    assert sel.before_to_ms - sel.before_from_ms == 2 * 86_400_000


def test_no_before_image_on_same_track_is_an_error():
    before = [r for r in GOLAGHAT_BEFORE if r[3] != 4]
    with pytest.raises(SelectionError, match="track 4"):
        earth.select_images(None, BEFORE, AFTER, fetch=mock_fetch(before, GOLAGHAT_AFTER))


def test_no_after_image_is_an_error():
    with pytest.raises(SelectionError, match="after window"):
        earth.select_images(None, BEFORE, AFTER, fetch=mock_fetch(GOLAGHAT_BEFORE, []))


def test_choose_pass_needs_descending_in_both_windows():
    d = parse_rows([row("d", "2026-07-20T00:00:00", "DESCENDING", 4)])
    a = parse_rows([row("a", "2026-07-20T00:00:00", "ASCENDING", 143)])
    assert choose_pass(d, d) == "DESCENDING"
    assert choose_pass(d, a) == "ASCENDING"
    assert choose_pass(a, d) == "ASCENDING"
    assert choose_pass([], []) == "ASCENDING"


def test_closest_district_names():
    names = ["Golaghat", "Jorhat", "Sivasagar", "Karbi Anglong"]
    assert earth.closest_names("Golghat", names)[0] == "Golaghat"
    assert earth.closest_names("golaghat", names)[0] == "Golaghat"
    assert earth.closest_names("Xyz", names) == sorted(names)


# ---------------------------------------------------------------- Week 2.5: buffered analysis area

def test_extend_to_area_adds_slices_on_the_same_track_only():
    from floodroute.selection import extend_to_area, select_scenes

    district = select_scenes(parse_rows(GOLAGHAT_BEFORE), parse_rows(GOLAGHAT_AFTER))
    extra_after = row("S1A_D4_0810_extra", "2026-08-10T23:32:00", "DESCENDING", 4)
    other_track = row("S1A_D150_0810", "2026-08-10T00:01:00", "DESCENDING", 150)  # earlier, other track
    area = extend_to_area(district, parse_rows(GOLAGHAT_BEFORE),
                          parse_rows(GOLAGHAT_AFTER + [extra_after, other_track]))
    assert (area.orbit_pass, area.track) == (district.orbit_pass, district.track)
    assert area.after_dates == district.after_dates
    assert "S1A_D4_0810_extra" in {s.image_id for s in area.after_scenes}
    assert "S1A_D150_0810" not in {s.image_id for s in area.after_scenes}


def test_extend_to_area_stops_if_the_dates_change():
    from floodroute.selection import extend_to_area, select_scenes

    district = select_scenes(parse_rows(GOLAGHAT_BEFORE), parse_rows(GOLAGHAT_AFTER))
    later_before = row("S1A_D4_0730_buffer_only", "2026-07-30T23:31:10", "DESCENDING", 4)
    with pytest.raises(SelectionError, match="different dates"):
        extend_to_area(district, parse_rows(GOLAGHAT_BEFORE + [later_before]), parse_rows(GOLAGHAT_AFTER))
