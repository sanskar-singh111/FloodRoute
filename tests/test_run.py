"""Choosing the before and after passes for floodroute.run (no network, no login)."""

import json
from datetime import date, datetime, timezone
from pathlib import Path

import pytest
from shapely.geometry import box

from floodroute import run
from floodroute.scenes import Pass
from floodroute.selection import Scene

EVENT = date(2026, 9, 28)
DEMO = Path(__file__).resolve().parents[1] / "demo" / "golaghat"


def mk(day: str, orbit_pass: str, track: int, coverage: float = 1.0, slices: int = 1) -> Pass:
    hour = "00:21" if orbit_pass == "DESCENDING" else "12:31"
    t0 = int(datetime.fromisoformat(f"{day}T{hour}:00").replace(tzinfo=timezone.utc).timestamp() * 1000)
    scenes = tuple(Scene(f"{orbit_pass[0]}{track}_{day}_{i}", t0 + 25_000 * i, orbit_pass, track)
                   for i in range(slices))
    return Pass(day, orbit_pass, track, scenes, coverage)


# What floodroute.scenes listed over Pashchimi Champaran, Aug to Oct 2026
CHAMPARAN = [
    mk("2026-09-02", "ASCENDING", 158, 1.0, 2), mk("2026-09-05", "DESCENDING", 19),
    mk("2026-09-09", "ASCENDING", 85, 0.59), mk("2026-09-14", "ASCENDING", 158, 1.0, 2),
    mk("2026-09-17", "DESCENDING", 19), mk("2026-09-21", "ASCENDING", 85, 0.59),
    mk("2026-09-26", "ASCENDING", 158, 1.0, 2), mk("2026-09-29", "DESCENDING", 19),
    mk("2026-10-03", "ASCENDING", 85, 0.59), mk("2026-10-08", "ASCENDING", 158, 1.0, 2),
]


# ---------------------------------------------------------------- after

def test_champaran_choice():
    c = run.choose(CHAMPARAN, EVENT)
    assert (c.after.date, c.after.orbit_pass, c.after.track) == ("2026-09-29", "DESCENDING", 19)
    assert (c.before.date, c.before.track) == ("2026-09-17", 19)
    assert "1 day(s) later" in c.after_reason and "100%" in c.after_reason
    assert "11 days before" in c.before_reason
    assert c.warnings == ()
    run.check_flood_rule(c, CHAMPARAN)  # floodroute.flood picks the same pass


def test_after_skips_passes_covering_under_80_percent():
    passes = [mk("2026-09-29", "ASCENDING", 85, 0.79), mk("2026-10-01", "DESCENDING", 19, 0.80),
              mk("2026-09-19", "DESCENDING", 19)]
    after, reason = run.choose_after(passes, EVENT)
    assert after.date == "2026-10-01"
    assert "earlier passes cover less: 2026-09-29 ascending track 85 79%" in reason


def test_after_must_be_after_the_event_date_not_on_it():
    passes = [mk("2026-09-28", "DESCENDING", 19), mk("2026-09-30", "ASCENDING", 158)]
    assert run.choose_after(passes, EVENT)[0].date == "2026-09-30"


def test_after_is_the_first_by_time_on_the_same_day():
    passes = [mk("2026-09-29", "ASCENDING", 158), mk("2026-09-29", "DESCENDING", 19)]
    assert run.choose_after(passes, EVENT)[0].orbit_pass == "DESCENDING"  # 00:21 before 12:31 UTC


def test_after_days_limits_the_search():
    passes = [mk("2026-10-09", "DESCENDING", 19)]
    with pytest.raises(run.NoChoice):
        run.choose_after(passes, EVENT, after_days=10)
    assert run.choose_after(passes, EVENT, after_days=11)[0].date == "2026-10-09"


def test_no_after_pass_explains_what_was_found():
    passes = [mk("2026-09-30", "ASCENDING", 85, 0.59), mk("2026-09-20", "DESCENDING", 19)]
    with pytest.raises(run.NoChoice) as e:
        run.choose_after(passes, EVENT)
    msg = str(e.value)
    assert "No Sentinel-1 pass from 2026-09-29 to 2026-10-08 covers at least 80%" in msg
    assert "2026-09-30 ascending track 85: 59%" in msg
    assert "2026-09-20" not in msg  # before the event: not listed as an after candidate


def test_no_passes_at_all():
    with pytest.raises(run.NoChoice, match=r"\(none\)"):
        run.choose([], EVENT)


# ---------------------------------------------------------------- before

def test_before_is_on_the_same_track_even_if_another_track_is_later():
    passes = [mk("2026-09-29", "DESCENDING", 19), mk("2026-09-17", "DESCENDING", 19),
              mk("2026-09-24", "ASCENDING", 158), mk("2026-09-22", "DESCENDING", 92)]
    assert run.choose(passes, EVENT).before.date == "2026-09-17"


def test_before_must_be_at_least_three_days_before_the_event():
    after = mk("2026-09-29", "DESCENDING", 19)
    for day, ok in (("2026-09-26", False), ("2026-09-25", True)):
        passes = [after, mk(day, "DESCENDING", 19), mk("2026-09-05", "DESCENDING", 19)]
        got = run.choose_before(passes, after, EVENT)[0].date
        assert got == (day if ok else "2026-09-05")


def test_before_is_the_latest_qualifying_pass():
    after = mk("2026-09-29", "DESCENDING", 19)
    passes = [mk(d, "DESCENDING", 19) for d in ("2026-09-05", "2026-09-17", "2026-08-30")] + [after]
    assert run.choose_before(passes, after, EVENT)[0].date == "2026-09-17"


def test_before_days_limits_the_search_and_explains():
    after = mk("2026-09-29", "DESCENDING", 19)
    old = mk("2026-08-28", "DESCENDING", 19)  # 31 days before
    too_close = mk("2026-09-27", "DESCENDING", 19)
    with pytest.raises(run.NoChoice) as e:
        run.choose_before([old, too_close, after], after, EVENT, before_days=30)
    msg = str(e.value)
    assert "from 2026-08-29 to 2026-09-25" in msg
    assert "2026-08-28 descending track 19" in msg and "2026-09-27 descending track 19" in msg
    assert run.choose_before([old, after], after, EVENT, before_days=31)[0].date == "2026-08-28"


def test_before_pass_with_low_coverage_gives_a_warning():
    passes = [mk("2026-09-29", "DESCENDING", 19), mk("2026-09-17", "DESCENDING", 19, 0.4)]
    c = run.choose(passes, EVENT)
    assert c.before.date == "2026-09-17"
    assert len(c.warnings) == 1 and "40%" in c.warnings[0]


# ---------------------------------------------------------------- handing over to floodroute.flood

def test_flood_windows_are_one_day_each():
    before, after = run.flood_windows(run.choose(CHAMPARAN, EVENT))
    assert (before.start_str, before.end_str) == ("2026-09-17", "2026-09-18")
    assert (after.start_str, after.end_str) == ("2026-09-29", "2026-09-30")


def test_check_flood_rule_stops_when_flood_would_pick_another_pass():
    # The chosen pair is ascending track 158, but both days also have a descending pass:
    # floodroute.flood prefers DESCENDING, so it would map something else.
    passes = [mk("2026-09-29", "ASCENDING", 158), mk("2026-09-29", "DESCENDING", 19, 0.5),
              mk("2026-09-17", "ASCENDING", 158), mk("2026-09-17", "DESCENDING", 19)]
    c = run.choose(passes, EVENT)
    assert (c.after.track, c.before.date) == (158, "2026-09-17")
    with pytest.raises(run.NoChoice, match="would map descending track 19"):
        run.check_flood_rule(c, passes)


def test_existing_flood_run_is_reused_only_for_the_same_dates(tmp_path):
    c = run.choose(CHAMPARAN, EVENT)
    rec = {"selection": {"pass": "DESCENDING", "track": 19, "before_dates": ["2026-09-17"],
                         "after_dates": ["2026-09-29"]},
           "settings": {"analysis_buffer_km": 5.0}, "seam_fill": {"max_gap_m": 100.0}}
    (tmp_path / "run.json").write_text(json.dumps(rec))
    assert run.existing_flood_run(tmp_path, c) == rec
    rec["selection"]["before_dates"] = ["2026-09-05"]
    (tmp_path / "run.json").write_text(json.dumps(rec))
    assert run.existing_flood_run(tmp_path, c) is None
    assert run.existing_flood_run(tmp_path / "missing", c) is None


# ---------------------------------------------------------------- base

AREA = box(83.8, 26.6, 84.8, 27.6)


def test_base_given_as_lat_lon():
    lat, lon, how = run.resolve_base("26.80, 84.50", AREA, Path("."), geocoder=lambda *a: pytest.fail("no geocoding"))
    assert (lat, lon, how) == (26.8, 84.5, "given as LAT,LON")


def test_base_geocoded_from_a_name():
    lat, lon, how = run.resolve_base("Bettiah, Bihar", AREA, Path("."), geocoder=lambda q, d: (26.80, 84.50))
    assert (lat, lon) == (26.8, 84.5) and "geocoded 'Bettiah, Bihar'" in how


def test_base_not_found_asks_for_lat_lon():
    asked = []
    lat, lon, how = run.resolve_base("Nowhere", AREA, Path("."), ask=lambda q: asked.append(q) or "27.0,84.0",
                                     interactive=True, geocoder=lambda q, d: None)
    assert (lat, lon, how) == (27.0, 84.0, "given as LAT,LON") and "LAT,LON" in asked[0]


def test_base_not_found_without_a_terminal_stops_with_advice():
    with pytest.raises(SystemExit, match="(?s)Could not find the base 'Nowhere'.*--base"):
        run.resolve_base("Nowhere", AREA, Path("."), interactive=False, geocoder=lambda q, d: None)


def test_base_outside_the_area_stops():
    with pytest.raises(SystemExit, match="outside the district"):
        run.resolve_base("Bettiah", AREA, Path("."), geocoder=lambda q, d: (28.6, 77.2))


@pytest.mark.parametrize("text", ["26.8", "26.8,84.5,1", "north,east", "95,84", ""])
def test_parse_latlon_rejects(text):
    assert run.parse_latlon(text) is None


# ---------------------------------------------------------------- Overpass retries

class Busy(Exception):
    pass


def test_overpass_retry_then_success():
    tries, slept = [], []

    def step():
        tries.append(1)
        if len(tries) < 3:
            raise Busy("504 Gateway Timeout")
        return "done"

    assert run.with_overpass_retry("Roads", step, waits=(1, 2), sleep=slept.append, errors=(Busy,)) == "done"
    assert slept == [1, 2]


def test_overpass_gives_up_with_an_explanation():
    def step():
        raise Busy("429 Too Many Requests")

    with pytest.raises(run.OverpassBusy, match="(?s)did not answer after 3 tries.*429.*run the same command again"):
        run.with_overpass_retry("Roads", step, waits=(1, 2), sleep=lambda s: None, errors=(Busy,))


def test_other_errors_are_not_retried():
    tries = []

    def step():
        tries.append(1)
        raise KeyError("bug")

    with pytest.raises(KeyError):
        run.with_overpass_retry("Roads", step, waits=(1, 2), sleep=lambda s: None, errors=(Busy,))
    assert len(tries) == 1


# ---------------------------------------------------------------- summary

def golaghat_summary_inputs():
    load = lambda n: json.loads((DEMO / n).read_text())  # noqa: E731
    info = {"district": "Golaghat", "state": "Assam", "event_date": "2026-08-05",
            "created_utc": "2026-12-12T00:00:00+00:00", "warnings": [],
            "base": {"name": "Golaghat, Assam", "lat": 26.51083, "lon": 93.97437, "how": "geocoded"},
            "after": {"date": "2026-08-10", "pass": "DESCENDING", "track": 4, "coverage": 0.97, "reason": "first"},
            "before": {"date": "2026-07-29", "pass": "DESCENDING", "track": 4, "coverage": 0.97, "reason": "latest"}}
    return load("run.json"), load("access.json"), load("settlements.json"), info


def test_summary_markdown_from_the_golaghat_results():
    md = run.summary_markdown(*golaghat_summary_inputs())
    assert "**Radar estimate, not validated.**" in md
    assert "| Surface water on 2026-08-10 | 30,955 ha |" in md
    assert "| New water since 2026-07-29 | 4,470 ha |" in md
    assert "| In flood water | 1,160 |" in md
    assert "| Cut off from the base | 5,507 |" in md
    assert "## Largest cut-off cluster" in md and "sealed off by" in md


def test_summary_notes_when_routes_are_limited_to_india():
    r, access, sett, info = golaghat_summary_inputs()
    r = {**r, "osm": {"source": "geofabrik", "zone": "eastern-zone+central-zone", "extract_date": "2026-12-11",
                          "extract_timestamp_utc": "2026-12-11T21:21:20Z",
                          "road_network_area": {"limited_to": "India", "clipped": True, "removed_km2": 807.4,
                                                "boundary": "FAO GAUL 2025 (x): y",
                                                "why": "a route through another country is not practical for Indian rescue teams"}}}
    md = run.summary_markdown(r, access, sett, info)
    assert "Geofabrik extract(s) eastern-zone, central-zone, dated 2026-12-11" in md
    assert "limited to India: 807 km²" in md and "not practical for Indian rescue teams" in md
    r["osm"]["road_network_area"]["clipped"] = False
    assert "limited to India" not in run.summary_markdown(r, access, sett, info)
