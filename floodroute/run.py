"""Run FloodRoute end to end for one district and one flood event.

Chooses the radar dates, then runs flood, roads, access and settlements with the same
settings as Golaghat, and writes outputs/<district>_<after date>/summary.md.

    python -m floodroute.run --state Bihar --district "Pashchimi Champaran" \\
        --event-date 2026-09-28 --base "Bettiah, Bihar"

Date rules (Sentinel-1 IW VH passes over the district, UTC dates):
    after   the first pass AFTER the event date (up to --after-days later) that covers
            at least 80% of the district
    before  the latest pass on the SAME track at least 3 days before the event date,
            no more than --before-days before it
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from . import __version__
from .scenes import Pass, format_table
from .selection import SelectionError, Window, ms_to_date, parse_date, select_scenes

MIN_AFTER_COVERAGE = 0.80
MIN_BEFORE_GAP_DAYS = 3
BEFORE_DAYS = 30
AFTER_DAYS = 10
STEP_NAMES = ("roads", "access", "buildings")
STEP_OUTPUTS = {"roads": "roads.geojson", "access": "access.json", "buildings": "settlements.json"}
OVERPASS_WAITS_S = (60, 180)  # pauses before the 2nd and 3rd try of a step that uses Overpass

STATUS_LABELS = {
    "in_flood_water": "In flood water",
    "on_blocked_road": "On a flooded road, side unknown",
    "cut_off": "Cut off from the base",
    "long_detour": "Long detour (dry route over 1.5x)",
    "uses_unknown_roads": "Dry route uses roads with no radar data",
    "reachable": "Reachable",
    "no_road_route": "No road route even before the flood",
    "no_road_within_500m": "No mapped road within 500 m",
}


class NoChoice(Exception):
    """No pair of passes meets the date rules; the message says what was found."""


# ---------------------------------------------------------------- choosing the dates (unit tested)

@dataclass(frozen=True)
class Choice:
    before: Pass
    after: Pass
    before_reason: str
    after_reason: str
    warnings: tuple[str, ...] = field(default_factory=tuple)


def _found(passes: list[Pass]) -> str:
    if not passes:
        return "  (none)"
    return "\n".join(f"  {p.label}: {p.coverage:.0%} of the district" for p in passes)


def choose_after(passes: list[Pass], event: date, after_days: int = AFTER_DAYS,
                 min_coverage: float = MIN_AFTER_COVERAGE) -> tuple[Pass, str]:
    """The first pass dated after the event (up to after_days later) covering >= min_coverage."""
    last = event + timedelta(days=after_days)
    window = [p for p in sorted(passes, key=lambda p: p.time_ms) if event < p.day <= last]
    good = [p for p in window if p.coverage >= min_coverage]
    if not good:
        raise NoChoice(
            f"No Sentinel-1 pass from {event + timedelta(days=1)} to {last} covers at least "
            f"{min_coverage:.0%} of the district. Passes found in that range:\n{_found(window)}\n"
            f"Try a longer --after-days, or look at the passes with python -m floodroute.scenes.")
    after = good[0]
    reason = (f"first pass after the event date ({(after.day - event).days} day(s) later) that covers at least "
              f"{min_coverage:.0%} of the district ({after.coverage:.0%})")
    skipped = [p for p in window if p.time_ms < after.time_ms]
    if skipped:
        reason += "; earlier passes cover less: " + ", ".join(f"{p.label} {p.coverage:.0%}" for p in skipped)
    return after, reason


def choose_before(passes: list[Pass], after: Pass, event: date, before_days: int = BEFORE_DAYS,
                  min_gap_days: int = MIN_BEFORE_GAP_DAYS) -> tuple[Pass, str]:
    """The latest pass on the after pass's track (and direction) dated between event - before_days
    and event - min_gap_days, both included."""
    first, last = event - timedelta(days=before_days), event - timedelta(days=min_gap_days)
    same_track = [p for p in passes if p.track == after.track and p.orbit_pass == after.orbit_pass
                  and p.day < after.day]
    ok = [p for p in same_track if first <= p.day <= last]
    if not ok:
        raise NoChoice(
            f"No pass on {after.orbit_pass.lower()} track {after.track} (the track of the after pass, "
            f"{after.date}) from {first} to {last} (at least {min_gap_days} days before the event, within "
            f"{before_days} days). Passes on that track before {after.date}:\n{_found(same_track)}\n"
            f"Try a longer --before-days.")
    before = max(ok, key=lambda p: p.time_ms)
    reason = (f"latest pass on the same track at least {min_gap_days} days before the event date "
              f"({(event - before.day).days} days before; {before.coverage:.0%} of the district covered)")
    return before, reason


def choose(passes: list[Pass], event: date, before_days: int = BEFORE_DAYS,
           after_days: int = AFTER_DAYS) -> Choice:
    after, after_reason = choose_after(passes, event, after_days)
    before, before_reason = choose_before(passes, after, event, before_days)
    warnings = []
    if before.coverage < MIN_AFTER_COVERAGE:
        warnings.append(f"The before pass covers only {before.coverage:.0%} of the district; where it has no "
                        "radar, both masks are no-data and roads there are 'unknown'.")
    return Choice(before, after, before_reason, after_reason, tuple(warnings))


def flood_windows(choice: Choice) -> tuple[Window, Window]:
    """One-day windows (end excluded) for floodroute.flood: --before B B+1, --after A A+1."""
    one = timedelta(days=1)
    return (Window(choice.before.day, choice.before.day + one), Window(choice.after.day, choice.after.day + one))


def check_flood_rule(choice: Choice, passes: list[Pass]) -> None:
    """Make sure floodroute.flood, given the one-day windows, picks exactly this pass, track and dates.

    floodroute.flood keeps its own rule (DESCENDING if both windows have descending images; track of
    the earliest after image); if another pass on the same day would win, stop instead of mapping
    something else."""
    before_w, after_w = flood_windows(choice)

    def in_window(w: Window):
        return [s for p in passes for s in p.scenes if w.start_str <= ms_to_date(s.time_ms) < w.end_str]

    try:
        sel = select_scenes(in_window(before_w), in_window(after_w))
    except SelectionError as e:
        raise NoChoice(f"floodroute.flood cannot use these dates: {e}") from None
    got = (sel.orbit_pass, sel.track, sel.before_dates, sel.after_dates)
    want = (choice.after.orbit_pass, choice.after.track, [choice.before.date], [choice.after.date])
    if got != want:
        raise NoChoice(
            f"On these days floodroute.flood would map {sel.orbit_pass.lower()} track {sel.track} "
            f"(before {sel.before_dates}, after {sel.after_dates}) rather than the chosen "
            f"{choice.after.orbit_pass.lower()} track {choice.after.track}, because another pass falls on the "
            "same day. Run floodroute.flood with your own windows instead.")


def describe_choice(choice: Choice) -> str:
    lines = []
    for name, p, why in (("After ", choice.after, choice.after_reason), ("Before", choice.before, choice.before_reason)):
        lines.append(f"{name}  {p.date}  {p.orbit_pass.lower()}, track {p.track}, {len(p.scenes)} slice(s), "
                     f"{p.coverage:.0%} of the district")
        lines.append(f"        why: {why}")
    lines += [f"Warning: {w}" for w in choice.warnings]
    return "\n".join(lines)


# ---------------------------------------------------------------- base

LATLON = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*$")


def parse_latlon(text: str) -> tuple[float, float] | None:
    m = LATLON.match(text or "")
    if not m:
        return None
    lat, lon = float(m.group(1)), float(m.group(2))
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    return lat, lon


def geocode(query: str, data_dir: Path) -> tuple[float, float] | None:
    """(lat, lon) from OSMnx/Nominatim, or None when the name is not found or the geocoder fails."""
    from .roads import _configure_osmnx

    ox = _configure_osmnx(data_dir)
    try:
        lat, lon = ox.geocode(query)
    except Exception as e:  # 0 results and network errors both mean: ask for coordinates
        log(f"  geocoder: {type(e).__name__}: {str(e)[:150]}")
        return None
    return float(lat), float(lon)


def resolve_base(text: str, analysis_poly, data_dir: Path, ask=input, interactive: bool | None = None,
                 geocoder=geocode) -> tuple[float, float, str]:
    """(lat, lon, how). A LAT,LON is used as given; anything else is geocoded. If the name cannot be
    found, ask for LAT,LON (or stop, when nobody can answer). The base must be in the analysis area."""
    from shapely.geometry import Point

    if interactive is None:
        interactive = sys.stdin.isatty()
    ll = parse_latlon(text)
    how = "given as LAT,LON"
    if ll is None:
        log(f"Geocoding the base '{text}' with OpenStreetMap Nominatim ...")
        ll = geocoder(text, data_dir)
        how = f"geocoded '{text}' with OSMnx (Nominatim)"
        if ll is None:
            msg = f"Could not find the base '{text}' with OpenStreetMap's geocoder (Nominatim)."
            if not interactive:
                sys.exit(msg + "\nGive it as coordinates instead, for example --base 26.80,84.50 (LAT,LON).")
            print(msg)
            answer = ask("Enter the base as LAT,LON (for example 26.80,84.50): ")
            ll = parse_latlon(answer)
            if ll is None:
                sys.exit(f"'{answer}' is not LAT,LON. Run again with --base LAT,LON.")
            how = "given as LAT,LON"
    lat, lon = ll
    if not Point(lon, lat).within(analysis_poly):
        sys.exit(f"The base {lat:.5f},{lon:.5f} ({how}) is outside the district and its 5 km buffer, where "
                 "the road network is mapped. Give a base inside the district, as a place name or --base LAT,LON.")
    return lat, lon, how


# ---------------------------------------------------------------- Overpass retries

class OverpassBusy(Exception):
    pass


def overpass_errors() -> tuple:
    import requests
    from osmnx._errors import InsufficientResponseError, ResponseStatusCodeError

    return (requests.exceptions.RequestException, InsufficientResponseError, ResponseStatusCodeError)


def with_overpass_retry(name: str, fn, waits=OVERPASS_WAITS_S, sleep=time.sleep, errors=None):
    """Run fn(); on an OpenStreetMap (Overpass) network error wait and try again, len(waits) more times."""
    errors = errors or overpass_errors()
    for attempt in range(len(waits) + 1):
        try:
            return fn()
        except errors as e:
            last = e
            if attempt == len(waits):
                break
            log(f"{name}: OpenStreetMap's Overpass server did not answer ({type(e).__name__}: {str(e)[:150]}). "
                f"Trying again in {waits[attempt]} s ...")
            sleep(waits[attempt])
    raise OverpassBusy(
        f"{name} needs OpenStreetMap data from the Overpass server, which did not answer after "
        f"{len(waits) + 1} tries (last error: {type(last).__name__}: {str(last)[:200]}).\n"
        "Overpass is a free shared service and is often busy. Wait 10 to 30 minutes and run the same command "
        "again: the radar masks and anything already downloaded are reused.")


# ---------------------------------------------------------------- summary

def _ha(v: float) -> str:
    return f"{v:,.0f} ha"


def summary_markdown(run: dict, access: dict, sett: dict, info: dict) -> str:
    """summary.md from the run.json, access.json and settlements.json of one run, plus the date choice."""
    sel, ha = run["selection"], run["areas_ha"]
    km, main_km = access["roads"]["all_roads_km"], access["roads"]["main_roads_km"]
    b = sett["buildings_in_district"]
    cells = sett["cells_with_district_buildings"]["by_status"]
    total = b["total"]
    base = info["base"]
    out = [
        f"# FloodRoute: {info['district']}, {info['state']}",
        "",
        f"**Radar estimate, not validated.** Flood event date {info['event_date']}. "
        f"Made {info['created_utc'][:10]} with FloodRoute {__version__}.",
        "",
        "## Radar dates",
        "",
        "| | Date | Pass | Track | District covered | Why this pass |",
        "|---|---|---|---|---|---|",
    ]
    for name in ("after", "before"):
        p = info[name]
        out.append(f"| {name.capitalize()} | {p['date']} | {p['pass'].lower()} | {p['track']} | "
                   f"{p['coverage']:.0%} | {p['reason']} |")
    out += ["", f"Sentinel-1 IW, VH. {len(sel['before_images'])} before and {len(sel['after_images'])} after "
                "image slice(s) were mosaicked over the district + "
                f"{run['settings']['analysis_buffer_km']:g} km."]
    osm = run.get("osm") or info.get("osm")
    if osm:
        out += ["", "Roads and places: " + (
            f"OpenStreetMap, Geofabrik extract(s) {osm['zone'].replace('+', ', ')}, dated {osm['extract_date']} "
            f"({osm['extract_timestamp_utc']})." if osm["source"] == "geofabrik"
            else "OpenStreetMap via the Overpass API at the time of the run.")]
        limit = osm.get("road_network_area") or {}
        if limit.get("clipped"):
            out += ["", f"Roads and routes are limited to {limit['limited_to']}: "
                        f"{limit['removed_km2']:,.0f} km² of the {run['settings']['analysis_buffer_km']:g} km buffer "
                        f"lies across the border and was left out, because {limit['why']}. "
                        f"Border: {limit['boundary'].split(':')[0]}."]
    for w in info.get("warnings", []):
        out += ["", f"Warning: {w}"]
    out += [
        "",
        "## Water, inside the district",
        "",
        "| | |",
        "|---|---|",
        f"| Surface water on {sel['after_dates'][0]} | {_ha(ha['surface_water_after'])} |",
        f"| New water since {sel['before_dates'][0]} | {_ha(ha['new_water'])} |",
        f"| No radar data | {_ha(ha['no_radar_data'])} ({ha['no_radar_data'] / ha['district']:.1%} of the district) |",
        f"| District area | {_ha(ha['district'])} |",
        "",
        "## Roads, inside the district",
        "",
        "| | Likely blocked | Total | Share |",
        "|---|---|---|---|",
        f"| All OpenStreetMap drive roads | {km['likely_blocked']:,.1f} km | {km['total']:,.1f} km | "
        f"{km['likely_blocked'] / max(km['total'], 1e-9):.1%} |",
        f"| Main roads (trunk, primary, secondary) | {main_km['likely_blocked']:,.1f} km | {main_km['total']:,.1f} km | "
        f"{main_km['likely_blocked'] / max(main_km['total'], 1e-9):.1%} |",
        "",
        f"A road is likely blocked when 40 m or more of it in a row is under water. "
        f"{km['unknown']:,.1f} km of road had no radar data.",
        "",
        "## Buildings, inside the district",
        "",
        f"Base: {base['name']} ({base['lat']:.5f}, {base['lon']:.5f}, {base['how']}), joined to the nearest road "
        f"{access['base']['snap_m']:,.0f} m away. Buildings from Google Open Buildings v3 (2023), counted in "
        "100 m cells.",
        "",
        "| Status | Buildings | Share | 100 m cells |",
        "|---|---:|---:|---:|",
    ]
    for s, label in STATUS_LABELS.items():
        n = b["by_status"].get(s, 0)
        out.append(f"| {label} | {n:,} | {n / max(total, 1):.1%} | {cells.get(s, 0):,} |")
    out += [f"| **All buildings** | **{total:,}** | 100% | {sett['cells_with_district_buildings']['total']:,} |", ""]

    out += ["## Largest cut-off cluster", ""]
    top = sett.get("largest_cut_off_cluster")
    if not top:
        out.append("No building is cut off from the base.")
    else:
        n_cl = sett["cut_off_clusters"]["count"]
        out += [
            f"{top['buildings_in_district']:,} buildings in {top['cells']:,} cells, centred on "
            f"{top['centre_lat']:.4f}, {top['centre_lon']:.4f}, {top['nearest_place_km']:.1f} km from the OSM place "
            f"{top['nearest_place']}. Normally at least {top['normal_km_min']:.1f} km by road from the base. "
            f"It is the largest of {n_cl:,} cut-off clusters, sealed off by "
            f"{top['sealed_by_likely_blocked_roads']} likely blocked road(s):",
            "",
        ]
        out += [f"- {r['description']}" for r in top["blocked_roads"][:10]]
        if top["sealed_by_likely_blocked_roads"] > 10:
            out.append(f"- and {top['sealed_by_likely_blocked_roads'] - 10} more")
    out += [
        "",
        "## Read this before using the numbers",
        "",
        "- Radar estimate, not validated on the ground.",
        "- The water rule finds water conservatively: around Golaghat it found about 6 in 10 water pixels, "
        "so flooded roads and buildings are more likely undercounted than overcounted. It has not been "
        "scored in this district.",
        "- Water under trees or in towns is often missed. Smooth dry surfaces (sand bars, tarmac) can look like water.",
        "- Roads are as mapped in OpenStreetMap; buildings as mapped in 2023.",
        "",
        "Files in this folder: run.json (water), access.json (roads and places), settlements.json (buildings), "
        "the masks (water_after.tif, new_water.tif) and GeoJSON layers.",
        "",
    ]
    return "\n".join(out)


# ---------------------------------------------------------------- pipeline

def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m floodroute.run",
        description="Choose the radar dates for a flood event, then map water, roads and building access "
                    "for one district.",
        epilog=__doc__.split("\n\n", 2)[2] + "\nIf the flood masks for the chosen dates already exist in "
               "outputs/, they are reused; delete that folder to remake them.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--state", required=True, help="State as in FAO GAUL 2025 (GAUL1_NAME), e.g. Bihar")
    p.add_argument("--district", required=True, help="District as in GAUL2_NAME, e.g. 'Pashchimi Champaran'")
    p.add_argument("--event-date", required=True, help="Date of the flood event, YYYY-MM-DD")
    p.add_argument("--base", required=True,
                   help="Where help starts from: a place name (geocoded) or LAT,LON, e.g. 'Bettiah, Bihar'")
    p.add_argument("--before-days", type=int, default=BEFORE_DAYS,
                   help=f"Look this many days before the event for the before pass (default {BEFORE_DAYS})")
    p.add_argument("--after-days", type=int, default=AFTER_DAYS,
                   help=f"Look this many days after the event for the after pass (default {AFTER_DAYS})")
    p.add_argument("--yes", action="store_true", help="Do not ask before running")
    p.add_argument("--start-at", choices=STEP_NAMES, default=STEP_NAMES[0],
                   help="After a run stopped part-way: skip the steps before this one, whose results are "
                        "already in the output folder (default: roads, i.e. run everything)")
    from .roads import add_osm_source_arg

    add_osm_source_arg(p)
    p.add_argument("--outdir", default="outputs", help="Parent folder for results (default: outputs)")
    p.add_argument("--data-dir", default="data", help="Cache folder (default: data)")
    return p


def existing_flood_run(out_dir: Path, choice: Choice) -> dict | None:
    """run.json of an earlier floodroute.flood run with the same dates, track and default settings."""
    from .area import BUFFER_KM
    from .seams import MAX_GAP_M

    path = out_dir / "run.json"
    if not path.exists():
        return None
    rec = json.loads(path.read_text())
    sel = rec.get("selection", {})
    same = (sel.get("pass"), sel.get("track"), sel.get("before_dates"), sel.get("after_dates")) == (
        choice.after.orbit_pass, choice.after.track, [choice.before.date], [choice.after.date])
    defaults = (rec.get("settings", {}).get("analysis_buffer_km") == BUFFER_KM
                and rec.get("seam_fill", {}).get("max_gap_m") == MAX_GAP_M)
    return rec if same and defaults else None


def confirm(ask=input) -> bool:
    if not sys.stdin.isatty():
        sys.exit("Add --yes to run without being asked (no terminal to ask in).")
    while True:
        answer = ask("Run the analysis with these dates? [y/n] ").strip().lower()
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        event = parse_date(args.event_date)
    except ValueError as e:
        parser.error(f"--event-date: {e}")
    if args.before_days < MIN_BEFORE_GAP_DAYS:
        parser.error(f"--before-days must be at least {MIN_BEFORE_GAP_DAYS}")
    if args.after_days < 1:
        parser.error("--after-days must be at least 1")

    from . import area, scenes
    from .roads import slug

    started = time.monotonic()
    timings = {}
    data_dir = Path(args.data_dir)

    log(f"Finding {args.district}, {args.state} and starting Earth Engine ...")
    district_poly, district_ee = scenes.connect(args.state, args.district)
    analysis = area.analysis_polygon(district_poly, area.BUFFER_KM)
    lat, lon, how = resolve_base(args.base, analysis, data_dir)
    log(f"  base {lat:.5f},{lon:.5f} ({how})")

    window = Window(event - timedelta(days=args.before_days), event + timedelta(days=args.after_days + 1))
    log(f"Listing Sentinel-1 passes from {window.start_str} to {(window.end - timedelta(days=1)).isoformat()} ...")
    passes = scenes.list_passes(district_poly, district_ee, window)
    print(f"\nSentinel-1 IW VH passes over {args.district} (UTC dates; event date {event}):")
    print(format_table(passes) if passes else "  none found")
    try:
        choice = choose(passes, event, args.before_days, args.after_days)
        check_flood_rule(choice, passes)
    except NoChoice as e:
        sys.exit(f"\nCannot choose the radar dates. {e}")
    print("\nChosen passes:")
    print(describe_choice(choice))
    print(f"Base: {args.base} -> {lat:.5f},{lon:.5f} ({how})")
    if not args.yes and not confirm():
        sys.exit("Stopped; nothing was run.")
    timings["choose_s"] = round(time.monotonic() - started)

    # 1. Flood masks (Earth Engine)
    from . import access, flood, roads, settlements

    out_dir = Path(args.outdir) / f"{slug(args.district)}_{choice.after.date}"
    t = time.monotonic()
    rec = existing_flood_run(out_dir, choice)
    if rec:
        log(f"\n[1/4] Reusing the flood masks in {out_dir}/ (same dates and track).")
    else:
        log("\n[1/4] Flood masks (Earth Engine) ...")
        before_w, after_w = flood_windows(choice)
        rec = flood.run(flood.parse_args([
            "--state", args.state, "--district", args.district,
            "--before", before_w.start_str, before_w.end_str, "--after", after_w.start_str, after_w.end_str,
            "--outdir", args.outdir]))
        flood.print_summary(rec)
    sel = rec["selection"]
    if (sel["track"], sel["before_dates"], sel["after_dates"]) != (choice.after.track, [choice.before.date],
                                                                   [choice.after.date]):
        sys.exit(f"floodroute.flood used track {sel['track']}, before {sel['before_dates']}, after "
                 f"{sel['after_dates']}, not the chosen passes. Stopping.")
    timings["flood_s"] = round(time.monotonic() - t)

    # 2-4. Roads, access, settlements (OpenStreetMap; Earth Engine for the building grid)
    common = ["--state", args.state, "--district", args.district, "--after-date", choice.after.date,
              "--outdir", args.outdir, "--data-dir", args.data_dir, "--osm-source", args.osm_source]
    with_base = common + ["--base", f"{lat},{lon}"]
    steps = (("roads", "[2/4] Roads", "roads_s", lambda: roads.main(common)),
             ("access", "[3/4] Access to places", "access_s", lambda: access.main(with_base)),
             ("buildings", "[4/4] Buildings", "settlements_s", lambda: settlements.main(with_base)))
    for step, name, key, fn in steps:
        if STEP_NAMES.index(step) < STEP_NAMES.index(args.start_at):
            if not (out_dir / STEP_OUTPUTS[step]).exists():
                sys.exit(f"--start-at {args.start_at}: {out_dir / STEP_OUTPUTS[step]} is missing; "
                         f"start at {step} instead.")
            log(f"\n{name}: skipped (--start-at {args.start_at}; using the saved {STEP_OUTPUTS[step]})")
            timings[key] = "skipped"
            continue
        log(f"\n{name} ...")
        t = time.monotonic()
        if args.osm_source == "overpass":
            try:
                with_overpass_retry(name[6:], fn)
            except OverpassBusy as e:
                sys.exit(f"\n{e}")
        else:
            fn()
        timings[key] = round(time.monotonic() - t)
    timings["total_s"] = round(time.monotonic() - started)

    # Summary
    info = {
        "tool": "floodroute.run", "version": __version__,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "radar estimate, not validated",
        "state": args.state, "district": args.district, "event_date": event.isoformat(),
        "rules": {"after": f"first pass after the event date, within {args.after_days} days, covering at least "
                           f"{MIN_AFTER_COVERAGE:.0%} of the district",
                  "before": f"latest pass on the same track at least {MIN_BEFORE_GAP_DAYS} days before the event "
                            f"date, within {args.before_days} days"},
        "base": {"name": args.base, "lat": lat, "lon": lon, "how": how},
        "warnings": list(choice.warnings),
        "timings": timings,
    }
    for name, p, why in (("after", choice.after, choice.after_reason), ("before", choice.before, choice.before_reason)):
        info[name] = {"date": p.date, "pass": p.orbit_pass, "track": p.track, "coverage": round(p.coverage, 4),
                      "slices": [s.image_id for s in p.scenes], "reason": why}
    load = lambda n: json.loads((out_dir / n).read_text())  # noqa: E731
    info["osm"] = load("run.json").get("osm")
    (out_dir / "choice.json").write_text(json.dumps(info, indent=2) + "\n")
    md = summary_markdown(load("run.json"), load("access.json"), load("settlements.json"), info)
    (out_dir / "summary.md").write_text(md)
    print(f"\nSummary: {out_dir / 'summary.md'}  (radar estimate, not validated)")
    print(f"Finished in {timings['total_s'] / 60:.0f} min. To add it to the app:")
    print(f"  .venv/bin/python scripts/make_demo.py --state {args.state} --district '{args.district}' "
          f"--after-date {choice.after.date}")


if __name__ == "__main__":
    main()
