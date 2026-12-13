"""List the Sentinel-1 passes over a district, with the share of the district each one covers.

A *pass* is every IW slice of one relative orbit (track) on one UTC date. Its coverage is
the part of the district inside the union of the slices' footprints (measured in the
district's UTM zone). The images are the same ones floodroute.flood chooses from:
COPERNICUS/S1_GRD, IW, VH, 10 m, filterBounds(district).

Example:
    python -m floodroute.scenes --state Assam --district Golaghat --start 2026-07-15 --end 2026-08-15
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from datetime import date, timedelta

import geopandas as gpd
import shapely
from shapely.geometry import Polygon, shape

from .selection import Scene, Window, ms_to_date, parse_date

# Properties fetched for each image; plain names, because 'system:' keys are special on features
FEATURE_PROPS = {"id": "system:index", "time": "system:time_start",
                 "pass": "orbitProperties_pass", "track": "relativeOrbitNumber_start"}


@dataclass(frozen=True)
class Pass:
    """All slices of one track on one UTC date."""

    date: str
    orbit_pass: str
    track: int
    scenes: tuple[Scene, ...]
    coverage: float  # share of the district inside the slices' footprints, 0..1

    @property
    def time_ms(self) -> int:
        return min(s.time_ms for s in self.scenes)

    @property
    def day(self) -> date:
        return date.fromisoformat(self.date)

    @property
    def label(self) -> str:
        return f"{self.date} {self.orbit_pass.lower()} track {self.track}"


# ---------------------------------------------------------------- pure logic (unit tested)

def footprint(geometry: dict):
    """Shapely polygon from an Earth Engine image footprint (Polygon, MultiPolygon or LinearRing)."""
    if geometry["type"] == "LinearRing":
        return Polygon(geometry["coordinates"])
    return shape(geometry)


def parse_features(fc: dict) -> list[tuple[Scene, object]]:
    """(Scene, footprint) for each feature of the FeatureCollection built by fetch_scene_features."""
    out = []
    for f in fc.get("features", []):
        p = f["properties"]
        scene = Scene(str(p["id"]), int(p["time"]), str(p["pass"]), int(p["track"]))
        out.append((scene, footprint(f["geometry"])))
    return out


def coverage(footprints: list, district, crs=None) -> float:
    """Share (0..1) of the district inside the union of the footprints, in the district's UTM zone."""
    if not footprints:
        return 0.0
    if crs is None:
        crs = gpd.GeoSeries([district], crs="EPSG:4326").estimate_utm_crs()
    d = gpd.GeoSeries([district], crs="EPSG:4326").to_crs(crs).iloc[0]
    union = gpd.GeoSeries([shapely.union_all(footprints)], crs="EPSG:4326").to_crs(crs).iloc[0]
    return float(shapely.intersection(d, union).area / d.area) if d.area > 0 else 0.0


def group_passes(scenes_with_footprints: list[tuple[Scene, object]], district) -> list[Pass]:
    """One Pass per (UTC date, pass, track), earliest first."""
    groups: dict[tuple[str, str, int], list] = {}
    for scene, fp in scenes_with_footprints:
        key = (ms_to_date(scene.time_ms), scene.orbit_pass, scene.track)
        groups.setdefault(key, []).append((scene, fp))
    crs = gpd.GeoSeries([district], crs="EPSG:4326").estimate_utm_crs() if groups else None
    passes = []
    for (day, orbit_pass, track), items in groups.items():
        scenes = tuple(sorted((s for s, _ in items), key=lambda s: (s.time_ms, s.image_id)))
        passes.append(Pass(day, orbit_pass, track, scenes, coverage([fp for _, fp in items], district, crs)))
    return sorted(passes, key=lambda p: (p.time_ms, p.track))


def format_table(passes: list[Pass]) -> str:
    lines = [f"{'Date':<12}{'Pass':<12}{'Track':>6}{'Slices':>8}{'District covered':>18}"]
    for p in passes:
        lines.append(f"{p.date:<12}{p.orbit_pass:<12}{p.track:>6}{len(p.scenes):>8}{p.coverage:>17.0%}")
    return "\n".join(lines)


# ---------------------------------------------------------------- Earth Engine

def connect(state: str, district: str):
    """Start Earth Engine, find the district and cache its outline. Returns (shapely polygon, ee.Geometry).

    Exits with a clear message if Earth Engine is not set up or the district is unknown."""
    from . import area, earth
    from .flood import init_earth_engine, load_project

    init_earth_engine(load_project())
    try:
        district_ee = earth.find_district(state, district)
    except earth.DistrictNotFound as e:
        sys.exit(str(e))
    geojson = earth.get_info(district_ee, f"fetching the {district} boundary")
    area.save_district(area.DATA_DIR / f"{area.slug(district)}_{area.slug(state)}_gaul2025.geojson",
                       geojson, state, district, earth.GAUL_LEVEL2)
    return shape(geojson), district_ee


def fetch_scene_features(district_ee, window: Window) -> dict:
    """One getInfo call: a FeatureCollection with each image's footprint and FEATURE_PROPS."""
    import ee

    from . import earth

    images = earth.s1_collection(district_ee).filterDate(window.start_str, window.end_str)

    def to_feature(image):
        image = ee.Image(image)
        return ee.Feature(image.geometry(), {k: image.get(v) for k, v in FEATURE_PROPS.items()})

    return earth.get_info(ee.FeatureCollection(images.map(to_feature)), "listing Sentinel-1 passes")


def list_passes(district_poly, district_ee, window: Window, fetch=None) -> list[Pass]:
    fetch = fetch or fetch_scene_features
    return group_passes(parse_features(fetch(district_ee, window)), district_poly)


# ---------------------------------------------------------------- CLI

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m floodroute.scenes",
        description="List Sentinel-1 IW VH passes over a district: date, pass, track and % of the district covered.",
        epilog="Dates are YYYY-MM-DD; both --start and --end are included. "
               "Set EE_PROJECT in .env (see .env.example).",
    )
    p.add_argument("--state", required=True, help="State name as in FAO GAUL 2025 (GAUL1_NAME), e.g. Bihar")
    p.add_argument("--district", required=True, help="District name as in GAUL2_NAME, e.g. 'West Champaran'")
    p.add_argument("--start", required=True, help="First date, YYYY-MM-DD")
    p.add_argument("--end", required=True, help="Last date, YYYY-MM-DD (included)")
    return p


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        window = inclusive_window(args.start, args.end)
    except ValueError as e:
        parser.error(str(e))
    district_poly, district_ee = connect(args.state, args.district)
    passes = list_passes(district_poly, district_ee, window)
    print(f"Sentinel-1 IW VH passes over {args.district}, {args.state}, {args.start} to {args.end} (UTC dates):")
    if not passes:
        print("  none found")
        return
    print(format_table(passes))
    print("A pass is every slice of one track on one date; coverage is from the slice footprints.")


def inclusive_window(start_text: str, end_text: str) -> Window:
    """Window from start to end, both included (Window itself excludes its end)."""
    start, end = parse_date(start_text), parse_date(end_text)
    if end < start:
        raise ValueError(f"--end {end_text} is before --start {start_text}")
    return Window(start, end + timedelta(days=1))


if __name__ == "__main__":
    main()
