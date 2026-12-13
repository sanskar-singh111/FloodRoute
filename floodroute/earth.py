"""Earth Engine side of the flood pipeline: sections 2 to 4 of golaghat_road_check_v4.js."""

from __future__ import annotations

import difflib
import threading

import ee

from .selection import Selection, SelectionError, Window, extend_to_area, parse_rows, select_scenes  # noqa: F401

# ---------------- 1. Settings (same values as the Code Editor script) ----------------
GAUL_LEVEL2 = "FAO/GAUL/2025/level2"
S1_COLLECTION = "COPERNICUS/S1_GRD"
JRC_WATER = "JRC/GSW1_4/GlobalSurfaceWater"
SRTM = "USGS/SRTMGL1_003"

POLARIZATION = "VH"
THRESHOLD = 1.25  # UN-SPIDER change-detection threshold (after / before)
WATER_DB = -22  # darker than this = water
SMOOTH_RADIUS_M = 50  # focal_mean circle radius, metres
PERMANENT_MONTHS = 10  # JRC seasonality >= this is permanent water, removed
MIN_CONNECTED_PX = 8  # keep patches of at least this many connected pixels
MAX_SLOPE_DEG = 5  # drop steeper pixels (radar shadow)

# A single Earth Engine request (getInfo, getAsset, getDownloadURL) that has not answered in this long is
# given up. Earth Engine stops interactive computations after about 5 minutes itself, but a connection
# can hang without ever returning that error.
REQUEST_LIMIT_S = 300


class RequestTimeout(TimeoutError):
    """An Earth Engine request did not answer within the time limit."""


def call_with_limit(fn, what: str, limit_s: float | None = None):
    """fn() with a time limit: its result, its exception, or RequestTimeout. The call runs in a daemon
    thread, so a request that never returns is abandoned (it cannot be cancelled) and does not block exit."""
    limit_s = REQUEST_LIMIT_S if limit_s is None else limit_s
    box: dict = {}

    def target():
        try:
            box["value"] = fn()
        except BaseException as e:  # handed to the caller
            box["error"] = e

    t = threading.Thread(target=target, name=f"ee: {what}", daemon=True)
    t.start()
    t.join(limit_s)
    if t.is_alive():
        raise RequestTimeout(f"{what}: no answer from Earth Engine within {limit_s / 60:g} min")
    if "error" in box:
        raise box["error"]
    return box.get("value")


def get_info(obj, what: str, limit_s: float | None = None):
    """obj.getInfo() with the time limit (see call_with_limit)."""
    return call_with_limit(obj.getInfo, what, limit_s)


SCENE_PROPS = [
    "system:index",
    "system:time_start",
    "orbitProperties_pass",
    "relativeOrbitNumber_start",
]


class DistrictNotFound(Exception):
    pass


def closest_names(name: str, candidates: list[str], n: int = 5) -> list[str]:
    """Closest matches, case-insensitive. Falls back to all names if nothing is close."""
    lower = {c.lower(): c for c in candidates}
    hits = difflib.get_close_matches(name.lower(), list(lower), n=n, cutoff=0.5)
    return [lower[h] for h in hits] or sorted(candidates)


# ---------------- 2. Study area ----------------
def find_district(state: str, district: str) -> ee.Geometry:
    gaul = ee.FeatureCollection(GAUL_LEVEL2)
    in_state = gaul.filter(ee.Filter.eq("GAUL1_NAME", state))
    names = get_info(in_state.aggregate_array("GAUL2_NAME").distinct(), "listing GAUL district names")

    if not names:
        states = get_info(
            gaul.filter(ee.Filter.eq("GAUL0_NAME", "India")).aggregate_array("GAUL1_NAME").distinct(),
            "listing GAUL state names",
        )
        raise DistrictNotFound(
            f"State '{state}' not found in {GAUL_LEVEL2} (GAUL1_NAME). "
            f"Closest state names: {', '.join(closest_names(state, states))}"
        )
    if district not in names:
        raise DistrictNotFound(
            f"District '{district}' not found in {state} ({GAUL_LEVEL2}, GAUL2_NAME). "
            f"Closest district names in {state}: {', '.join(closest_names(district, names))}"
        )
    return in_state.filter(ee.Filter.eq("GAUL2_NAME", district)).geometry()


# ---------------- 3. Sentinel-1 images (same track for before and after) ----------------
def s1_collection(aoi: ee.Geometry) -> ee.ImageCollection:
    return (
        ee.ImageCollection(S1_COLLECTION)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", POLARIZATION))
        .filter(ee.Filter.eq("resolution_meters", 10))
        .filterBounds(aoi)
        .select(POLARIZATION)
    )


def fetch_scene_rows(s1: ee.ImageCollection, before: Window, after: Window) -> dict:
    """One getInfo call: {'before': [[index, time, pass, track], ...], 'after': [...]}."""

    def rows(window: Window):
        return (
            s1.filterDate(window.start_str, window.end_str)
            .reduceColumns(ee.Reducer.toList(len(SCENE_PROPS)), SCENE_PROPS)
            .get("list")
        )

    return get_info(ee.Dictionary({"before": rows(before), "after": rows(after)}), "listing Sentinel-1 scenes")


def select_images(s1, before: Window, after: Window, fetch=fetch_scene_rows) -> Selection:
    raw = fetch(s1, before, after)
    return select_scenes(parse_rows(raw["before"]), parse_rows(raw["after"]))


def select_images_for_area(s1_district, s1_area, before: Window, after: Window,
                           fetch=fetch_scene_rows) -> tuple[Selection, Selection]:
    """Pass/track/dates chosen from the district (as in Week 1); images taken for the area.

    Returns (district_selection, area_selection).
    """
    district_sel = select_images(s1_district, before, after, fetch)
    raw = fetch(s1_area, before, after)
    area_sel = extend_to_area(district_sel, parse_rows(raw["before"]), parse_rows(raw["after"]))
    return district_sel, area_sel


def selected_collections(s1, sel: Selection, before: Window, after: Window):
    """Rebuild the chosen collections in Earth Engine with the same filters as the JS."""
    s1_pass = s1.filter(ee.Filter.eq("orbitProperties_pass", sel.orbit_pass))
    after_images = (
        s1_pass.filterDate(after.start_str, after.end_str)
        .filter(ee.Filter.eq("relativeOrbitNumber_start", sel.track))
        .sort("system:time_start")
    )
    before_images = (
        s1_pass.filterDate(before.start_str, before.end_str)
        .filter(ee.Filter.eq("relativeOrbitNumber_start", sel.track))
        .filterDate(sel.before_from_ms, sel.before_to_ms)
    )
    return before_images, after_images


def check_collections_match(before_images, after_images, sel: Selection) -> None:
    """Guard: the Earth Engine collections must hold exactly the images chosen in Python."""
    got = get_info(
        ee.Dictionary(
            {
                "before": before_images.aggregate_array("system:index"),
                "after": after_images.aggregate_array("system:index"),
            }
        ),
        "checking the chosen images",
    )
    want_before = sorted(s.image_id for s in sel.before_scenes)
    want_after = sorted(s.image_id for s in sel.after_scenes)
    if sorted(got["before"]) != want_before or sorted(got["after"]) != want_after:
        raise RuntimeError(f"Image selection mismatch: Earth Engine has {got}")


# ---------------- 4. Water layers ----------------
NODATA = 255  # value in the output masks where the before or after mosaic has no radar data


def water_layers(before_images, after_images, aoi):
    """Return (water_after, new_water) as self-masked images, as in the JS."""
    before_smooth = before_images.mosaic().clip(aoi).focal_mean(SMOOTH_RADIUS_M, "circle", "meters")
    after_smooth = after_images.mosaic().clip(aoi).focal_mean(SMOOTH_RADIUS_M, "circle", "meters")

    seasonality = ee.Image(JRC_WATER).select("seasonality")
    slope = ee.Terrain.slope(ee.Image(SRTM))

    def clean_up(binary):
        w = binary.where(seasonality.gte(PERMANENT_MONTHS), 0)
        w = w.updateMask(w)
        w = w.updateMask(w.connectedPixelCount().gte(MIN_CONNECTED_PX))
        return w.updateMask(slope.lt(MAX_SLOPE_DEG))

    water_after = clean_up(after_smooth.lt(WATER_DB))
    new_water = clean_up(after_smooth.divide(before_smooth).gt(THRESHOLD))
    return water_after, new_water


def no_data(before_images, after_images, aoi) -> ee.Image:
    """1 inside the district where the before OR after mosaic has no radar pixel, else 0.

    Uses the raw (unsmoothed) mosaic footprints. Outside the district it is 0:
    that area is not analysed and stays 0 in the masks, as in Week 1.
    """
    has_before = before_images.mosaic().mask().gt(0).unmask(0)
    has_after = after_images.mosaic().mask().gt(0).unmask(0)
    inside = ee.Image.constant(1).clip(aoi).mask().gt(0).unmask(0)
    return inside.And(has_before.And(has_after).Not())


def mask_image(water_after, new_water, nodata=None) -> ee.Image:
    """Two-band byte image for download: 1 water, 0 not water, 255 no radar data."""
    bands = []
    for layer in (water_after, new_water):
        band = layer.unmask(0)
        if nodata is not None:
            band = band.where(nodata, NODATA)
        bands.append(band)
    return ee.Image.cat(bands).rename(["water_after", "new_water"]).toByte()


# ---------------- Week 2.5: Open Buildings v3 count grid ----------------
OPEN_BUILDINGS = "GOOGLE/Research/open-buildings/v3/polygons"
MIN_BUILDING_CONFIDENCE = 0.75


def building_centroids(area: ee.Geometry, min_confidence: float = MIN_BUILDING_CONFIDENCE):
    """Open Buildings v3 centroids (the dataset's longitude_latitude point) inside `area`,
    confidence >= min_confidence, each with n = 1."""
    polys = (
        ee.FeatureCollection(OPEN_BUILDINGS)
        .filterBounds(area)
        .filter(ee.Filter.gte("confidence", min_confidence))
    )
    pts = polys.map(lambda f: ee.Feature(ee.Geometry(f.get("longitude_latitude")), {"n": 1}))
    return pts.filterBounds(area)


def building_count_image(area: ee.Geometry, district: ee.Geometry,
                         min_confidence: float = MIN_BUILDING_CONFIDENCE) -> ee.Image:
    """Two bands of building counts per output pixel (evaluated on the download grid):

    buildings              centroids inside the analysis area
    buildings_in_district  centroids inside the true district
    """
    pts = building_centroids(area, min_confidence)
    allb = pts.reduceToImage(["n"], ee.Reducer.sum()).unmask(0)
    ind = pts.filterBounds(district).reduceToImage(["n"], ee.Reducer.sum()).unmask(0)
    return ee.Image.cat([allb, ind]).rename(["buildings", "buildings_in_district"]).toUint16()
