"""FloodRoute Week 1: Sentinel-1 flood masks for one Indian district.

Example:
    python -m floodroute.flood --state Assam --district Golaghat \\
        --before 2026-07-15 2026-07-31 --after 2026-08-10 2026-08-11
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import __version__
from .area import BUFFER_KM
from .seams import MAX_GAP_M
from .selection import Window, parse_window

OUTPUT_SCALE_M = 20
MIN_POLYGON_HA = 0.5

HELP_EPILOG = """\
Dates are YYYY-MM-DD. As in Earth Engine's filterDate, the END date of each window
is EXCLUDED: '--after 2026-08-10 2026-08-11' means 10 August only.

Earth Engine project: set EE_PROJECT in a .env file in the current folder.
Outputs go to outputs/<district>_<after image date>/.
The masks cover the district buffered by --buffer-km (default 5 km); every printed
area is for the true district only.
Thin no-data seams where two Sentinel-1 slices meet (narrower than --seam-max-gap-m,
valid radar on both sides) are filled from the nearest valid pixel; swath edges stay 255.
Results are radar estimates, not validated against ground truth.
"""


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m floodroute.flood",
        description="Map surface water and new water from Sentinel-1 radar for one district.",
        epilog=HELP_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--state", required=True, help="State name as in FAO GAUL 2025 GAUL1_NAME, e.g. Assam")
    p.add_argument("--district", required=True, help="District name as in GAUL2_NAME, e.g. Golaghat")
    p.add_argument(
        "--before", nargs=2, required=True, metavar=("START", "END"),
        help="Before (dry) window; END is excluded",
    )
    p.add_argument(
        "--after", nargs=2, required=True, metavar=("START", "END"),
        help="After (flood) window; END is excluded",
    )
    p.add_argument("--buffer-km", type=float, default=BUFFER_KM,
                   help=f"Map water this far beyond the district line, km (default {BUFFER_KM:g}); "
                        "areas are still reported for the district only")
    p.add_argument("--seam-max-gap-m", type=float, default=MAX_GAP_M,
                   help=f"Fill no-data patches narrower than this, with valid radar on both sides "
                        f"(default {MAX_GAP_M:g} m; 0 turns the fill off)")
    p.add_argument("--outdir", default="outputs", help="Parent folder for results (default: outputs)")
    return p


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.before_window = parse_window(*args.before, name="before")
        args.after_window = parse_window(*args.after, name="after")
    except ValueError as e:
        parser.error(str(e))
    return args


def load_project() -> str:
    from dotenv import load_dotenv

    load_dotenv(Path.cwd() / ".env")
    project = os.environ.get("EE_PROJECT", "").strip()
    if not project:
        sys.exit(
            "EE_PROJECT is not set. Create a .env file in this folder with the line\n"
            "  EE_PROJECT=<your Google Cloud project ID registered for Earth Engine>\n"
            "(see .env.example)."
        )
    return project


def init_earth_engine(project: str) -> None:
    import ee

    try:
        ee.Initialize(project=project)
    except Exception as e:  # missing or expired credentials surface as several exception types
        msg = str(e)
        if any(k in msg.lower() for k in ("authenticate", "credentials", "authorize", "invalid_grant")):
            sys.exit(
                "Earth Engine is not authenticated. Run this once, then try again:\n"
                "  .venv/bin/earthengine authenticate\n"
                f"(details: {msg})"
            )
        sys.exit(f"Could not start Earth Engine with project '{project}': {msg}")


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")


def run(args) -> dict:
    import ee
    from shapely.geometry import mapping, shape

    from . import area, earth, raster

    log = raster.log_stderr
    before: Window = args.before_window
    after: Window = args.after_window

    project = load_project()
    init_earth_engine(project)

    # 2. District
    log(f"Finding {args.district}, {args.state} in {earth.GAUL_LEVEL2} ...")
    try:
        district_ee = earth.find_district(args.state, args.district)
    except earth.DistrictNotFound as e:
        sys.exit(str(e))
    district_geojson = earth.get_info(district_ee, f"fetching the {args.district} boundary")
    district = shape(district_geojson)
    area.save_district(area.DATA_DIR / f"{slug(args.district)}_{slug(args.state)}_gaul2025.geojson",
                       district_geojson, args.state, args.district, earth.GAUL_LEVEL2)
    analysis = area.analysis_polygon(district, args.buffer_km)
    aoi = ee.Geometry(json.loads(json.dumps(mapping(analysis))), None, False)  # planar lon/lat, like the local polygon
    log(f"  analysis area = district + {args.buffer_km:g} km buffer")

    # 3. Images: pass, track and dates from the district (as in Week 1); slices for the analysis area
    log("Selecting Sentinel-1 images ...")
    s1_district = earth.s1_collection(district_ee)
    s1 = earth.s1_collection(aoi)
    try:
        district_sel, sel = earth.select_images_for_area(s1_district, s1, before, after)
    except earth.SelectionError as e:
        sys.exit(str(e))
    before_images, after_images = earth.selected_collections(s1, sel, before, after)
    earth.check_collections_match(before_images, after_images, sel)
    log(
        f"  pass {sel.orbit_pass}, track {sel.track}, before {sel.before_dates} "
        f"({len(sel.before_scenes)} slices), after {sel.after_dates} ({len(sel.after_scenes)} slices)"
    )

    # 4. Water layers, for the whole analysis area
    water_after, new_water = earth.water_layers(before_images, after_images, aoi)
    nodata = earth.no_data(before_images, after_images, aoi)
    image = earth.mask_image(water_after, new_water, nodata)

    # Download on a fixed 20 m grid covering the analysis area (same pixel lattice as Week 1)
    grid = raster.make_grid(analysis.bounds, OUTPUT_SCALE_M)
    inside = area.inside_mask(district, grid)

    out_dir = Path(args.outdir) / f"{slug(args.district)}_{sel.after_dates[0]}"
    out_dir.mkdir(parents=True, exist_ok=True)
    tile_dir = out_dir / "tiles" / "masks"  # kept until the masks are merged, so a rerun resumes
    key = json.dumps({"before": sorted(x.image_id for x in sel.before_scenes),
                      "after": sorted(x.image_id for x in sel.after_scenes),
                      "buffer_km": args.buffer_km, "version": __version__})
    log(f"Downloading masks ({grid.width}x{grid.height} px at {OUTPUT_SCALE_M} m) ...")
    tiles = raster.download_tiles(image, grid, tile_dir, log=log, key=key)
    bands = raster.merge_tiles(tiles, grid)
    raster.remove_tiles(tile_dir)
    nodata_px = bands == raster.NODATA
    if not np.array_equal(nodata_px[0], nodata_px[1]):
        raise RuntimeError("No-data pixels differ between water_after and new_water")
    seam_fill = fill_slice_seams(bands, grid, inside, args.seam_max_gap_m, log)
    bands = seam_fill.pop("bands")
    nodata_ha = area.mask_area_in_ha(bands[0], grid, inside, value=raster.NODATA)
    nodata_area_ha = raster.mask_area_ha(bands[0], grid, value=raster.NODATA)

    results = {}
    for i, name in enumerate(["water_after", "new_water"]):
        mask = bands[i]
        values = {int(v) for v in np.unique(mask)}
        if not values <= {0, 1, raster.NODATA}:
            raise RuntimeError(f"{name}: expected 0/1/{raster.NODATA} values, got {sorted(values)}")
        raster.write_mask(out_dir / f"{name}.tif", mask, grid)
        log(f"Polygonising {name} ...")
        gdf = raster.polygonise(mask, grid, MIN_POLYGON_HA)
        raster.write_geojson(gdf, out_dir / f"{name}.geojson")
        in_district = gdf.intersects(district)
        results[name] = {
            "area_ha": area.mask_area_in_ha(mask, grid, inside),
            "analysis_area_ha": raster.mask_area_ha(mask, grid),
            "polygon_area_ha": area.clip_polygons_area_ha(gdf[in_district], district),
            "polygon_count": int(in_district.sum()),
        }

    record = {
        "tool": "floodroute.flood",
        "version": __version__,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "radar estimate, not validated",
        "inputs": {
            "state": args.state,
            "district": args.district,
            "before": [before.start_str, before.end_str],
            "after": [after.start_str, after.end_str],
            "end_date_excluded": True,
        },
        "settings": {
            "boundaries": earth.GAUL_LEVEL2,
            "radar": f"{earth.S1_COLLECTION}, instrumentMode IW, {earth.POLARIZATION}, resolution_meters 10",
            "smoothing": f"focal_mean {earth.SMOOTH_RADIUS_M} m circle",
            "surface_water_rule": f"after < {earth.WATER_DB} dB",
            "new_water_rule": f"after / before > {earth.THRESHOLD}",
            "clean_up": {
                "remove_jrc_seasonality_gte": earth.PERMANENT_MONTHS,
                "keep_connected_pixels_gte": earth.MIN_CONNECTED_PX,
                "keep_srtm_slope_lt_deg": earth.MAX_SLOPE_DEG,
            },
            "output_scale_m": OUTPUT_SCALE_M,
            "output_crs": raster.CRS,
            "min_polygon_ha": MIN_POLYGON_HA,
            "area_method": f"pixel areas on the WGS84 ellipsoid ({raster.EQUAL_AREA_CRS})",
            "mask_values": {"0": "not water", "1": "water", str(raster.NODATA): "no radar data (before or after)"},
            "after_images_rule": "same pass and same relative orbit (track) as the before images",
            "analysis_buffer_km": args.buffer_km,
            "analysis_area": f"district polygon buffered by {args.buffer_km:g} km in {area.utm_crs(district)}",
            "statistics_area": "true district only: pixels whose centre is inside the district polygon; "
                               "polygon areas clipped to the district",
            "seam_fill": (
                f"no-data patches (8-connected) in which every pixel lies on a no-data run shorter than "
                f"{args.seam_max_gap_m:g} m with valid radar at both ends (E-W, N-S or diagonal) are filled "
                f"from the nearest valid pixel; other no-data (swath edges, wide gaps) stays {raster.NODATA}"
                if args.seam_max_gap_m > 0 else "off"),
            "selection_rule": "pass, track and dates chosen from images over the district (Week 1 rule); "
                              "every slice on that track and those dates over the analysis area is used",
        },
        "selection": {
            "pass": sel.orbit_pass,
            "track": sel.track,
            "before_dates": sel.before_dates,
            "after_dates": sel.after_dates,
            "before_window_used_utc": [
                datetime.fromtimestamp(sel.before_from_ms / 1000, timezone.utc).isoformat(),
                datetime.fromtimestamp(sel.before_to_ms / 1000, timezone.utc).isoformat(),
            ],
            "before_images": [s.image_id for s in sel.before_scenes],
            "after_images": [s.image_id for s in sel.after_scenes],
            "slices_added_for_buffer": sorted(
                {s.image_id for s in sel.before_scenes + sel.after_scenes}
                - {s.image_id for s in district_sel.before_scenes + district_sel.after_scenes}),
        },
        "grid": {
            "crs": raster.CRS,
            "transform": list(grid.transform)[:6],
            "width": grid.width,
            "height": grid.height,
            "download_tiles": len(tiles),
        },
        "areas_ha": {
            "surface_water_after": round(results["water_after"]["area_ha"], 1),
            "new_water": round(results["new_water"]["area_ha"], 1),
            "surface_water_after_in_polygons_gte_min": round(results["water_after"]["polygon_area_ha"], 1),
            "new_water_in_polygons_gte_min": round(results["new_water"]["polygon_area_ha"], 1),
            "no_radar_data": round(nodata_ha, 1),
            "district": round(float((inside.sum(axis=1) * raster.row_pixel_area_ha(grid)).sum()), 1),
        },
        "seam_fill": seam_fill,
        "analysis_area_ha": {
            "note": "whole buffered analysis area, for reference only",
            "surface_water_after": round(results["water_after"]["analysis_area_ha"], 1),
            "new_water": round(results["new_water"]["analysis_area_ha"], 1),
            "no_radar_data": round(nodata_area_ha, 1),
        },
        "polygon_counts_touching_district": {
            "surface_water_after": results["water_after"]["polygon_count"],
            "new_water": results["new_water"]["polygon_count"],
        },
        "files": ["water_after.tif", "new_water.tif", "water_after.geojson", "new_water.geojson", "run.json"],
    }
    (out_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    record["_out_dir"] = str(out_dir)
    return record


def fill_slice_seams(bands: np.ndarray, grid, inside: np.ndarray, max_gap_m: float, log) -> dict:
    """Fill thin slice seams in place of 255 (see seams.py) and describe what was filled and what is left."""
    from . import area, raster, seams

    nodata = bands[0] == raster.NODATA
    lat = grid.y0 - grid.height * grid.res / 2
    step = seams.pixel_size_m(grid.res, lat, raster.METRES_PER_DEGREE)
    if max_gap_m > 0:
        filled_bands, filled = seams.fill_seams(bands, raster.NODATA, step, max_gap_m)
    else:
        filled_bands, filled = bands, np.zeros(nodata.shape, bool)
    f8 = filled.astype("uint8")
    labels, n = seams.ndimage.label(filled, structure=seams.EIGHT)
    left = filled_bands[0] == raster.NODATA
    left_labels, n_left = seams.ndimage.label(left, structure=seams.EIGHT)
    patches = []
    if n_left:
        rows = raster.row_pixel_area_ha(grid)
        size_ha = seams.ndimage.sum(np.broadcast_to(rows[:, None], left.shape), left_labels, range(1, n_left + 1))
        boxes = seams.ndimage.find_objects(left_labels)
        for i in np.argsort(-size_ha)[:3]:
            sl = boxes[i]
            patches.append({
                "area_ha": round(float(size_ha[i]), 1),
                "bbox_lon_lat": [round(grid.x0 + sl[1].start * grid.res, 4),
                                 round(grid.y0 - sl[0].stop * grid.res, 4),
                                 round(grid.x0 + sl[1].stop * grid.res, 4),
                                 round(grid.y0 - sl[0].start * grid.res, 4)],
            })
    record = {
        "max_gap_m": max_gap_m,
        "pixel_size_m": [round(step[0], 2), round(step[1], 2)],
        "patches_filled": int(n),
        "filled_ha_district": round(area.mask_area_in_ha(f8, grid, inside), 1),
        "filled_ha_analysis_area": round(raster.mask_area_ha(f8, grid), 1),
        "no_data_before_fill_ha_district": round(area.mask_area_in_ha(nodata.astype("uint8"), grid, inside), 1),
        "no_data_patches_left": int(n_left),
        "largest_no_data_patches_left": patches,
        "bands": filled_bands,
    }
    log(f"  seam fill: {n} patches, {record['filled_ha_analysis_area']:,.1f} ha filled "
        f"({record['filled_ha_district']:,.1f} ha in the district); {n_left} no-data patches left")
    return record


def print_summary(rec: dict) -> None:
    sel, areas = rec["selection"], rec["areas_ha"]
    print(f"Pass:                       {sel['pass']}")
    print(f"Track:                      {sel['track']}")
    print(f"Before date:                {', '.join(sel['before_dates'])}")
    print(f"After date:                 {', '.join(sel['after_dates'])}")
    print(f"Surface water, after (ha):  {areas['surface_water_after']:,.0f}")
    print(f"New water (ha):             {areas['new_water']:,.0f}")
    print(f"No radar data (ha):         {areas['no_radar_data']:,.0f}  (saved as 255 in both tifs)")
    seam = rec["seam_fill"]
    print(f"Slice seams filled (ha):    {seam['filled_ha_district']:,.1f}  ({seam['patches_filled']} patches "
          f"in the analysis area)")
    print(f"(areas are inside the district only; masks cover the district + "
          f"{rec['settings']['analysis_buffer_km']:g} km)")
    print(f"Saved to:                   {rec['_out_dir']}/  (radar estimate, not validated)")


def main(argv=None) -> None:
    args = parse_args(argv)
    print_summary(run(args))


if __name__ == "__main__":
    main()
