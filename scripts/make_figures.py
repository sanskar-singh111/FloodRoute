"""Make the three example images in docs/img/ from the Golaghat outputs.

    golaghat_radar.png   Sentinel-1 VH backscatter on the after date (the pipeline input)
    golaghat_water.png   surface water and new water masks (water_after.tif, new_water.tif)
    golaghat_roads.png   OSM roads coloured by status (roads.geojson)

The radar is not saved by the pipeline, so it is downloaded once from Earth Engine
(the same after images as run.json, VH, 60 m) and cached as vh_after_60m.tif in the
output folder. The other two images need no Earth Engine login.

    .venv/bin/python scripts/make_figures.py [--outputs outputs/Golaghat_2026-08-10]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from rasterio.features import geometry_mask  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from floodroute.area import analysis_polygon, district_polygon  # noqa: E402

COARSE = 3  # 20 m mask grid x 3 = 60 m radar grid

GREY_BG = "#f4f4f2"
SURFACE = "#6baed6"
NEW = "#08519c"
NODATA = "#c8c8c8"
OPEN = "#9a9a9a"
UNKNOWN = "#e6a117"
BLOCKED = "#d62d20"
OUTLINE = "#333333"


def coarse_grid(run: dict):
    from floodroute.raster import Grid

    res, _, x0, _, _, y0 = run["grid"]["transform"]
    w, h = run["grid"]["width"], run["grid"]["height"]
    return Grid(x0, y0, res * COARSE, math.ceil(w / COARSE), math.ceil(h / COARSE))


def fetch_radar(run: dict, analysis, path: Path) -> None:
    """VH dB of the after mosaic over the analysis area, 0 where there is no radar."""
    import ee
    from dotenv import load_dotenv

    from floodroute.area import to_geojson_geometry
    from floodroute.raster import download_tiles, merge_tiles, remove_tiles

    load_dotenv(ROOT / ".env")
    ee.Initialize(project=os.environ["EE_PROJECT"])
    ids = [f"COPERNICUS/S1_GRD/{i}" for i in run["selection"]["after_images"]]
    aoi = ee.Geometry(to_geojson_geometry(analysis))
    img = ee.ImageCollection([ee.Image(i) for i in ids]).mosaic().select("VH").clip(aoi).toFloat().unmask(0)
    grid = coarse_grid(run)
    tile_dir = path.parent / "tiles" / "vh"
    tiles = download_tiles(img, grid, tile_dir, log=lambda m: print(m, file=sys.stderr), key=json.dumps(ids))
    arr = merge_tiles(tiles, grid)[0]
    remove_tiles(tile_dir)
    with rasterio.open(path, "w", driver="GTiff", width=grid.width, height=grid.height, count=1,
                       dtype="float32", crs=grid.crs, transform=grid.transform, compress="deflate",
                       nodata=0) as dst:
        dst.write(arr.astype("float32"), 1)


def base_axes(bounds, lat):
    west, south, east, north = bounds
    aspect = 1 / math.cos(math.radians(lat))
    width_in = 8.0
    height_in = width_in * (north - south) * aspect / (east - west) + 0.9
    fig, ax = plt.subplots(figsize=(width_in, height_in), dpi=150)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.07)
    ax.set_xlim(west, east)
    ax.set_ylim(south, north)
    ax.set_aspect(aspect)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#999999")
        s.set_linewidth(0.6)
    return fig, ax


def scale_bar(ax, bounds, lat, km=10, color="#222222"):
    west, south, east, north = bounds
    deg = km / (111.32 * math.cos(math.radians(lat)))
    x0 = west + 0.04 * (east - west)
    y0 = south + 0.035 * (north - south)
    ax.plot([x0, x0 + deg], [y0, y0], color=color, lw=2.2, solid_capstyle="butt")
    ax.text(x0 + deg / 2, y0 + 0.012 * (north - south), f"{km} km", ha="center", va="bottom",
            fontsize=8, color=color)


def finish(fig, ax, title, credit, path):
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title(title, fontsize=11, loc="left", color="#222222")
    fig.text(0.01, 0.015, credit, fontsize=7, color="#555555", ha="left")
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB)")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--outputs", default="outputs/Golaghat_2026-08-10", type=Path)
    p.add_argument("--data-dir", default="data", type=Path)
    p.add_argument("--out-dir", default="docs/img", type=Path)
    a = p.parse_args(argv)

    out = a.outputs
    run = json.loads((out / "run.json").read_text())
    acc = json.loads((out / "access.json").read_text())
    state, district_name = run["inputs"]["state"], run["inputs"]["district"]
    after = run["selection"]["after_dates"][0]
    before = run["selection"]["before_dates"][0]
    district = district_polygon(state, district_name, a.data_dir)
    analysis = analysis_polygon(district, run["settings"]["analysis_buffer_km"])
    bounds = analysis.bounds
    lat = (bounds[1] + bounds[3]) / 2
    outline = gpd.GeoSeries([district], crs="EPSG:4326")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    after_txt = f"{int(after[8:])} Aug {after[:4]}"
    before_txt = f"{int(before[8:])} Jul {before[:4]}"

    with rasterio.open(out / "water_after.tif") as src:
        water = src.read(1)
        tb = src.bounds
        water_transform = src.transform
    with rasterio.open(out / "new_water.tif") as src:
        new = src.read(1)
    extent = (tb.left, tb.right, tb.bottom, tb.top)

    # 1. Radar
    vh_path = out / "vh_after_60m.tif"
    if not vh_path.exists():
        fetch_radar(run, analysis, vh_path)
    with rasterio.open(vh_path) as src:
        vh = src.read(1)
        vb = src.bounds
    vh = np.where(vh == 0, np.nan, vh)
    fig, ax = base_axes(bounds, lat)
    ax.set_facecolor("white")
    cmap = plt.get_cmap("gray").copy()
    cmap.set_bad("white")
    im = ax.imshow(vh, cmap=cmap, vmin=-27, vmax=-8, extent=(vb.left, vb.right, vb.bottom, vb.top),
                   interpolation="antialiased")
    outline.boundary.plot(ax=ax, color="#f2b705", lw=0.9)
    scale_bar(ax, bounds, lat, color="#222222")
    cax = fig.add_axes([0.70, 0.105, 0.25, 0.012])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("VH backscatter (dB); dark = smooth, often water", fontsize=7)
    cb.ax.tick_params(labelsize=7)
    finish(fig, ax, f"Sentinel-1 VH radar, {after_txt} ({district_name} outlined, plus 5 km)",
           "Contains modified Copernicus Sentinel data 2026. 60 m display resolution.",
           a.out_dir / "golaghat_radar.png")

    # 2. Water masks
    img = np.zeros(water.shape, dtype=np.uint8)  # 0 background
    img[water == 1] = 1
    img[new == 1] = 2
    img[water == 255] = 3
    outside = geometry_mask([analysis], out_shape=water.shape, transform=water_transform)
    img = np.ma.masked_array(img, mask=outside)
    cmap = ListedColormap([GREY_BG, SURFACE, NEW, NODATA])
    fig, ax = base_axes(bounds, lat)
    ax.imshow(img, cmap=cmap, vmin=-0.5, vmax=3.5, extent=extent, interpolation="nearest")
    outline.boundary.plot(ax=ax, color=OUTLINE, lw=0.8)
    scale_bar(ax, bounds, lat)
    ha = run["areas_ha"]
    ax.legend(handles=[
        Patch(color=SURFACE, label=f"Surface water on {after_txt}: {ha['surface_water_after']:,.0f} ha"),
        Patch(color=NEW, label=f"New water since {before_txt}: {ha['new_water']:,.0f} ha"),
        Patch(color=NODATA, label="No radar data (swath edge)"),
    ], loc="lower right", fontsize=7.5, frameon=True, framealpha=0.95, edgecolor="#999999",
        title="Inside the district", title_fontsize=7.5)
    finish(fig, ax, f"Water mask, {after_txt} (permanent water removed)",
           "Contains modified Copernicus Sentinel data 2026. Radar estimate, not validated on the ground.",
           a.out_dir / "golaghat_water.png")

    # 3. Roads by status
    roads = gpd.read_file(out / "roads.geojson")
    wet = np.where(water == 1, 1, 0).astype(float)
    wet[wet == 0] = np.nan
    fig, ax = base_axes(bounds, lat)
    ax.set_facecolor("white")
    ax.imshow(wet, cmap=ListedColormap(["#cfe1f2"]), extent=extent, interpolation="nearest")
    styles = [("open", OPEN, 0.25), ("unknown", UNKNOWN, 0.9), ("likely_blocked", BLOCKED, 1.3)]
    for status, color, lw in styles:
        roads[roads["status"] == status].plot(ax=ax, color=color, linewidth=lw)
    outline.boundary.plot(ax=ax, color=OUTLINE, lw=0.8)
    b = acc["base"]
    ax.plot(b["lon"], b["lat"], marker="s", ms=6, color="black", mec="white", mew=0.8)
    ax.annotate("Base (Golaghat town)", (b["lon"], b["lat"]), xytext=(6, 6), textcoords="offset points",
                fontsize=7.5, color="#111111")
    scale_bar(ax, bounds, lat)
    km = acc["roads"]["all_roads_km"]
    ax.legend(handles=[
        Line2D([], [], color=BLOCKED, lw=2, label=f"Likely blocked: {km['likely_blocked']:,.0f} km"),
        Line2D([], [], color=UNKNOWN, lw=2, label=f"No radar data: {km['unknown']:,.0f} km"),
        Line2D([], [], color=OPEN, lw=1.2, label=f"Open: {km['open']:,.0f} km"),
        Patch(color="#cfe1f2", label="Surface water"),
    ], loc="lower right", fontsize=7.5, frameon=True, framealpha=0.95, edgecolor="#999999",
        title="Roads inside the district", title_fontsize=7.5)
    finish(fig, ax, f"Roads by status, {after_txt}",
           "Roads (c) OpenStreetMap contributors (ODbL). Contains modified Copernicus Sentinel data 2026.",
           a.out_dir / "golaghat_roads.png")


if __name__ == "__main__":
    main()
