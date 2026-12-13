"""West Champaran: new water on 29 Sep 2026 with the Gandak and the two embankment breach points.

    docs/img/west_champaran_new_water.png

Also prints the share of the district's new water within 3 km of the Gandak and further away.
The Gandak is read from the local Geofabrik extracts (waterway=river). "Main Gandak" is the ways
named "Gandak" or "Gandak River"; the Burhi Gandak and the Chhoti (Small) Gandak, also matched by
"name contains Gandak", are separate rivers and are drawn and counted separately.

The breach points are village centres from Google Maps, not the exact breach locations.

    .venv/bin/python scripts/make_breach_figure.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from rasterio.features import geometry_mask
from shapely.geometry import LineString

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from floodroute.area import analysis_polygon, district_polygon  # noqa: E402
from make_figures import GREY_BG, NEW, OUTLINE, base_axes, finish, scale_bar  # noqa: E402

BREACHES = {  # village centres (Google Maps), not the exact breach points
    "Khairatwa (Bagaha-1)": (27.06127705565862, 84.16767015284493),
    "Phuliyakhad (Bairia)": (26.6869, 84.4651),
}
MAIN_NAMES = {"gandak", "gandak river"}
NEAR_KM = 3.0
RIVER = "#e6550d"
OTHER_RIVER = "#fdae6b"


def gandak_lines(pbfs, bounds):
    """(main Gandak, other rivers whose name contains Gandak) as GeoSeries of lines in EPSG:4326."""
    import osmium
    import shapely

    box = shapely.box(*bounds)
    main, other, seen = [], [], set()
    for pbf in pbfs:
        fp = (osmium.FileProcessor(str(pbf), osmium.osm.NODE | osmium.osm.WAY).with_locations()
              .with_filter(osmium.filter.TagFilter(("waterway", "river"))))
        for w in fp:
            if not w.is_way() or w.id in seen:
                continue
            names = [w.tags.get("name") or "", w.tags.get("name:en") or ""]
            if not any("gandak" in n.lower() for n in names):
                continue
            pts = [(n.location.lon, n.location.lat) for n in w.nodes if n.location.valid()]
            if len(pts) < 2 or not LineString(pts).intersects(box):
                continue
            seen.add(w.id)
            (main if any(n.lower() in MAIN_NAMES for n in names) else other).append(LineString(pts))
    return gpd.GeoSeries(main, crs="EPSG:4326"), gpd.GeoSeries(other, crs="EPSG:4326")


def share_near(new, transform, district, lines, utm, km):
    """(ha within km of the lines, ha further away), new water inside the district only."""
    near_poly = lines.to_crs(utm).buffer(km * 1000).union_all()
    near_poly = gpd.GeoSeries([near_poly], crs=utm).to_crs("EPSG:4326").iloc[0]
    in_district = ~geometry_mask([district], out_shape=new.shape, transform=transform)
    near = ~geometry_mask([near_poly], out_shape=new.shape, transform=transform)
    rows = np.arange(new.shape[0])
    lat = transform.f + (rows + 0.5) * transform.e
    px_ha = abs(transform.a * transform.e) * 111_320 ** 2 * np.cos(np.radians(lat)) / 1e4  # per row
    wet = (new == 1) & in_district
    ha = lambda m: float((m.sum(axis=1) * px_ha).sum())  # noqa: E731
    return ha(wet & near), ha(wet & ~near)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--outputs", default="outputs/Pashchimi_Champaran_2026-09-29", type=Path)
    p.add_argument("--data-dir", default="data", type=Path)
    p.add_argument("--out", default="docs/img/west_champaran_new_water.png", type=Path)
    a = p.parse_args(argv)

    run = json.loads((a.outputs / "run.json").read_text())
    state, name = run["inputs"]["state"], run["inputs"]["district"]
    after, before = run["selection"]["after_dates"][0], run["selection"]["before_dates"][0]
    district = district_polygon(state, name, a.data_dir)
    analysis = analysis_polygon(district, run["settings"]["analysis_buffer_km"])
    bounds = analysis.bounds
    lat = (bounds[1] + bounds[3]) / 2
    utm = gpd.GeoSeries([district], crs="EPSG:4326").estimate_utm_crs()

    with rasterio.open(a.outputs / "new_water.tif") as src:
        new = src.read(1)
        transform, tb = src.transform, src.bounds

    pbfs = [e["file"] for e in run["osm"]["extracts"]]
    main_g, other_g = gandak_lines(pbfs, bounds)
    near_main, far_main = share_near(new, transform, district, main_g, utm, NEAR_KM)
    near_all, far_all = share_near(new, transform, district, gpd.GeoSeries([*main_g, *other_g], crs="EPSG:4326"),
                                   utm, NEAR_KM)
    total = near_main + far_main
    print(f"New water in the district on {after}: {total:,.0f} ha (run.json: {run['areas_ha']['new_water']:,.0f} ha)")
    print(f"  within {NEAR_KM:g} km of the main Gandak:   {near_main:,.0f} ha ({near_main / total:.0%}); "
          f"further away: {far_main:,.0f} ha ({far_main / total:.0%})")
    print(f"  within {NEAR_KM:g} km of any 'Gandak' river: {near_all:,.0f} ha ({near_all / total:.0%}); "
          f"further away: {far_all:,.0f} ha ({far_all / total:.0%})")

    img = np.zeros(new.shape, dtype=np.uint8)
    img[new == 1] = 1
    outside = geometry_mask([analysis], out_shape=new.shape, transform=transform)
    img = np.ma.masked_array(img, mask=outside)
    fig, ax = base_axes(bounds, lat)
    ax.imshow(img, cmap=ListedColormap([GREY_BG, NEW]), vmin=-0.5, vmax=1.5,
              extent=(tb.left, tb.right, tb.bottom, tb.top), interpolation="nearest")
    gpd.GeoSeries([district], crs="EPSG:4326").boundary.plot(ax=ax, color=OUTLINE, lw=0.8)
    if len(other_g):
        other_g.plot(ax=ax, color=OTHER_RIVER, lw=1.0)
    main_g.plot(ax=ax, color=RIVER, lw=1.4)
    for label, (plat, plon) in BREACHES.items():
        ax.plot(plon, plat, marker="X", ms=10, color="#d62d20", mec="white", mew=1.2, zorder=5)
        ax.annotate(label, (plon, plat), xytext=(8, 6), textcoords="offset points", fontsize=8, weight="bold",
                    color="#222222", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85), zorder=6)
    scale_bar(ax, bounds, lat)
    d = lambda s: f"{int(s[8:])} {['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][int(s[5:7]) - 1]}"  # noqa: E731,E501
    ax.legend(handles=[
        Patch(color=NEW, label=f"New water since {d(before)}: {total:,.0f} ha in the district"),
        Line2D([], [], color=RIVER, lw=1.6, label=f"Gandak (OSM): {near_main / total:.0%} of the new water within {NEAR_KM:g} km"),
        Line2D([], [], color=OTHER_RIVER, lw=1.2, label="Burhi / Chhoti Gandak (other rivers)"),
        Line2D([], [], marker="X", ls="", ms=8, color="#d62d20", mec="white", label="Embankment breach, 28-29 Sep (village centre)"),
    ], loc="upper right", fontsize=7.5, frameon=True, framealpha=0.95, edgecolor="#999999")
    finish(fig, ax, f"West Champaran: new water on {d(after)} {after[:4]}, hours after the Gandak breaches",
           "Contains modified Copernicus Sentinel data 2026; rivers © OpenStreetMap contributors. "
           "Radar estimate, not validated on the ground.", a.out)


if __name__ == "__main__":
    main()
