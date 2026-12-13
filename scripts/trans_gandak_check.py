"""West Champaran: how much of the run's cut-off and long-detour count lies in the trans-Gandak blocks.

    docs/img/trans_gandak.png

The trans-Gandak blocks are the four blocks between the Gandak and the Uttar Pradesh border:
Piprasi, Madhubani, Bhitaha and Thakrahan (OSM spelling). Block boundaries are OpenStreetMap
administrative boundaries at admin level 6, read from the run's Geofabrik extracts. Each 100 m
building cell counts for the block its centre falls in; only buildings inside the district count,
as in summary.md.

Prints, for each building status, the buildings in the four blocks and their share of the district
total, and the block(s) holding the largest cut-off group. Then draws the map.

    .venv/bin/python scripts/trans_gandak_check.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import geopandas as gpd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from floodroute.area import district_polygon  # noqa: E402
from make_breach_figure import gandak_lines  # noqa: E402
from make_figures import OUTLINE, base_axes, finish, scale_bar  # noqa: E402

TRANS_GANDAK = ["Piprasi", "Madhubani", "Bhitaha", "Thakrahan"]
ADMIN_LEVEL = "6"
STATUS_ORDER = ["cut_off", "long_detour", "in_flood_water", "on_blocked_road", "no_road_route",
                "no_road_within_500m", "reachable"]
TG_FILL = "#fdd0a2"
CUT_OFF = "#d62d20"
DETOUR = "#f39c12"
LARGEST = "#67000d"
RIVER = "#2171b5"
CELL_MS = 1.2  # marker size for 100 m cells (points)


def admin_blocks(pbfs, district) -> gpd.GeoDataFrame:
    """OSM admin-level-6 boundaries with most of their area inside the district."""
    import osmium
    import shapely.wkb

    wkb = osmium.geom.WKBFactory()
    rows, seen = [], set()
    for pbf in pbfs:
        fp = (osmium.FileProcessor(str(pbf))
              .with_areas(osmium.filter.TagFilter(("boundary", "administrative")))
              .with_filter(osmium.filter.EntityFilter(osmium.osm.AREA)))
        for o in fp:
            if o.from_way() or o.tags.get("admin_level") != ADMIN_LEVEL or o.orig_id() in seen:
                continue
            try:
                geom = shapely.wkb.loads(wkb.create_multipolygon(o), hex=True)
            except Exception:  # an incomplete boundary at the edge of an extract
                continue
            if geom.intersects(district) and geom.intersection(district).area > 0.5 * geom.area:
                seen.add(o.orig_id())
                rows.append({"relation": o.orig_id(), "name": o.tags.get("name"), "geometry": geom})
    return gpd.GeoDataFrame(rows, crs="EPSG:4326")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--outputs", default="outputs/Pashchimi_Champaran_2026-09-29", type=Path)
    p.add_argument("--data-dir", default="data", type=Path)
    p.add_argument("--out", default="docs/img/trans_gandak.png", type=Path)
    a = p.parse_args(argv)

    run = json.loads((a.outputs / "run.json").read_text())
    district = district_polygon(run["inputs"]["state"], run["inputs"]["district"], a.data_dir)
    pbfs = [e["file"] for e in run["osm"]["extracts"]]
    blocks = admin_blocks(pbfs, district)
    missing = set(TRANS_GANDAK) - set(blocks["name"])
    if missing:
        raise SystemExit(f"Blocks not found in the OSM extract(s): {', '.join(sorted(missing))}")
    tg = blocks[blocks["name"].isin(TRANS_GANDAK)]
    utm = gpd.GeoSeries([district], crs="EPSG:4326").estimate_utm_crs()

    cells = gpd.read_file(a.outputs / "settlements.geojson")
    centres = cells.to_crs(utm).geometry.centroid.to_crs("EPSG:4326")
    joined = gpd.GeoDataFrame(cells.drop(columns="geometry"), geometry=centres, crs="EPSG:4326").sjoin(
        blocks[["name", "geometry"]], how="left", predicate="within")
    joined["trans_gandak"] = joined["name"].isin(TRANS_GANDAK)

    by = joined.groupby(["status", "trans_gandak"])["buildings_in_district"].sum().unstack(fill_value=0)
    print(f"Buildings in the district by status ({a.outputs.name}); trans-Gandak blocks = {', '.join(TRANS_GANDAK)}")
    print(f"  {'status':22s} {'district':>9s} {'in the 4 blocks':>16s}  share")
    for status in [s for s in STATUS_ORDER if s in by.index]:
        tot, inside = int(by.loc[status].sum()), int(by.loc[status].get(True, 0))
        print(f"  {status:22s} {tot:9,d} {inside:16,d}  {inside / tot:5.0%}" if tot else f"  {status:22s} 0")
    print(f"  {'all buildings':22s} {int(by.values.sum()):9,d} {int(by.get(True, 0).sum()):16,d}")

    largest = joined[joined["cut_off_cluster"] == 1]  # 0 = not cut off; 1 = largest cluster
    where = largest.groupby(largest["name"].fillna("(no block)"))["buildings_in_district"].sum()
    print(f"Largest cut-off group: {int(largest['buildings_in_district'].sum()):,} buildings in "
          f"{len(largest)} cells; by block: " + ", ".join(f"{k} {int(v):,}" for k, v in where.items()))

    # map
    bounds = tg.total_bounds
    pad = 0.08
    bounds = (bounds[0] - pad, bounds[1] - pad, bounds[2] + pad * 2.5, bounds[3] + pad)
    lat = (bounds[1] + bounds[3]) / 2
    main_g, _ = gandak_lines(pbfs, bounds)
    fig, ax = base_axes(bounds, lat)
    tg.plot(ax=ax, color=TG_FILL, edgecolor="#e6550d", lw=0.8)
    blocks[~blocks["name"].isin(TRANS_GANDAK)].boundary.plot(ax=ax, color="#aaaaaa", lw=0.5)
    in_district = cells[cells["buildings_in_district"] > 0]
    in_district[in_district["status"] == "long_detour"].plot(ax=ax, color=DETOUR, markersize=CELL_MS)
    in_district[in_district["status"] == "cut_off"].plot(ax=ax, color=CUT_OFF, markersize=CELL_MS)
    in_district[in_district["cut_off_cluster"] == 1].plot(ax=ax, color=LARGEST, markersize=CELL_MS)
    gpd.GeoSeries([district], crs="EPSG:4326").boundary.plot(ax=ax, color=OUTLINE, lw=0.9)
    main_g.plot(ax=ax, color=RIVER, lw=1.4)
    for _, r in blocks.iterrows():
        c = r.geometry.representative_point()
        if bounds[0] < c.x < bounds[2] and bounds[1] < c.y < bounds[3]:
            ax.text(c.x, c.y, r["name"], fontsize=7.5, ha="center", va="center", color="#333333",
                    weight="bold" if r["name"] in TRANS_GANDAK else "normal")
    scale_bar(ax, bounds, lat)
    ax.legend(handles=[
        Patch(color=TG_FILL, ec="#e6550d", label="Trans-Gandak blocks (OSM admin level 6)"),
        Patch(color=DETOUR, label="Long detour (dry route over 1.5x)"),
        Patch(color=CUT_OFF, label="Cut off from the base (Bettiah)"),
        Patch(color=LARGEST, label="Largest cut-off group"),
        Line2D([], [], color=RIVER, lw=1.6, label="Gandak (OSM)"),
    ], loc="upper right", fontsize=7.5, frameon=True, framealpha=0.95, edgecolor="#999999")
    finish(fig, ax, "West Champaran, 29 Sep 2026: cut-off and long-detour buildings and the trans-Gandak blocks",
           "100 m building cells from Google Open Buildings v3; blocks and rivers © OpenStreetMap contributors;\n"
           "contains modified Copernicus Sentinel data 2026. Radar estimate, not validated.", a.out)


if __name__ == "__main__":
    main()
