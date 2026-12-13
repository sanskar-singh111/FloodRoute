"""FloodRoute demo app: flood water and road access, one district at a time.

Reads only demo/<district>/ (no Earth Engine login, no network calls except the base map).
Every folder in demo/ with a demo.json (written by scripts/make_demo.py) is listed in the
district picker; Golaghat is the default.

    streamlit run app.py

The three large layers (water, new water, roads) are served as static files from
static/ (a link to demo/) and fetched once by the browser, so changing a layer or a
route does not resend them. If static/ is missing (for example a Windows clone
without symlinks), they are sent inline instead, which is slower but works.
"""

from __future__ import annotations

import gzip
import json
import math
from datetime import date
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st

ROOT = Path(__file__).resolve().parent
DEMO_ROOT = ROOT / "demo"
STATIC_ROOT = ROOT / "static"
DEFAULT_DISTRICT = "golaghat"
# pydeck turns plain strings into JS accessors; quoted strings are passed as values
PIXELS, METERS = '"pixels"', '"meters"'

# ---------------------------------------------------------------- colours (RGBA)

SURFACE = [107, 174, 214, 150]
NEW = [8, 81, 156, 200]
ROAD = {"open": [150, 150, 150, 200], "unknown": [230, 161, 23, 255], "likely_blocked": [214, 45, 32, 255]}
DRY_ROUTE = [20, 20, 20, 255]
NORMAL_ROUTE = [60, 130, 200, 170]

CELL_STATUSES = {
    # status: (label, colour, on by default)
    "in_flood_water": ("In flood water", [8, 48, 107], True),
    "on_blocked_road": ("On a blocked road", [127, 0, 0], True),
    "cut_off": ("Cut off", [227, 26, 28], True),
    "long_detour": ("Long detour (over 1.5x)", [253, 141, 60], True),
    "uses_unknown_roads": ("Route uses roads with no radar", [201, 164, 0], True),
    "reachable": ("Reachable", [65, 171, 93], False),
    "no_road_route": ("No road route even before the flood", [115, 115, 115], False),
    "no_road_within_500m": ("No mapped road within 500 m", [189, 189, 189], False),
}
PLACE_STATUS_LABEL = {
    "reachable": "Reachable",
    "long_detour": "Long detour",
    "cut_off": "Cut off",
    "no_road_route": "No road route",
    "skipped_far_from_road": "Not routed (more than 500 m from a road)",
}


# Map labels: dark text on a white box. character_set "auto" draws letters such as ā.
LABEL = dict(get_size=13, get_color=[20, 20, 20], get_pixel_offset=[0, -18], font_weight=600,
             background=True, get_background_color=[255, 255, 255, 235], background_padding=[4, 2],
             font_family='"Helvetica Neue, Arial, sans-serif"', character_set='"auto"')


def rgb(c) -> str:
    return f"rgb({c[0]},{c[1]},{c[2]})"


def day(iso: str, year: bool = True) -> str:
    """'2026-08-10' -> '10 Aug 2026' (or '10 Aug')."""
    d = date.fromisoformat(iso)
    return f"{d.day} {d:%b %Y}" if year else f"{d.day} {d:%b}"


# ---------------------------------------------------------------- data

@st.cache_data
def districts() -> dict[str, str]:
    """{folder: name shown} for every demo/<folder>/ with a demo.json, Golaghat first."""
    found = {d.name: json.loads((d / "demo.json").read_text())
             for d in sorted(DEMO_ROOT.iterdir()) if (d / "demo.json").is_file()}
    order = sorted(found, key=lambda k: (k != DEFAULT_DISTRICT, found[k]["name"]))
    return {k: f'{found[k]["name"]}, {found[k]["state"]}' for k in order}


@st.cache_data
def load_json(folder: str, name: str) -> dict:
    return json.loads((DEMO_ROOT / folder / name).read_text())


@st.cache_data
def load_cells(folder: str) -> pd.DataFrame:
    with gzip.open(DEMO_ROOT / folder / "settlements.csv.gz", "rt") as f:
        return pd.read_csv(f)


@st.cache_data
def load_routes(folder: str) -> dict:
    """{osm_id: {"dry": [paths], "normal": [paths]}}, each path a list of [lon, lat]."""
    out: dict = {}
    for f in load_json(folder, "routes.geojson")["features"]:
        p = f["properties"]
        out.setdefault(p["osm_id"], {"dry": [], "normal": []})[p["route"]].append(f["geometry"]["coordinates"])
    return out


def static_ok(folder: str) -> bool:
    return all((STATIC_ROOT / folder / n).is_file() for n in ("water.geojson", "new_water.geojson", "roads.geojson"))


def layer_data(folder: str, name: str):
    """URL fetched by the browser (cached), or the GeoJSON itself if static/ is missing."""
    return f"app/static/{folder}/{name}" if static_ok(folder) else load_json(folder, name)


def district_view(bounds) -> pdk.ViewState:
    """Centre on the district; zoom so its larger side fits (zoom 8.6 for Golaghat's ~1 degree)."""
    west, south, east, north = bounds
    lat = (south + north) / 2
    span = max(east - west, (north - south) / math.cos(math.radians(lat)) * 0.9)
    return pdk.ViewState(latitude=lat, longitude=(west + east) / 2, zoom=round(8.6 + math.log2(0.98 / span), 2))


def place_options(places: list[dict]) -> dict[str, dict]:
    names = [p["properties"]["name"] for p in places]
    opts = {}
    for f in sorted(places, key=lambda f: (f["properties"]["name"], f["properties"]["normal_km"] or 0)):
        p = f["properties"]
        if p["normal_km"] is None:
            label = f"{p['name']} ({p['place']}, not routed)"
        else:
            label = f"{p['name']} ({p['place']}, {p['normal_km']:.1f} km by road)"
        if names.count(p["name"]) > 1:
            lon, lat = f["geometry"]["coordinates"]
            label += f" near {lat:.3f}, {lon:.3f}"
        opts[label] = f
    return opts


# ---------------------------------------------------------------- page

st.set_page_config(page_title="FloodRoute", layout="wide")
choices = districts()
if not choices:
    st.error("No district data in demo/. Make some with scripts/make_demo.py.")
    st.stop()
folder = st.sidebar.selectbox("District", list(choices), format_func=choices.get, index=0)
meta = load_json(folder, "demo.json")
after_day, before_day = day(meta["after_date"]), day(meta["before_date"], year=False)

st.set_page_config(page_title=f"FloodRoute: {meta['name']}, {after_day}", layout="wide")
st.markdown(
    """
    <style>
    .block-container {padding-top: 2.2rem; padding-bottom: 1rem; max-width: 1500px;}
    h1 {font-size: 1.55rem !important; font-weight: 600 !important; margin-bottom: 0 !important;}
    .sub {color: #555; font-size: 0.95rem; margin-bottom: 0.8rem;}
    table.kv {border-collapse: collapse; width: 100%; font-size: 0.9rem; border: none !important;}
    table.kv tr {border: none !important; background: none !important;}
    table.kv td {padding: 4px 0 !important; border: none !important; border-bottom: 1px solid #e6e6e6 !important;
                 vertical-align: top;}
    table.kv td.v {text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; padding-left: 10px;}
    .sec {font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.04em; color: #666;
          margin: 1.1rem 0 0.3rem 0; font-weight: 600;}
    .note {font-size: 0.82rem; color: #555; line-height: 1.4;}
    .legend {font-size: 0.82rem; color: #333; line-height: 1.9;}
    .legend span.sw {display: inline-block; width: 14px; height: 10px; margin: 0 5px 0 0;
                     vertical-align: middle; border: 1px solid rgba(0,0,0,0.15);}
    .legend span.ln {display: inline-block; width: 18px; height: 0; margin: 0 5px 3px 0;
                     vertical-align: middle; border-top-style: solid;}
    .legend span.dot {display: inline-block; width: 9px; height: 9px; border-radius: 50%;
                      margin: 0 5px 0 0; vertical-align: middle;}
    .legend .item {margin-right: 14px; white-space: nowrap;}
    .footer {font-size: 0.78rem; color: #666; border-top: 1px solid #e0e0e0; margin-top: 1.2rem; padding-top: 0.6rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

run = load_json(folder, "run.json")
access = load_json(folder, "access.json")
sett = load_json(folder, "settlements.json")
acc = load_json(folder, "accuracy.json")
places = load_json(folder, "places.geojson")["features"]
base = access["base"]
base_name = meta["base_name"]
event = f"Flood event of {day(meta['event_date'])}. " if meta.get("event_date") else ""

st.markdown(f"<h1>FloodRoute: flood water and road access in {meta['name']}, {meta['state']}</h1>",
            unsafe_allow_html=True)
st.markdown(
    f'<div class="sub">{event}Sentinel-1 radar of {after_day}, compared with {day(meta["before_date"])}. '
    "Roads from OpenStreetMap, buildings from Google Open Buildings (mapped in 2023). "
    "Radar estimate, not checked on the ground.</div>",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- controls (sidebar)

with st.sidebar:
    st.markdown('<div class="sec">Layers</div>', unsafe_allow_html=True)
    show_water = st.checkbox("Surface water", True)
    show_new = st.checkbox(f"New water since {before_day}", True)
    show_roads = st.checkbox("Roads by status", True)
    show_cells = st.checkbox("Settlement cells by status", True)
    show_base = st.checkbox(f"Base ({base_name})", True)
    st.markdown('<div class="sec">Settlement cells to show</div>', unsafe_allow_html=True)
    cell_statuses = [
        s for s, (label, _, default) in CELL_STATUSES.items()
        if st.checkbox(label, default, key=f"cell_{s}", disabled=not show_cells)
    ] if show_cells else []
    st.markdown('<div class="note">Each cell is 100 m by 100 m and holds at least one building. '
                "Reachable cells are off by default to keep the map readable.</div>", unsafe_allow_html=True)

    st.markdown('<div class="sec">Route to a place</div>', unsafe_allow_html=True)
    opts = place_options(places)
    labels = ["(none)"] + list(opts)
    default = next((i for i, k in enumerate(labels)
                    if k in opts and opts[k]["properties"]["osm_id"] == meta.get("default_place")), 0)
    choice = st.selectbox("OSM village, hamlet or town", labels, index=default, key=f"place_{folder}")
    picked = opts.get(choice)

# ---------------------------------------------------------------- layers

layers = []
if show_water:
    layers.append(pdk.Layer("GeoJsonLayer", layer_data(folder, "water.geojson"), id="water", stroked=False,
                            filled=True, get_fill_color=SURFACE, pickable=True))
if show_new:
    layers.append(pdk.Layer("GeoJsonLayer", layer_data(folder, "new_water.geojson"), id="new_water", stroked=False,
                            filled=True, get_fill_color=NEW, pickable=True))
if cell_statuses:
    cells = load_cells(folder)
    for s in cell_statuses:
        label, colour, _ = CELL_STATUSES[s]
        d = cells[cells["status"] == s]
        if d.empty:  # e.g. no cell whose dry route uses roads with no radar data
            continue
        many = s in ("reachable", "no_road_within_500m", "no_road_route")
        if many:  # positions only: keeps the page light
            data = d[["lon", "lat"]]
        else:
            tip = (f"<b>{label}</b><br>" + d["buildings"].astype(str) + " buildings (2023)"
                   + d["normal_km"].map(lambda v: "" if pd.isna(v) else f"<br>Normally {v:.1f} km by road")
                   + d["dry_km"].map(lambda v: "" if pd.isna(v) else f", dry route {v:.1f} km")
                   + d["nearest_place"].map(lambda v: "" if pd.isna(v) else f"<br>Nearest OSM place: {v}"))
            data = d[["lon", "lat"]].assign(tip=tip.values)
        layers.append(pdk.Layer("ScatterplotLayer", data, id=f"cells_{s}", get_position=["lon", "lat"],
                                get_fill_color=colour + [200], get_radius=40, radius_units=METERS,
                                radius_min_pixels=1.5, pickable=not many))
if show_roads:
    color = (f"properties.status == 'likely_blocked' ? {ROAD['likely_blocked']} : "
             f"properties.status == 'unknown' ? {ROAD['unknown']} : {ROAD['open']}")
    width = "properties.status == 'open' ? 1 : 3"
    layers.append(pdk.Layer("GeoJsonLayer", layer_data(folder, "roads.geojson"), id="roads", stroked=True,
                            filled=False, get_line_color=color, get_line_width=width,
                            line_width_units=PIXELS, line_width_min_pixels=0.5, pickable=True))

view = district_view(meta["bounds"])
route_info = None
if picked is not None:
    p = picked["properties"]
    lon, lat = picked["geometry"]["coordinates"]
    r = load_routes(folder).get(p["osm_id"], {"dry": [], "normal": []})
    if r["normal"]:
        layers.append(pdk.Layer("PathLayer", [{"path": x, "tip": "Normal route"} for x in r["normal"]],
                                id="route_normal", get_path="path", get_color=NORMAL_ROUTE, get_width=7,
                                width_units=PIXELS, cap_rounded=True, joint_rounded=True, pickable=True))
    if r["dry"]:
        layers.append(pdk.Layer("PathLayer", [{"path": x, "tip": "Dry route"} for x in r["dry"]],
                                id="route_dry", get_path="path", get_color=DRY_ROUTE, get_width=3,
                                width_units=PIXELS, cap_rounded=True, joint_rounded=True, pickable=True))
    pts = [pt for path in r["normal"] + r["dry"] for pt in path] + [[lon, lat], [base["lon"], base["lat"]]]
    view = pdk.data_utils.compute_view(pts, view_proportion=1)
    view.zoom = max(min(view.zoom - 0.3, 13), 8)
    layers.append(pdk.Layer("ScatterplotLayer", [{"p": [lon, lat], "tip": p["name"]}], id="place",
                            get_position="p", get_fill_color=[255, 255, 255], get_line_color=[20, 20, 20],
                            stroked=True, line_width_min_pixels=2, get_radius=7, radius_units=PIXELS,
                            pickable=True))
    layers.append(pdk.Layer("TextLayer", [{"p": [lon, lat], "t": p["name"]}], id="place_label",
                            get_position="p", get_text="t", **LABEL))
    route_info = p

if show_base:
    layers.append(pdk.Layer("ScatterplotLayer", [{"p": [base["lon"], base["lat"]], "tip": f"Base: {base_name}"}],
                            id="base", get_position="p", get_fill_color=[20, 20, 20], get_line_color=[255, 255, 255],
                            stroked=True, line_width_min_pixels=2, get_radius=7, radius_units=PIXELS,
                            pickable=True))
    layers.append(pdk.Layer("TextLayer", [{"p": [base["lon"], base["lat"]], "t": "Base"}], id="base_label",
                            get_position="p", get_text="t", **LABEL))

district = load_json(folder, "district.geojson")
layers.insert(0, pdk.Layer("GeoJsonLayer", district, id="district", stroked=True, filled=False,
                           get_line_color=[40, 40, 40, 220], get_line_width=1.5, line_width_units=PIXELS))

deck = pdk.Deck(
    layers=layers,
    initial_view_state=view,
    map_provider="carto",
    map_style="light",
    tooltip={"html": "{tip}", "style": {"backgroundColor": "white", "color": "#222", "fontSize": "12px",
                                        "border": "1px solid #ccc", "padding": "6px"}},
)

# ---------------------------------------------------------------- layout

col_map, col_side = st.columns([2.6, 1], gap="medium")

with col_map:
    st.pydeck_chart(deck, height=640, width="stretch")

    def item(html: str) -> str:
        return f'<span class="item">{html}</span>'

    legend = [
        item(f'<span class="sw" style="background:{rgb(SURFACE)}"></span>Surface water'),
        item(f'<span class="sw" style="background:{rgb(NEW)}"></span>New water'),
        item(f'<span class="ln" style="border-top-width:3px;border-color:{rgb(ROAD["likely_blocked"])}"></span>Road likely blocked'),
        item(f'<span class="ln" style="border-top-width:3px;border-color:{rgb(ROAD["unknown"])}"></span>Road, no radar data'),
        item(f'<span class="ln" style="border-top-width:1px;border-color:{rgb(ROAD["open"])}"></span>Road open'),
        item(f'<span class="ln" style="border-top-width:3px;border-color:{rgb(DRY_ROUTE)}"></span>Dry route'),
        item(f'<span class="ln" style="border-top-width:6px;border-color:{rgb(NORMAL_ROUTE)}"></span>Normal route'),
        item('<span class="ln" style="border-top-width:1.5px;border-color:#282828"></span>District boundary'),
    ]
    cell_legend = [item(f'<span class="dot" style="background:{rgb(c)}"></span>{label}')
                   for s, (label, c, _) in CELL_STATUSES.items() if s in cell_statuses]
    st.markdown(f'<div class="legend">{"".join(legend)}</div>', unsafe_allow_html=True)
    if cell_legend:
        st.markdown(f'<div class="legend"><b>Settlement cells:</b> {"".join(cell_legend)}</div>',
                    unsafe_allow_html=True)

    t, g = acc["test"], acc.get("golaghat_chips")
    st.markdown('<div class="sec">Accuracy of the water map</div>', unsafe_allow_html=True)
    if g:
        local = (f'on the 11 chips that touch Golaghat (2016), precision {g["precision"]:.2f} / '
                 f'recall {g["recall"]:.2f}. <b>Conservative estimate, likely an undercount:</b> the radar misses '
                 "about 4 in 10 water pixels here")
    else:
        local = ("not scored in this district. <b>Treat it as a conservative estimate, likely an undercount:</b> "
                 "around Golaghat the radar missed about 4 in 10 water pixels")
    st.markdown(
        f'<div class="note">Scored on hand-labelled Sen1Floods11 chips: test IoU {t["iou"]:.2f}; {local}, '
        "and buildings built after 2023 are not counted.</div>",
        unsafe_allow_html=True,
    )

with col_side:
    if route_info is not None:
        p = route_info
        st.markdown(f'<div class="sec" style="margin-top:0">Route to {p["name"]}</div>', unsafe_allow_html=True)
        rows = [("Status", PLACE_STATUS_LABEL.get(p["status"], p["status"]))]
        if p["normal_km"] is not None:
            rows.append(("Normal route", f'{p["normal_km"]:.1f} km'))
            if p["dry_km"] is not None:
                rows.append(("Dry route", f'{p["dry_km"]:.1f} km'))
                rows.append(("Dry / normal", f'{p["dry_km"] / p["normal_km"]:.2f}x' if p["normal_km"] else "1.00x"))
            else:
                rows.append(("Dry route", "none"))
        if p["route_uses_unknown_roads"]:
            rows.append(("Note", "uses roads with no radar data"))
        st.markdown('<table class="kv">' + "".join(f'<tr><td>{k}</td><td class="v">{v}</td></tr>' for k, v in rows)
                    + "</table>", unsafe_allow_html=True)
        st.markdown(f'<div class="note">From the base ({base_name}), shortest by length. '
                    "The dry route avoids every road marked likely blocked.</div>", unsafe_allow_html=True)

    ha = run["areas_ha"]
    km = access["roads"]["all_roads_km"]
    main_km = access["roads"]["main_roads_km"]
    b = sett["buildings_in_district"]["by_status"]
    total_b = sett["buildings_in_district"]["total"]
    top = sett["largest_cut_off_cluster"]

    def table(rows):
        return '<table class="kv">' + "".join(f'<tr><td>{k}</td><td class="v">{v}</td></tr>' for k, v in rows) + "</table>"

    st.markdown('<div class="sec">Water, inside the district</div>', unsafe_allow_html=True)
    st.markdown(table([
        (f"Surface water on {day(meta['after_date'], year=False)}", f"{ha['surface_water_after']:,.0f} ha"),
        (f"New water since {before_day}", f"{ha['new_water']:,.0f} ha"),
        ("No radar data", f"{ha['no_radar_data']:,.0f} ha ({ha['no_radar_data'] / ha['district']:.1%})"),
    ]), unsafe_allow_html=True)

    st.markdown('<div class="sec">Roads, inside the district</div>', unsafe_allow_html=True)
    st.markdown(table([
        ("Likely blocked", f"{km['likely_blocked']:,.0f} of {km['total']:,.0f} km ({km['likely_blocked'] / km['total']:.1%})"),
        ("Main roads likely blocked", f"{main_km['likely_blocked']:,.0f} of {main_km['total']:,.0f} km"),
    ]), unsafe_allow_html=True)

    st.markdown('<div class="sec">Buildings, inside the district</div>', unsafe_allow_html=True)
    st.markdown(table([
        ("In flood water", f"{b['in_flood_water']:,}"),
        ("Cut off from the base", f"{b['cut_off']:,}"),
        ("On a flooded road, side unknown", f"{b['on_blocked_road']:,}"),
        ("Long detour (dry route over 1.5x)", f"{b['long_detour']:,}"),
        ("All buildings (Open Buildings, 2023)", f"{total_b:,}"),
    ]), unsafe_allow_html=True)
    if top:
        n_roads = top["sealed_by_likely_blocked_roads"]
        group = (f'The largest cut-off group has {top["buildings_in_district"]:,} buildings near '
                 f'{top["centre_lat"]:.3f}, {top["centre_lon"]:.3f}, sealed by {n_roads} flooded '
                 f'road{"" if n_roads == 1 else "s"}.')
    else:
        group = "No building is cut off from the base."
    st.markdown(f'<div class="note">"Side unknown": the building joins its road inside the water, so the tool '
                f'cannot tell which side it is on. {group}</div>', unsafe_allow_html=True)

st.markdown(
    """
    <div class="footer">
    FAO GAUL 2025 (CC BY 4.0), district outline simplified.
    &nbsp;|&nbsp; Google Open Buildings v3 (CC BY 4.0), aggregated to a 100 m building-count grid.
    &nbsp;|&nbsp; © OpenStreetMap contributors (ODbL), roads and places, simplified and with flood status added.
    &nbsp;|&nbsp; Contains modified Copernicus Sentinel data 2026.
    &nbsp;|&nbsp; JRC Global Surface Water and SRTM, used in processing.
    &nbsp;|&nbsp; Sen1Floods11 (Bonafilia et al. 2020), used for scoring only, no data redistributed.
    &nbsp;|&nbsp; Base map © CARTO, map data © OpenStreetMap contributors.
    <br>FloodRoute by Sanskar Singh. Radar estimates, not validated on the ground.
    </div>
    """,
    unsafe_allow_html=True,
)
