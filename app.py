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

st.set_page_config(page_title="FloodRoute", layout="wide", initial_sidebar_state="auto")
choices = districts()
if not choices:
    st.error("No district data in demo/. Make some with scripts/make_demo.py.")
    st.stop()

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.6rem; padding-bottom: 1rem; max-width: 1500px;}
    @media (max-width: 640px) {.block-container {padding-top: 3.4rem;}}
    .brand {font-size: 0.78rem; font-weight: 700; letter-spacing: 0.09em; text-transform: uppercase;
            color: #1f5f99; margin-bottom: 0.15rem;}
    h1 {font-size: 1.6rem !important; font-weight: 650 !important; margin: 0 !important; padding: 0 !important;
        line-height: 1.25 !important;}
    .meta {color: #555; font-size: 0.9rem; margin: 0.35rem 0 0.2rem 0; line-height: 1.6;}
    .meta span {white-space: nowrap;}
    .meta span + span:before {content: "·"; margin: 0 8px; color: #b0b0b0;}
    @media (max-width: 640px) {.meta span {display: block;} .meta span + span:before {content: none;}}
    .tiles {display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 0.9rem 0 1.1rem 0;}
    @media (max-width: 820px) {.tiles {grid-template-columns: repeat(2, minmax(0, 1fr));}}
    .tile {background: #fff; border: 1px solid #e3e5e8; border-radius: 6px; padding: 11px 14px 12px 14px;}
    .tile .tl {font-size: 0.74rem; color: #555; text-transform: uppercase; letter-spacing: 0.05em; font-weight: 600;}
    .tile .tv {font-size: 1.75rem; font-weight: 650; color: #1d1d1f; font-variant-numeric: tabular-nums;
               line-height: 1.2; margin-top: 3px;}
    .tile .tv small {font-size: 1rem; font-weight: 600; color: #444; margin-left: 3px;}
    .tile .ts {font-size: 0.82rem; color: #666; margin-top: 2px;}
    table.kv {border-collapse: collapse; width: 100%; font-size: 0.9rem; border: none !important;}
    table.kv tr {border: none !important; background: none !important;}
    table.kv td {padding: 5px 0 !important; border: none !important; border-bottom: 1px solid #e6e6e6 !important;
                 vertical-align: top;}
    table.kv td.v {text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; padding-left: 10px;}
    .sec {font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; color: #666;
          margin: 1.0rem 0 0.3rem 0; font-weight: 600;}
    .note {font-size: 0.84rem; color: #555; line-height: 1.45;}
    .place {font-size: 1.15rem; font-weight: 650; margin: 0.4rem 0 0.35rem 0;}
    .badge {display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 0.78rem; font-weight: 600;
            color: #fff; letter-spacing: 0.02em;}
    .bars {display: grid; grid-template-columns: 6.6rem 1fr 4.6rem; gap: 8px 10px; align-items: center;
           margin: 0.9rem 0 0.5rem 0; font-size: 0.88rem;}
    .bars .bar {height: 12px; background: #eef0f3; border-radius: 3px; overflow: hidden;}
    .bars .bar span {display: block; height: 100%;}
    .bars .bv {text-align: right; font-variant-numeric: tabular-nums; font-weight: 600;}
    .ratio {font-size: 0.9rem; margin: 0.2rem 0 0.6rem 0;}
    .minis {display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; margin: 0.5rem 0 0.8rem 0;}
    .mini {border: 1px solid #e3e5e8; border-radius: 6px; padding: 8px 10px;}
    .mini .tl {font-size: 0.72rem; color: #555; text-transform: uppercase; letter-spacing: 0.05em; font-weight: 600;}
    .mini .tv {font-size: 1.35rem; font-weight: 650; font-variant-numeric: tabular-nums;}
    ol.steps {padding-left: 1.2rem; margin: 0.4rem 0 0.6rem 0; font-size: 0.88rem; line-height: 1.45;}
    ol.steps li {margin-bottom: 0.45rem;}
    ol.steps b {color: #1d1d1f;}
    .legend {font-size: 0.82rem; color: #333; line-height: 1.9;}
    .legend span.sw {display: inline-block; width: 14px; height: 10px; margin: 0 5px 0 0;
                     vertical-align: middle; border: 1px solid rgba(0,0,0,0.15);}
    .legend span.ln {display: inline-block; width: 18px; height: 0; margin: 0 5px 3px 0;
                     vertical-align: middle; border-top-style: solid;}
    .legend span.dot {display: inline-block; width: 9px; height: 9px; border-radius: 50%;
                      margin: 0 5px 0 0; vertical-align: middle;}
    .legend .item {margin-right: 14px; white-space: nowrap;}
    .footer {font-size: 0.76rem; color: #666; border-top: 1px solid #e0e0e0; margin-top: 1.4rem; padding-top: 0.6rem;
             line-height: 1.6;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- header

head_l, head_r = st.columns([3.2, 1], vertical_alignment="bottom")
with head_r:
    folder = st.selectbox("District", list(choices), format_func=choices.get, index=0)
meta = load_json(folder, "demo.json")
after_day, before_day = day(meta["after_date"]), day(meta["before_date"], year=False)
st.set_page_config(page_title=f"FloodRoute: {meta['name']}, {after_day}", layout="wide")

run = load_json(folder, "run.json")
access = load_json(folder, "access.json")
sett = load_json(folder, "settlements.json")
acc = load_json(folder, "accuracy.json")
places = load_json(folder, "places.geojson")["features"]
base = access["base"]
base_name = meta["base_name"]

with head_l:
    st.markdown('<div class="brand">FloodRoute</div>', unsafe_allow_html=True)
    st.markdown(f"<h1>Flood water and road access in {meta['name']}, {meta['state']}</h1>",
                unsafe_allow_html=True)
meta_items = []
if meta.get("event_date"):
    meta_items.append(f"Flood of {day(meta['event_date'])}")
meta_items += [f"Sentinel-1 radar, {after_day} vs {day(meta['before_date'])}", f"Base: {base_name}",
               "Radar estimate, not checked on the ground"]
st.markdown('<div class="meta">' + "".join(f"<span>{m}</span>" for m in meta_items) + "</div>",
            unsafe_allow_html=True)

# ---------------------------------------------------------------- key numbers

ha = run["areas_ha"]
km = access["roads"]["all_roads_km"]
main_km = access["roads"]["main_roads_km"]
b = sett["buildings_in_district"]["by_status"]
total_b = sett["buildings_in_district"]["total"]
top = sett["largest_cut_off_cluster"]


def tile(label: str, value: str, sub: str, colour) -> str:
    return (f'<div class="tile" style="border-top:3px solid {rgb(colour)}"><div class="tl">{label}</div>'
            f'<div class="tv">{value}</div><div class="ts">{sub}</div></div>')


st.markdown(
    '<div class="tiles">'
    + tile("Buildings cut off", f"{b['cut_off']:,}", f"no dry road from {base_name}", CELL_STATUSES["cut_off"][1])
    + tile("Long detour", f"{b['long_detour']:,}", "buildings, dry route over 1.5x as long",
           CELL_STATUSES["long_detour"][1])
    + tile("Roads likely blocked", f"{km['likely_blocked']:,.0f}<small>km</small>",
           f"{km['likely_blocked'] / km['total']:.1%} of {km['total']:,.0f} km of road", ROAD["likely_blocked"])
    + tile("New flood water", f"{ha['new_water']:,.0f}<small>ha</small>", f"since {before_day}", NEW)
    + "</div>",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- controls

with st.sidebar:
    st.markdown('<div class="sec" style="margin-top:0">Map layers</div>', unsafe_allow_html=True)
    show_water = st.checkbox("Surface water", True)
    show_new = st.checkbox(f"New water since {before_day}", True)
    show_roads = st.checkbox("Roads by status", True)
    show_cells = st.checkbox("Building cells by status", True)
    show_base = st.checkbox(f"Base ({base_name})", True)
    with st.expander("Building cells to show", expanded=False):
        cell_statuses = [
            s for s, (label, _, default) in CELL_STATUSES.items()
            if st.checkbox(label, default, key=f"cell_{s}", disabled=not show_cells)
        ] if show_cells else []
        st.markdown('<div class="note">Each cell is 100 m by 100 m and holds at least one building. '
                    "Reachable cells are off by default to keep the map readable.</div>", unsafe_allow_html=True)

col_map, col_side = st.columns([2.5, 1], gap="large")

with col_side:
    tab_route, tab_numbers, tab_acc, tab_how = st.tabs(["Route", "Numbers", "Accuracy", "Method"])

with tab_route:
    opts = place_options(places)
    labels = ["(none)"] + list(opts)
    default = next((i for i, k in enumerate(labels)
                    if k in opts and opts[k]["properties"]["osm_id"] == meta.get("default_place")), 0)
    choice = st.selectbox("Route to a village or town (OpenStreetMap)", labels, index=default,
                          key=f"place_{folder}")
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

# ---------------------------------------------------------------- map

with col_map:
    st.pydeck_chart(deck, height=620, width="stretch")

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
        st.markdown(f'<div class="legend"><b>Building cells:</b> {"".join(cell_legend)}</div>',
                    unsafe_allow_html=True)

# ---------------------------------------------------------------- side panel

STATUS_COLOUR = {"cut_off": CELL_STATUSES["cut_off"][1], "long_detour": CELL_STATUSES["long_detour"][1],
                 "reachable": CELL_STATUSES["reachable"][1]}


def table(rows):
    return '<table class="kv">' + "".join(f'<tr><td>{k}</td><td class="v">{v}</td></tr>' for k, v in rows) + "</table>"


with tab_route:
    if route_info is None:
        st.markdown('<div class="note">Pick a village or town to draw its normal route and its dry route '
                    f"from {base_name}.</div>", unsafe_allow_html=True)
    else:
        p = route_info
        colour = STATUS_COLOUR.get(p["status"], [115, 115, 115])
        st.markdown(f'<div class="place">{p["name"]}</div>'
                    f'<span class="badge" style="background:{rgb(colour)}">'
                    f'{PLACE_STATUS_LABEL.get(p["status"], p["status"])}</span>', unsafe_allow_html=True)
        if p["normal_km"] is not None:
            n, d = p["normal_km"], p["dry_km"]
            top_km = max(n, d or 0) or 1
            rows = (f'<div>Normal route</div><div class="bar"><span style="width:{n / top_km * 100:.1f}%;'
                    f'background:{rgb(NORMAL_ROUTE)}"></span></div><div class="bv">{n:.1f} km</div>')
            if d is not None:
                rows += (f'<div>Dry route</div><div class="bar"><span style="width:{d / top_km * 100:.1f}%;'
                         f'background:{rgb(DRY_ROUTE)}"></span></div><div class="bv">{d:.1f} km</div>')
            else:
                rows += '<div>Dry route</div><div class="bar"></div><div class="bv">none</div>'
            st.markdown(f'<div class="bars">{rows}</div>', unsafe_allow_html=True)
            if d is not None and n:
                st.markdown(f'<div class="ratio">The dry route is <b>{d / n:.2f}x</b> as long.</div>',
                            unsafe_allow_html=True)
            elif d is None:
                st.markdown('<div class="ratio">No dry road route: every way in crosses a road marked '
                            "likely blocked.</div>", unsafe_allow_html=True)
        if p["route_uses_unknown_roads"]:
            st.markdown('<div class="note">This route uses roads with no radar data.</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="note">From the base ({base_name}), shortest by length. '
                    "The dry route avoids every road marked likely blocked.</div>", unsafe_allow_html=True)

with tab_numbers:
    st.markdown('<div class="sec" style="margin-top:0.4rem">Water, inside the district</div>',
                unsafe_allow_html=True)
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

with tab_acc:
    t, g = acc["test"], acc.get("golaghat_chips")
    minis = [("Test F1", f'{t["f1"]:.2f}'), ("Test IoU", f'{t["iou"]:.2f}')]
    if g:
        minis += [("Precision here", f'{g["precision"]:.2f}'), ("Recall here", f'{g["recall"]:.2f}')]
    st.markdown('<div class="minis">' + "".join(f'<div class="mini"><div class="tl">{k}</div>'
                                                 f'<div class="tv">{v}</div></div>' for k, v in minis) + "</div>",
                unsafe_allow_html=True)
    if g:
        local = (f'On the 11 chips that touch Golaghat (2016), precision is {g["precision"]:.2f} and recall '
                 f'{g["recall"]:.2f}: when the map says water it is usually right, but it misses about 4 in 10 '
                 "water pixels.")
    else:
        local = ("Not scored in this district. Around Golaghat the radar missed about 4 in 10 water pixels, so "
                 "treat the numbers the same way.")
    st.markdown(f'<div class="note">Water detection scored on hand-labelled Sen1Floods11 test chips. {local} '
                "<b>Conservative estimate, likely an undercount.</b> Buildings built after 2023 are not counted."
                "</div>", unsafe_allow_html=True)

with tab_how:
    st.markdown(
        f"""
        <ol class="steps">
        <li><b>Radar images.</b> Sentinel-1 radar sees through monsoon clouds. One image before the flood
        ({day(meta['before_date'])}) and one after ({after_day}), on the same orbit track.</li>
        <li><b>Flood water.</b> Pixels that turn dark are water. Permanent rivers, steep slopes and tiny
        specks are removed.</li>
        <li><b>Roads.</b> OpenStreetMap roads with 40 m or more of continuous water are marked likely blocked.</li>
        <li><b>Access.</b> Shortest routes from the base ({base_name}), with and without the blocked roads.
        No dry route means cut off.</li>
        <li><b>Buildings.</b> Google Open Buildings (2023), counted in 100 m cells, show how many places are
        affected.</li>
        </ol>
        <div class="note">Built for plains river floods, not hill flash floods or landslides. Code and method:
        <a href="https://github.com/sanskar-singh111/FloodRoute" target="_blank">github.com/sanskar-singh111/FloodRoute</a>.</div>
        """,
        unsafe_allow_html=True,
    )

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
