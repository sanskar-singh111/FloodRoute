# FloodRoute

A flood and road-access tool built from Sentinel-1 radar. This repository is a solo, public portfolio project.

## Timeline

- **Oct 2026**: idea and Earth Engine prototype for the ORBITRON hackathon (Team Backscatter).
- **Dec 2026**: rebuilt as a Python tool, by Sanskar Singh.

## Week 1: the flood pipeline

Week 1 is a Python command-line tool. It maps flood water for any Indian district and date range, and saves the results locally. It is a Python port of sections 1 to 4 of the Earth Engine Code Editor script in `reference/golaghat_road_check_v4.js`, and keeps the same logic:

- **District**: boundary from FAO GAUL 2025 level 2 (`GAUL1_NAME` = state, `GAUL2_NAME` = district). If the name is not found, the tool stops and lists the closest names. There is no fallback area.
- **Radar**: `COPERNICUS/S1_GRD`, IW mode, VH polarisation, 10 m resolution.
- **Orbit direction**: DESCENDING if both windows have descending images, otherwise ASCENDING.
- **Track and before date**: the track (relative orbit) comes from the first after image. Only after images on that same track are used (the v4 script mosaicked every after image on the pass). The before image is the latest date on that same track, with ±1 day around it to include every image slice.
- **Water layers**: each date is mosaicked, clipped, then smoothed with a 50 m circular mean. Two layers are mapped:
  - **Surface water**: after < −22 dB.
  - **New water**: after ÷ before > 1.25 (UN-SPIDER change detection).
- **Clean-up**: remove permanent water (JRC seasonality ≥ 10 months), keep patches of at least 8 connected pixels, and keep slopes under 5° (SRTM).

A web app and machine learning are planned for later weeks.

## Setup

You need Python 3.12 and an Earth Engine-enabled Google Cloud project.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/earthengine authenticate
cp .env.example .env   # then set EE_PROJECT=<your cloud project id>
```

The project ID is read only from `.env`, which is git-ignored.

## Usage

```bash
.venv/bin/python -m floodroute.flood --state Assam --district Golaghat \
    --before 2026-07-15 2026-07-31 --after 2026-08-10 2026-08-11
```

As in Earth Engine's `filterDate`, **the end date of each window is excluded**: `--after 2026-08-10 2026-08-11` means 10 August only.

The tool prints the pass, track, before date, after date and the two areas. It writes these files to `outputs/<district>_<after date>/`:

| File | Contents |
|---|---|
| `water_after.tif`, `new_water.tif` | Masks on a 20 m grid (0.00017966°) in EPSG:4326: 1 water, 0 not water, 255 no radar data (GeoTIFF nodata = 255) |
| `water_after.geojson`, `new_water.geojson` | Polygons of the masks; polygons under 0.5 ha are dropped |
| `run.json` | Inputs, settings, images, dates and track used, areas |

Downloads use `getDownloadURL`. If Earth Engine rejects a request as too large, the area is halved and retried, and the tiles are merged with rasterio.

Pixels inside the district where the before **or** after mosaic has no radar data are saved as 255 in both tifs and are never counted as water. The tool prints their area. Outside the district polygon the masks are 0 (not analysed).

The printed areas count every mask pixel equal to 1, using true pixel areas on the WGS84 ellipsoid. The GeoJSON totals are a little smaller because polygons under 0.5 ha are dropped; `run.json` records both.

## Golaghat result (radar estimate, not validated)

| | |
|---|---|
| Orbit direction | DESCENDING |
| Track | 4 |
| Before date | 2026-07-29 (Sentinel-1D, 2 slices) |
| After date | 2026-08-10 (Sentinel-1D, 2 slices) |
| Surface water on 10 Aug | 30,995 ha |
| New water since 29 Jul | 4,487 ha (4,264 ha in 1,021 polygons ≥ 0.5 ha) |
| No radar data (edge of the track 4 swath) | 8,173 ha (2.5% of the district) |

These are radar estimates and have **not** been checked against ground observations. Radar can miss water under trees or in towns, and can mistake smooth surfaces (wet fields, tarmac, sand) for water.

## Week 2: roads, cut-off places and dry routes

Two modules use the Week 1 masks in `outputs/<district>_<after date>/`.

**`floodroute/roads.py`: road status.**

- Downloads the OpenStreetMap drivable network (`network_type="drive"`) for the same GAUL district polygon with OSMnx. It is made undirected, because one-way rules don't matter for rescue access. The network, the district boundary and the place list are cached in `data/` (git-ignored), so reruns don't call Overpass or Earth Engine again.
- Samples the unfiltered `water_after.tif` along every road edge, about every 10 m (both ends included). Each edge then gets one status, with the rules applied in this order:
  - `likely_blocked`: water covers at least 40 m of continuous road, meaning 4 or more consecutive samples are water. An edge whose samples are **all** water is also `likely_blocked`, even if it is shorter than 40 m.
  - `unknown`: any sample is no-data (255).
  - `open`: everything else.

**`floodroute/access.py`: cut-off places and dry routes.**

- **Base**: by default, `Golaghat, Assam` geocoded with OSMnx (Nominatim). You can set it with `--base LAT,LON`. The base is snapped to the nearest road node, and the tool warns if that node touches a `likely_blocked` road.
- **Places**: OSM nodes tagged `place=village|hamlet|town`. They are fetched in **one** Overpass request for the district polygon (buffered and simplified by 0.01°), retried once on `overpass.kumi.systems` if the main server fails, then clipped to the exact polygon. Each place is snapped to its nearest road node. A place more than 500 m from any road is skipped and counted.
- **Graphs**: the normal graph has every road. The dry graph is the same without `likely_blocked` roads. `unknown` roads are kept, but any dry route that uses them is flagged.
- **Routing**: Dijkstra from the base, with weight = length in metres, in both graphs. Each place gets one status:

| Status | Meaning |
|---|---|
| `cut_off` | Reachable on the normal graph, not on the dry graph |
| `long_detour` | Dry route > 1.5 × normal route |
| `reachable` | Otherwise |
| `no_road_route` | Not reachable even normally (the nearest road is on a separate OSM fragment) |
| `skipped_far_from_road` | More than 500 m from any road; not routed |

The five counts always add up to the number of places, and the base is checked to be reachable from itself at 0 km.

```bash
.venv/bin/python -m floodroute.roads  --state Assam --district Golaghat --after-date 2026-08-10
.venv/bin/python -m floodroute.access --state Assam --district Golaghat --after-date 2026-08-10 \
    [--base LAT,LON] [--to "Place name"]
```

`--after-date` is the after-image date in the Week 1 output folder name. If that folder is missing, the tool prints the `floodroute.flood` command to run first.

`access` writes these files next to the Week 1 files:

| File | Contents |
|---|---|
| `roads.geojson` | Every road edge: status, highway class, length, longest water run, water and no-data sample counts |
| `places.geojson` | Every place: status, normal_km, dry_km, route_uses_unknown_roads, distance to road, roads within 1 km |
| `route.geojson` | With `--to`: the dry route to that place, edge by edge. For a cut-off place, the normal route, marked as such |
| `access.json` | Settings, base, road and place summaries, the top cut-off places |

With `--to`, the tool also explains the status. It lists the `likely_blocked` roads on the normal route and, for a cut-off place, the blocked roads that seal off its dry "island".

### Known limits

- **Water runs are measured per edge.** A run of water that crosses a junction is not joined across it. Two 30 m wet pieces on either side of a junction count as two 30 m runs, not one 60 m run, so neither edge is `likely_blocked`.
- **The network stops at the district boundary.** Roads that leave the district are cut off there, so a place near the edge can look cut off (or face a long detour) when in reality a road through the next district reaches it.
- **OSM place coverage is sparse.** Golaghat has about a thousand villages, but OSM has only 58 village/hamlet/town nodes inside it. The place results are only as complete as OSM.
- **Unknown roads** (no radar data) are assumed passable, and only flagged.

## Golaghat roads and access, 10 Aug 2026 (radar estimate, not validated)

Base: `Golaghat, Assam` geocoded to 26.5108, 93.9744 and snapped to a road node 92 m away. That node touches no blocked road.

| Roads (OSM drive network) | Total | likely_blocked | unknown | open |
|---|---|---|---|---|
| All roads | 3,602.5 km | 208.5 km (5.8%) | 43.8 km (1.2%) | 3,350.2 km (93.0%) |
| Trunk, primary, secondary (incl. `_link`) | 581.7 km | 27.1 km (4.7%) | 21.7 km (3.7%) | 532.9 km (91.6%) |

For comparison, the earlier Earth Engine check on GRIP4 main roads found 35 of 471 km (7.4%) in water. GRIP4 and OSM are different road sets and the methods differ, so the two numbers are reported side by side rather than matched.

| Places (58 OSM village/hamlet/town nodes) | Count |
|---|---|
| cut_off | 1 (Nagaon) |
| long_detour | 1 (Uriamghāt) |
| reachable | 49 |
| no_road_route | 1 |
| skipped_far_from_road | 6 |
| Dry route uses unknown roads | 11 |

- **Nagaon (cut off)**. Normally it is 19.3 km from the base. Its road node sits on the Titabor–Borhola–Nagabat primary road. The one link back towards the base is a 1.3 km primary segment with 70 m under water near 26.429, 94.094, and that is `likely_blocked`. Its only other road is a 3.2 km tertiary road (`unknown`, no radar data) that runs to within 130 m of the district boundary and then to a dead end. The network stops at the boundary, so this may be a boundary effect: a road through Jorhat district could reach it.
- **Uriamghāt (long detour)**. The normal route is 49.4 km and the dry route is 75.7 km. The normal route crosses four `likely_blocked` roads: the Kachomari–Kadamguri Road (secondary, 180 m under water near 26.403, 93.963) and three unnamed roads near 26.18, 93.91 with up to 619 m under water. Each next-best route also runs into wet roads in the same area, around 26.10–26.22 N, 93.86–93.95 E (11 rounds of re-routing). The only dry way round is 26 km longer, and it uses two `unknown` tertiary roads.

**Sensitivity to the water-run rule** (all roads / main roads, km `likely_blocked`):

| Rule | All roads | Trunk/primary/secondary |
|---|---|---|
| 20 m (2 consecutive samples) | 262.3 km (7.3%) | 31.6 km (5.4%) |
| **40 m (4 consecutive samples, default)** | **208.5 km (5.8%)** | **27.1 km (4.7%)** |

These are radar estimates and have **not** been checked on the ground. A road reported as `likely_blocked` may be raised above the water, and a road reported as `open` may be cut by water the radar missed (under trees, in towns).

## Tests

```bash
.venv/bin/python -m pytest
```

The tests cover date parsing, the pass/track selection, no-data handling in the masks, the road-status rules, and routing status (cut_off, long_detour, unknown-road flags) on small hand-made NetworkX graphs. They use mocked Earth Engine responses and no network calls, so no login is needed.

## License

MIT, see [LICENSE](LICENSE).
