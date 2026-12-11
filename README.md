# FloodRoute

A flood and road-access tool built from Sentinel-1 radar. This repository is a solo, public portfolio project.

## Timeline

- **Oct 2026**: idea and Earth Engine prototype for the ORBITRON hackathon (Team Backscatter). The idea submission is in [docs/ORBITRON_idea_submission.pdf](docs/ORBITRON_idea_submission.pdf); its numbers come from that earlier prototype (GRIP4 roads), not from this code.
- **Dec 2026**: rebuilt as a Python tool, by Sanskar Singh.

## Week 1: the flood pipeline

Week 1 is a Python command-line tool. It maps flood water for any Indian district and date range, and saves the results locally. It is a Python port of sections 1 to 4 of the Earth Engine Code Editor script in `reference/golaghat_road_check_v4.js`, and keeps the same logic:

- **District**: boundary from FAO GAUL 2025 level 2 (`GAUL1_NAME` = state, `GAUL2_NAME` = district). If the name is not found, the tool stops and lists the closest names. There is no fallback area.
- **Analysis area (Week 2.5)**: the district buffered by 5 km (`--buffer-km`, measured in metres in the district's UTM zone). Water is mapped for this whole area so that roads and villages just across the district line are not cut off by the map edge. **Every reported statistic is for the true district only** (see below).
- **Radar**: `COPERNICUS/S1_GRD`, IW mode, VH polarisation, 10 m resolution.
- **Orbit direction**: DESCENDING if both windows have descending images, otherwise ASCENDING.
- **Track and before date**: the pass, track and dates are chosen from the images over the district, exactly as before; then every slice on that track and those dates that touches the analysis area is used. If the buffer would change the dates, the tool stops. The track (relative orbit) comes from the first after image. Only after images on that same track are used (the v4 script mosaicked every after image on the pass). The before image is the latest date on that same track, with ±1 day around it to include every image slice.
- **Water layers**: each date is mosaicked, clipped, then smoothed with a 50 m circular mean. Two layers are mapped:
  - **Surface water**: after < −22 dB.
  - **New water**: after ÷ before > 1.25 (UN-SPIDER change detection).
- **Clean-up**: remove permanent water (JRC seasonality ≥ 10 months), keep patches of at least 8 connected pixels, and keep slopes under 5° (SRTM).
- **Slice-seam fill**: two consecutive Sentinel-1 slices of the same pass leave a thin line of no data where they meet. After download, no-data patches narrower than 100 m with valid radar on both sides are filled from the nearest valid pixel (`floodroute/seams.py`, details below). Swath edges and wide gaps stay 255.

A web app and machine learning are planned for later weeks. Week 2.5 added the 5 km buffer and building-based access (below).

## Setup

You need [uv](https://docs.astral.sh/uv/) and an Earth Engine-enabled Google Cloud project. The `.venv` is made with uv (it has no `pip` inside); uv fetches Python 3.12 if you don't have it.

```bash
uv venv --python 3.12
uv pip install -r requirements.txt
.venv/bin/earthengine authenticate
cp .env.example .env   # then set EE_PROJECT=<your cloud project id>
```

The project ID is read only from `.env`, which is git-ignored.

## Usage

```bash
.venv/bin/python -m floodroute.flood --state Assam --district Golaghat \
    --before 2026-07-15 2026-07-31 --after 2026-08-10 2026-08-11 [--buffer-km 5] [--seam-max-gap-m 100]
```

As in Earth Engine's `filterDate`, **the end date of each window is excluded**: `--after 2026-08-10 2026-08-11` means 10 August only.

The tool prints the pass, track, before date, after date and the two areas. It writes these files to `outputs/<district>_<after date>/`:

| File | Contents |
|---|---|
| `water_after.tif`, `new_water.tif` | Masks of the analysis area (district + 5 km) on a 20 m grid (0.00017966°) in EPSG:4326: 1 water, 0 not water, 255 no radar data (GeoTIFF nodata = 255) |
| `water_after.geojson`, `new_water.geojson` | Polygons of the masks over the analysis area; polygons under 0.5 ha are dropped |
| `run.json` | Inputs, settings (including `analysis_buffer_km` and the seam-fill rule), images, dates and track used, areas inside the district, the seam fill (`seam_fill`: ha filled, no-data patches left), and whole-analysis-area areas for reference |

Downloads use `getDownloadURL`. If Earth Engine rejects a request as too large, the area is halved and retried, and the tiles are merged with rasterio.

Pixels inside the analysis area where the before **or** after mosaic has no radar data are saved as 255 in both tifs and are never counted as water, except thin slice seams, which are filled. Outside the analysis area the masks are 0 (not analysed).

**Seam-fill rule.** A no-data pixel is a *narrow gap* pixel if, along at least one of four directions (east–west, north–south or either diagonal), the run of no-data through it is shorter than 100 m and has valid radar at both ends; the edge of the raster does not count as valid. A no-data patch (8-connected) is filled only if **every** pixel in it is a narrow gap pixel, so a swath edge or a wide gap, which always has pixels with radar on one side only, stays 255 as a whole, including the little staircase corners along its edge. Each filled pixel copies both masks from the nearest valid pixel. `--seam-max-gap-m 0` turns the fill off.

The printed areas count mask pixels equal to 1 **whose centre lies inside the district polygon**, using true pixel areas on the WGS84 ellipsoid. The GeoJSON polygons cover the whole analysis area; their totals in `run.json` are clipped to the district and are a little smaller because polygons under 0.5 ha are dropped. `run.json` also records the whole-analysis-area areas, for reference only.

## Golaghat result (radar estimate, not validated)

| | |
|---|---|
| Orbit direction | DESCENDING |
| Track | 4 |
| Before date | 2026-07-29 (Sentinel-1D, 2 slices) |
| After date | 2026-08-10 (Sentinel-1D, 2 slices) |
| Analysis area | Golaghat + 5 km (no extra slices were needed for the buffer) |
| Surface water on 10 Aug, inside the district | 30,955 ha |
| New water since 29 Jul, inside the district | 4,470 ha (4,254 ha in polygons ≥ 0.5 ha, clipped to the district) |
| No radar data, inside the district | 8,076 ha (2.5% of the district), all in the swath-edge strip |
| Slice seams filled | 251 patches, 96.8 ha (61.9 ha inside the district) |

**Change from the Week 1 run (4,487 ha new water): −17.1 ha, −0.38%.** Comparing the two masks pixel by pixel on the same 20 m grid:

- 15.5 ha is the counting rule. Week 1 counted every pixel Earth Engine kept after clipping to the district, including edge pixels whose centre lies just outside. Now only pixels whose centre is inside the district polygon are counted.
- 1.6 ha (0.5 ha gained, 2.1 ha lost) is real change, all within 100 m of the district line. The 50 m smoothing and the 8-pixel patch filter now see radar values across the line instead of a hard edge. Nothing farther inside the district changed.

The surface-water area moved by −0.14% for the same reasons.

**Slice-seam fill.** Before the fill, no-data came from two sources: the edge of the track 4 swath in the far west, and 251 thin dashes, 20–80 m tall, along the seam where the two consecutive Sentinel-1 slices meet, a straight line across the district from about 26.54 N, 93.33 E to 26.41 N, 94.16 E. The fill closed all 251 dashes (96.8 ha; 61.9 ha inside the district) and nothing else: Earth Engine returned identical pixels everywhere else, so the only changed pixels are the 2,713 seam pixels.

| Inside the district | Before the fill | After | Change |
|---|---|---|---|
| Surface water | 30,951.7 ha | 30,954.7 ha | +3.0 ha (+0.01%) |
| New water | 4,469.9 ha | 4,469.9 ha | 0.0 ha |
| No radar data | 8,137.5 ha | 8,075.6 ha | −61.9 ha |

Filled seam pixels took the value of their nearest neighbours: 124 of them became surface water and none became new water.

**The north-west swath-edge strip is still no-data.** It is one patch of 26,925 ha (756,211 pixels, all of them still 255) between 93.24–93.38 E and 26.53–26.79 N, up to 11 km wide. Its staircase edge has 53 corner pixels that would pass the narrow-gap test on their own; they are not filled because the patch as a whole is wide. The remaining 8,076 ha of no-data inside the district are all in this strip.

These are radar estimates and have **not** been checked against ground observations. Radar can miss water under trees or in towns, and can mistake smooth surfaces (wet fields, tarmac, sand) for water.

## Week 2: roads, cut-off places and dry routes

Two modules use the Week 1 masks in `outputs/<district>_<after date>/`.

**`floodroute/roads.py`: road status.**

- Downloads the OpenStreetMap drivable network (`network_type="drive"`) for the **analysis area** (the district + the same buffer as the masks, read from `run.json`) with OSMnx. It is made undirected, because one-way rules don't matter for rescue access. The network (`data/<district>_<state>_drive_buf5km.graphml`), the district boundary and the place list are cached in `data/` (git-ignored), so reruns don't call Overpass or Earth Engine again. Week 1 outputs made before the buffer are refused, with a message to rerun `floodroute.flood`.
- Samples the unfiltered `water_after.tif` along every road edge, about every 10 m (both ends included). Each edge then gets one status, with the rules applied in this order:
  - `likely_blocked`: water covers at least 40 m of continuous road, meaning 4 or more consecutive samples are water. An edge whose samples are **all** water is also `likely_blocked`, even if it is shorter than 40 m.
  - `unknown`: any sample is no-data (255).
  - `open`: everything else.
- **Road lengths are reported for the true district only**: each edge contributes the part of it that lies inside the district polygon (`length_in_district_m` in `roads.geojson`). The status of an edge is still decided from the whole edge.

**`floodroute/access.py`: cut-off places and dry routes.**

- **Base**: by default, `Golaghat, Assam` geocoded with OSMnx (Nominatim). You can set it with `--base LAT,LON`. The base is snapped to the nearest road node, and the tool warns if that node touches a `likely_blocked` road.
- **Places** (secondary output, see Week 2.5): OSM nodes tagged `place=village|hamlet|town`. They are fetched in **one** Overpass request for the district polygon (buffered and simplified by 0.01°), retried once on `overpass.kumi.systems` if the main server fails, then clipped to the exact district polygon. Each place is snapped to its nearest road node; the network now includes roads up to 5 km outside the district. A place more than 500 m from any road is skipped and counted.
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
| `roads.geojson` | Every road edge in the analysis area: status, highway class, length, length inside the district, longest water run, water and no-data sample counts |
| `places.geojson` | Secondary output. Every OSM place: status, normal_km, dry_km, route_uses_unknown_roads, distance to road, roads within 1 km |
| `route.geojson` | With `--to`: the dry route to that place, edge by edge. For a cut-off place, the normal route, marked as such |
| `access.json` | Settings, base, road and place summaries, the top cut-off places |

With `--to`, the tool also explains the status. It lists the `likely_blocked` roads on the normal route and, for a cut-off place, the blocked roads that seal off its dry "island".

### Known limits

- **Water runs are measured per edge.** A run of water that crosses a junction is not joined across it. Two 30 m wet pieces on either side of a junction count as two 30 m runs, not one 60 m run, so neither edge is `likely_blocked`.
- **The network stops 5 km outside the district.** Since Week 2.5 roads and water are analysed for the district + 5 km, so a detour through the next district is found if it stays within 5 km of the line. A longer way round through a neighbouring district is still missed.
- **OSM place coverage is sparse.** Golaghat has about a thousand villages, but OSM has only 58 village/hamlet/town nodes inside it. This is why Week 2.5 uses buildings instead.
- **Unknown roads** (no radar data) are assumed passable, and only flagged. Since the seam fill, they are only in the north-west swath-edge strip.

## Golaghat roads and access, 10 Aug 2026 (radar estimate, not validated)

Base: `Golaghat, Assam` geocoded to 26.5108, 93.9744 and snapped to a road node 92 m away. That node touches no blocked road.

| Roads (OSM drive network, km inside the district) | Total | likely_blocked | unknown | open |
|---|---|---|---|---|
| All roads | 3,687.9 km | 209.4 km (5.7%) | 8.2 km (0.2%) | 3,470.3 km (94.1%) |
| Trunk, primary, secondary (incl. `_link`) | 614.1 km | 27.1 km (4.4%) | 6.1 km (1.0%) | 581.0 km (94.6%) |

Filling the slice seams cut `unknown` roads from 44.9 km to 8.2 km (main roads 22.2 → 6.1 km); every remaining `unknown` road is in the north-west swath-edge strip (west of 93.39 E). No road became `likely_blocked`: the 40 m and 20 m totals are unchanged.

The district total is 85 km more than in Week 2 (3,602.5 km). OSMnx keeps only the nodes inside the download polygon, so in Week 2 every road that crossed the district line was dropped. Now those roads are in the network and their inside part is counted. Blocked km barely changed (208.5 → 209.4 km).

For comparison, the earlier Earth Engine check on GRIP4 main roads found 35 of 471 km (7.4%) in water. GRIP4 and OSM are different road sets and the methods differ, so the two numbers are reported side by side rather than matched.

| Places (58 OSM village/hamlet/town nodes, secondary) | Count |
|---|---|
| cut_off | 0 |
| long_detour | 3 (Nagaon, Khutākata, Uriamghāt) |
| reachable | 52 |
| no_road_route | 0 |
| skipped_far_from_road | 3 |
| Dry route uses unknown roads | 0 (12 before the seam fill) |

With the buffer, five places changed status. Kākadānga, Merapāni and Tipujān are now `reachable`: before, their nearest road was across the district line and was missing. Nagaon and Khutākata (which snaps to the same part of the network) went from `cut_off` / skipped to `long_detour`.

- **Nagaon: no longer cut off, so the Week 2 result was a boundary effect.** Its normal route is still 19.3 km and still crosses the 1.3 km Titabor–Borhola–Nagabat primary segment with 70 m under water near 26.429, 94.094. The dry way round is 28.95 km. It leaves Golaghat at about 26.468, 94.102 and runs about 4.6 km through **Jorhat** district on a primary road (26.46–26.45 N, 94.10–94.13 E), then re-enters Golaghat on the Titabor–Borhola–Nagabat road past the flooded stretch. 28.95 / 19.28 = 1.50, just over the 1.5 threshold, so it is reported as `long_detour`; a few metres less and it would be `reachable`.
- **Uriamghāt (long detour)**. Unchanged: normal route 49.4 km, dry route 75.7 km. The normal route crosses four `likely_blocked` roads: the Kachomari–Kadamguri Road (secondary, 180 m under water near 26.403, 93.963) and three unnamed roads near 26.18, 93.91 with up to 619 m under water. Before the seam fill its dry way round used `unknown` roads; now it does not.

**Sensitivity to the water-run rule** (km `likely_blocked` inside the district):

| Rule | All roads | Trunk/primary/secondary |
|---|---|---|
| 20 m (2 consecutive samples) | 263.2 km (7.1%) | 31.6 km (5.1%) |
| **40 m (4 consecutive samples, default)** | **209.4 km (5.7%)** | **27.1 km (4.4%)** |

These are radar estimates and have **not** been checked on the ground. A road reported as `likely_blocked` may be raised above the water, and a road reported as `open` may be cut by water the radar missed (under trees, in towns).

## Week 2.5: building-based access

OSM has only 58 place nodes for a district of about a thousand villages, so place-based counts mostly measure gaps in OSM. `floodroute/settlements.py` uses buildings instead.

- **Buildings**: [Google Open Buildings v3](https://sites.research.google/open-buildings/) (`GOOGLE/Research/open-buildings/v3/polygons` in Earth Engine), polygons with confidence ≥ 0.75. The asset was last updated in June 2023, so it shows buildings from before this flood.
- **Grid, built in Earth Engine**: each building is reduced to its centroid (the dataset's `longitude_latitude` point) and counted on a 100 m × 100 m grid in UTM 46N (EPSG:32646) over the analysis area. There are two bands: all buildings, and buildings whose centroid is inside the district. Only this grid is downloaded (`data/<district>_<state>_buildings_100m_conf0.75_buf5km.tif`, cached), never individual buildings.
- **Settlement cells**: every cell with at least 1 building.
- **Attaching a cell to a road**: the cell centre is attached to the nearest point on the nearest road **edge** of the Week 2 network (any point along a road, not just a junction). Routes go from the base to one of that edge's two end nodes, then along the edge to the attachment point; the distance along the edge is added. The normal route may use either end node.
- **Which side of the water**: on a `likely_blocked` edge, the edge's own 10 m water samples say where the water is. Only an end node that the attachment point can reach without crossing a blocking water run (≥ 40 m, the same rule that made the edge `likely_blocked`) may be used by the dry route. Shorter puddles do not block. If the sample nearest the attachment point is part of a blocking run, the point is in the water and its side cannot be told: the cell gets `on_blocked_road` and is never counted as reachable. A point between two blocking runs has no dry side and is `cut_off`. No-data samples on the stretch of edge the dry route uses flag it as `uses_unknown_roads`.
- **Status of each cell**, checked in this order, with the same graphs, 40 m rule and 1.5× detour rule as Week 2:

| Status | Meaning |
|---|---|
| `in_flood_water` | The cell centre is water in `water_after.tif` |
| `no_road_within_500m` | No OSM drivable road (any point on any edge) within 500 m of the cell centre; not routed |
| `on_blocked_road` | Attached inside the water of a `likely_blocked` road, so the side cannot be told; not routed |
| `no_road_route` | Not reachable even on the normal graph (separate OSM fragment). Added so the counts add up |
| `cut_off` | Reachable normally, not on the dry graph |
| `long_detour` | Dry route > 1.5 × normal route (also when the dry route uses unknown roads) |
| `uses_unknown_roads` | Otherwise reachable, but the dry route uses roads with no radar data |
| `reachable` | Otherwise |

- **Counts are buildings, inside the district only** (buildings whose centroid is in the district polygon). Cells in the buffer are routed and saved, but not counted.
- **Cut-off clusters**: cut-off cells are grouped by the dry "island" (connected part of the dry road graph) on the dry side of their attachment point, since every cell in one island is sealed off by the same blocked roads. A cell between two water runs on one road has no island; those cells are grouped by that road. Each cluster is labelled with the nearest OSM place and its distance from the cluster's building-weighted centre.

```bash
.venv/bin/python -m floodroute.settlements --state Assam --district Golaghat --after-date 2026-08-10 [--base LAT,LON]
```

It writes `settlements.geojson` and `settlements.json`. The GeoJSON has one point per cell centre, with:

- buildings and buildings_in_district, status, normal_km, dry_km, route_uses_unknown_roads;
- water at the centre, distance to the nearest road (`road_m`), that road's status, `dry_side` (both, one, none or cannot_tell);
- distance to the nearest junction (the earlier rule, for comparison);
- nearest place name and km, and the cut-off cluster number.

The JSON has the settings, counts and top clusters. `places.geojson` from `access` is kept as a secondary output.

## Golaghat buildings, 10 Aug 2026 (radar estimate, not validated)

**385,362 buildings** (confidence ≥ 0.75) have their centroid inside Golaghat, in 95,968 cells of 100 m. The grid total matches a direct Earth Engine count of the same buildings exactly. The whole analysis area (district + 5 km) has 556,417. Status counts add up to the total.

| Status | Buildings | Share | Cells |
|---|---|---|---|
| in_flood_water | 1,160 | 0.3% | 748 |
| on_blocked_road | 373 | 0.1% | 136 |
| cut_off | 5,507 | 1.4% | 1,661 |
| long_detour | 7,952 | 2.1% | 2,092 |
| uses_unknown_roads | 411 | 0.1% | 87 |
| reachable | 301,461 | 78.2% | 69,738 |
| no_road_route | 1,175 | 0.3% | 272 |
| no_road_within_500m | 67,323 | 17.5% | 21,234 |
| **Total** | **385,362** | | **95,968** |

14,872 buildings are attached to a `likely_blocked` road. For 13,177 the water samples put them on one dry side. 1,322 are between two water runs (counted `cut_off`). 373 are in the water (`on_blocked_road`).

**Before and after the two fixes** (buildings in the district). "Before" is the first Week 2.5 run (nearest junction node, seams not filled). The middle column is the seam fill alone.

| Status | Before | Seam fill only | Now (seam fill + nearest edge) | Change |
|---|---|---|---|---|
| in_flood_water | 1,160 | 1,160 | 1,160 | 0% |
| on_blocked_road | – | – | 373 | new |
| cut_off | 3,119 | 3,119 | 5,507 | +77% |
| long_detour | 3,464 | 3,464 | 7,952 | +130% |
| uses_unknown_roads | 94,549 | 388 | 411 | −99.6% |
| reachable | 124,185 | 218,346 | 301,461 | +143% |
| no_road_route | 1,305 | 1,305 | 1,175 | −10% |
| no_road_within_500m | 157,580 | 157,580 | 67,323 | −57% |

Why each status moved by more than 20%:

- **`no_road_within_500m` (−57%) now means what it says.** The old rule measured 500 m to the nearest junction node, and the simplified OSM graph has nodes only at junctions and dead ends. Exactly 90,257 of those 157,580 buildings have a road within 500 m (median 174 m, while their nearest junction was a median 798 m away). They are now routed: 83,154 reachable, 4,254 long detour, 2,476 cut off, 217 on a blocked road, 133 on an unconnected fragment, 23 using unknown roads. The 67,323 left have no OSM drivable road at all within 500 m (median 945 m away).
- **`uses_unknown_roads` (−99.6%) is the seam fill.** 94,161 of these buildings depended on two roads crossing the slice seam (a 332 m tertiary road near 26.4376, 93.9920 and a 135 m primary segment near 26.4301, 94.0316). With the seam filled, both are `open` and those buildings are `reachable`. The edge rule changed nothing here except 23 newly routed buildings. The 411 left use roads in the north-west swath-edge strip.
- **`reachable` (+143%)**: 94,161 from the seam fill, plus 83,154 newly routed buildings.
- **`cut_off` (+77%)**: +2,476 newly routed buildings in places that are cut off. The largest cluster alone gains 727 of these (see below). +240 that were `reachable` are attached to a blocked road on the far side of the water, or between two water runs, rather than to a junction on the near side. Against that, −320 were `cut_off` because their nearest junction was inside a cut-off island, while their nearest road is connected (234) or is a blocked road with the cell on the base side (86). Another −44 are now `on_blocked_road`.
- **`long_detour` (+130%)**: +4,254 newly routed buildings, +426 from `reachable` (mostly cells whose nearest road is a different road than their nearest junction suggested, with a longer dry way round), +90 from `no_road_route`; −232 to `reachable`.
- **`on_blocked_road` (new)**: 373 buildings whose nearest road point lies inside a flooded stretch of a `likely_blocked` road. We cannot tell which side of the water they use, so they are not counted as reachable or cut off.

**Largest cut-off clusters** (58 in all; distance is from the cluster's centre to the nearest OSM place):

| # | Buildings | Cells | Centre | Nearest OSM place | Blocked roads sealing it |
|---|---|---|---|---|---|
| 1 | 1,764 | 521 | 26.2929, 93.9555 | Barpathar, 5.6 km | 1 |
| 2 | 565 | 120 | 26.7123, 93.7981 | Kamārgaom, 9.2 km | 1 |
| 3 | 304 | 80 | 26.1698, 93.8940 | Sarupathar, 4.2 km | 4 |
| 4 | 290 | 96 | 26.6926, 93.8750 | Domgaon, 3.0 km | 3 |
| 5 | 246 | 91 | 26.1692, 93.8711 | Sarupathar, 3.1 km | 1 (cells between two water runs on one road) |

Because OSM places are sparse, the labels are only rough pointers (several clusters are 5–9 km from the place they are named after).

**The largest cluster, in plain words.** About 1,764 buildings south of Golaghat town, centred at 26.293, 93.956 and spread over 26.270–26.329 N, 93.933–93.982 E, sit on a small network of 18 unnamed residential and unclassified roads (16.8 km). In OSM, that network has only one road link to the rest of the district: an unnamed unclassified road, 2.7 km long, running west from 26.2816, 93.9385 to 26.2796, 93.9127 (OSM way 384150098). About 80 m of it is under water, between 26.2802, 93.9325 and 26.2799, 93.9318, roughly 600 m west of where it enters the cluster. That single wet stretch is why all 1,764 buildings show as cut off; normally they are 32–40 km by road from the base.

It is the same cluster and the same blocked road as before the fixes. It grew from 1,037 buildings because 727 buildings around it were `no_road_within_500m` under the junction rule. Their nearest road is a median 130 m away, on the cluster's own roads; their nearest junction was a median 376 m away. Of the 1,764, 35 are attached to the blocked road itself, on the cluster's side of the water. The cluster is 6 km inside the district line and 12 km from the edge of the analysis area, so it is not a boundary effect. It is only as good as OSM: an unmapped track, or a raised road that stays above 80 m of shallow water, would reconnect it.

These are radar estimates and have **not** been validated on the ground.

## Accuracy (Week 3): single-date water detection on Sen1Floods11

**What is scored.** Only the single-date water rule is scored, against the hand-labelled chips of [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11) (Bonafilia et al. 2020). Each chip is 512 × 512 pixels of Sentinel-1 VV and VH in dB, at 10 m in EPSG:4326. Labels are 1 water, 0 not water, −1 no data. `floodroute/evaluate.py` re-implements the rule in numpy/scipy on each chip, with the same settings as `floodroute/earth.py`:

1. VH band, circular mean of 50 m radius (5 pixels) on dB values, like Earth Engine's `focal_mean(50, 'circle', 'meters')`. The disc holds the 81 pixels within 5 pixels of the centre. NaN pixels and pixels past the chip edge are left out of the mean.
2. Water = smoothed VH < −22 dB.
3. Water groups smaller than 8 pixels are removed (8-connected, like `connectedPixelCount`).

These parts of the pipeline are **not** applied:

- **Permanent-water removal**: Sen1Floods11 labels all water, permanent or not.
- **Slope < 5°**: the chips carry no terrain.
- **"New water" change detection**: there is no before image.

**Metrics.** Scores are for the water class, pixel by pixel. TP, FP and FN are **summed over all chips** in a set, not averaged per chip. Label −1 pixels are ignored everywhere. Pixels with no radar (VH is NaN) are never called water, as in the pipeline, so labelled water there counts as missed. The test split has 73,408 such labelled pixels, 51,093 of them water, in 5 chips. Splits are the official files: train 252, valid 89, test 90, and the held-out Bolivia event 15 chips, 446 in all.

**Baselines.**

- **Otsu**: one Otsu threshold per chip, computed on that chip's smoothed VH (256 bins). The same 8-pixel clean-up follows. Only the threshold changes.
- **Train-tuned**: the single threshold from −30 to −12 dB (0.5 dB steps) with the highest summed IoU on the **train split only**. That threshold is −23 dB. It was then scored once on test. Valid and test were never used to choose anything.

| Method | Set | IoU | Precision | Recall | F1 |
|---|---|---|---|---|---|
| **Rule as is (−22 dB)** | **Test (90 chips)** | **0.588** | **0.754** | **0.727** | **0.740** |
| Rule as is (−22 dB) | Bolivia, held out (15) | 0.692 | 0.864 | 0.776 | 0.818 |
| Rule as is (−22 dB) | All hand-labelled (446) | 0.536 | 0.697 | 0.699 | 0.698 |
| Otsu per chip | Test | 0.291 | 0.312 | 0.811 | 0.451 |
| Otsu per chip | Bolivia | 0.527 | 0.558 | 0.903 | 0.690 |
| Otsu per chip | All hand-labelled | 0.242 | 0.257 | 0.804 | 0.389 |
| Train-tuned (−23 dB) | Test | 0.588 | 0.806 | 0.684 | 0.740 |
| Train-tuned (−23 dB) | Bolivia | 0.647 | 0.898 | 0.699 | 0.786 |
| Train-tuned (−23 dB) | All hand-labelled | 0.540 | 0.766 | 0.647 | 0.702 |
| Rule as is (−22 dB) | Chips touching Golaghat district (11) | 0.527 | 0.848 | 0.582 | 0.690 |
| Otsu per chip | Chips touching Golaghat district | 0.439 | 0.494 | 0.798 | 0.610 |
| Train-tuned (−23 dB) | Chips touching Golaghat district (3 are train chips) | 0.502 | 0.860 | 0.546 | 0.668 |

In plain words:

- **On the test split, the −22 dB rule gets about 59% IoU (F1 0.74).** About three in four pixels it calls water are water, and it finds about three in four water pixels.
- **Tuning the threshold on train does not help on test.** Train picked −23 dB, only 1 dB away. On test it ties with −22 dB (IoU 0.58777 against 0.58780): it trades recall for precision. On train, IoU stays between 0.50 and 0.51 from −24 to −22 dB, so the result is not sensitive to the exact number.
- **Per-chip Otsu is much worse here.** Many chips have little water (the median Otsu threshold is −18 dB), so Otsu likely splits land into two classes and calls the darker land water. Its recall is high (0.81) and its precision is low (0.31). This is Otsu run on single 512-pixel chips. The dataset's own Otsu labels (`S1OtsuLabelHand`) were not downloaded or compared.
- **Bolivia, never used for anything, scores higher than test** (IoU 0.69). That is one event of 15 chips, so treat it as one data point, not a trend.

**Per event** (IoU over all hand-labelled chips of each event; the tuned column includes the train chips used to choose −23 dB):

| Event | Chips | Water share | IoU −22 dB | Precision | Recall | IoU Otsu | IoU −23 dB |
|---|---|---|---|---|---|---|---|
| **Bolivia (held out)** | 15 | 15.9% | **0.692** | 0.864 | 0.776 | 0.527 | 0.647 |
| Ghana | 53 | 6.3% | 0.456 | 0.800 | 0.515 | 0.117 | 0.400 |
| **India** | 68 | 12.4% | **0.514** | 0.839 | 0.571 | 0.252 | 0.487 |
| Mekong | 30 | 24.1% | 0.801 | 0.959 | 0.829 | 0.564 | 0.779 |
| Nigeria | 18 | 23.5% | 0.646 | 0.956 | 0.666 | 0.330 | 0.597 |
| Pakistan | 28 | 7.5% | 0.201 | 0.241 | 0.548 | 0.147 | 0.221 |
| Paraguay | 67 | 8.4% | 0.504 | 0.630 | 0.716 | 0.228 | 0.500 |
| Somalia | 26 | 6.5% | 0.155 | 0.192 | 0.449 | 0.115 | 0.153 |
| Spain | 30 | 13.2% | 0.666 | 0.763 | 0.839 | 0.323 | 0.687 |
| Sri Lanka | 42 | 11.8% | 0.661 | 0.841 | 0.756 | 0.315 | 0.688 |
| USA | 69 | 4.6% | 0.475 | 0.571 | 0.738 | 0.115 | 0.513 |

- **India**: the Sen1Floods11 India event is a flood in **Assam** (Sentinel-1 image of 12 Aug 2016). Its chips cover about 92.4–94.0° E, 25.7–27.3° N, which is the Brahmaputra valley around Golaghat. It scores IoU 0.51. Precision is high (0.84), but the rule finds only 57% of the labelled water. Missed water is the main error there.
- **Golaghat itself**: 11 India chips touch the Golaghat district boundary (from `data/Golaghat_Assam_gaul2025.geojson`). 3 are train, 4 valid and 4 test. On them the −22 dB rule scores IoU 0.53, precision 0.85 and recall 0.58, the same pattern as the whole India event. When this rule calls a pixel water in this landscape it is usually right, but it misses about 4 in 10 water pixels. Per-chip IoU on these 11 chips ranges from 0.01 to 0.76 (listed in `eval/results.json`). These are chips from 2016 on any split, not the August 2026 flood mapped above.
- **Pakistan and Somalia** are the weakest (IoU 0.20 and 0.16). Precision is under 0.25, so most pixels called water there are not water. A likely cause is dry, smooth ground, such as sand, bare soil or dry riverbeds, which is also dark in VH; I have not checked this chip by chip.
- **Mekong and Nigeria**, with large open water bodies, score best.

**Examples** (test split, rule at −22 dB; left: VH radar, −30 to −5 dB grey; middle: hand label; right: prediction; blue water, light grey not water, dark grey no data). Picked automatically from the 33 test chips that have at least 5% water and radar on every labelled pixel. The median IoU of those 33 chips is 0.52.

- Good, `Sri-Lanka_534068`, IoU 0.996. Mostly open water, the easy case.
  ![Good example](docs/eval/good_Sri-Lanka_534068.png)
- Typical, `Spain_7370579`, IoU 0.60. Flooded fields are found, but the 50 m smoothing rounds off their edges and thin water such as the river is lost.
  ![Typical example](docs/eval/typical_Spain_7370579.png)
- Bad, `Ghana_313799`, IoU 0.01. The labelled water is only slightly darker than the land around it, so almost none of it falls below −22 dB.
  ![Bad example](docs/eval/bad_Ghana_313799.png)

**Limits, in plain words.**

- **Only single-date water detection is scored.** That is the core of `water_after.tif`, the layer the road, settlement and building steps read. The "new water" change detection (after ÷ before > 1.25) is **not validated**. Neither are permanent-water removal, the slope filter, the seam fill, or anything built on the water mask: which roads are blocked, cut-off places and buildings, and routes. A 0.53 IoU at pixel level does not tell how often a road is wrongly called blocked or open.
- **The chips come from other places and years**: 11 flood events from 2016 to 2019. Only the India event (Assam, August 2016) is near Golaghat, and none of the chips are from the 2026 flood. Accuracy on another date, with other soil moisture, crops and water depth, could be better or worse.
- **These are pixel scores on 10 m chips.** The pipeline runs in Earth Engine on full mosaics and exports at 20 m. The chips are in degrees, so near the equator a pixel is 10 m by 10 m, but at Spain's latitude it is narrower east–west. The 5-pixel disc is then slightly smaller than 50 m across in that direction.
- **The labels are hand-drawn by the dataset's authors.** They are a reference, not perfect truth.
- **The good example is an easy chip** (almost all open water). It was picked automatically as the highest IoU, so it shows the best case, not a usual one.

**Reproduce.** Sen1Floods11 is not stored in this repository. Download the hand-labelled S1 chips, labels and splits (about 930 MB) into `data/sen1floods11/`, which is git-ignored:

```bash
B=gs://sen1floods11/v1.1
mkdir -p data/sen1floods11/{S1Hand,LabelHand,splits}
gsutil -m cp "$B/splits/flood_handlabeled/flood_*_data.csv" data/sen1floods11/splits/
gsutil -m rsync -r $B/data/flood_events/HandLabeled/LabelHand data/sen1floods11/LabelHand
gsutil -m rsync -r $B/data/flood_events/HandLabeled/S1Hand data/sen1floods11/S1Hand
```

```bash
.venv/bin/python -m floodroute.evaluate
```

It takes about a minute. If `data/Golaghat_Assam_gaul2025.geojson` exists (the Week 1 pipeline saves it), it also scores the chips that touch that district (`--district-geojson` picks another file). It writes `eval/results.json` (all scores, TP/FP/FN counts, the train sweep and the Otsu thresholds), `eval/per_event.csv` and the three PNGs in `docs/eval/`.

**Credit.** Sen1Floods11 was made by Cloud to Street. Cite it as: Bonafilia, D., Tellman, B., Anderson, T., Issenberg, E. 2020. *Sen1Floods11: a georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1.* CVPR Workshops 2020, pp. 210–211. **Licence:** I could not find an open licence. The GitHub repository has no licence file, and the dataset's STAC catalog lists its licence as "proprietary". Its README asks users to cite the paper above. Only scores and three example images derived from it are in this repository; the chips themselves are not.

## Data sources

| Data | Use | Licence / terms |
|---|---|---|
| Copernicus Sentinel-1 GRD (`COPERNICUS/S1_GRD`) | Radar water maps | Copernicus Sentinel data, free and open (contains modified Copernicus Sentinel data 2026) |
| FAO GAUL 2025 level 2 (`FAO/GAUL/2025/level2`) | District boundary | See its Earth Engine catalog page |
| JRC Global Surface Water 1.4 (`JRC/GSW1_4/GlobalSurfaceWater`) | Permanent water removed | See its Earth Engine catalog page |
| SRTM 30 m (`USGS/SRTMGL1_003`) | Slope filter | See its Earth Engine catalog page |
| OpenStreetMap, via OSMnx | Roads and place names | © OpenStreetMap contributors, ODbL 1.0 |
| Google Open Buildings v3 (`GOOGLE/Research/open-buildings/v3/polygons`) | Building counts | CC BY 4.0 |
| Sen1Floods11 v1.1, hand-labelled chips (Bonafilia et al. 2020, Cloud to Street) | Accuracy check (Week 3) | No open licence found (STAC: "proprietary"); cite the paper. Not stored in this repository |

## Tests

```bash
.venv/bin/python -m pytest
```

The tests cover date parsing, the pass/track selection (including the buffered analysis area), no-data handling in the masks, the slice-seam fill (thin seams filled; swath edges, wide gaps and wide patches with thin tongues left alone), the road-status rules, clipping areas and road lengths to the district, routing status (cut_off, long_detour, unknown-road flags), and the settlement-cell statuses, counts and cut-off clusters, including attaching a cell to the nearest road edge (open edge, the dry side of a blocked edge, beyond the water, in the water, between two water runs, and edges whose geometry runs backwards), on small hand-made rasters and NetworkX graphs. The Week 3 tests cover the accuracy metrics (IoU, precision, recall and F1 on tiny arrays, label no-data ignored, counts summed over chips), the 50 m circular mean filter (disc shape, NaN handling, edges), the 8-connected small-group removal, Otsu's threshold and reading the split files; they need no Sen1Floods11 download. They use mocked Earth Engine responses and no network calls, so no login is needed.

## License

MIT, see [LICENSE](LICENSE).
