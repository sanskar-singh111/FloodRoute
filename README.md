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

Roads, routing, a web app and machine learning are planned for later weeks.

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

## Tests

```bash
.venv/bin/python -m pytest
```

The tests cover date parsing, the pass/track selection and no-data handling in the masks. They feed in mocked Earth Engine responses, so no login is needed.

## License

MIT, see [LICENSE](LICENSE).
