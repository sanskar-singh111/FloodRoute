# FloodRoute
**Live demo:** [floodroute.streamlit.app](https://floodroute.streamlit.app/)![Roads by status in Golaghat, Assam, on 10 Aug 2026](docs/img/golaghat_roads.png)

FloodRoute maps flood water from Sentinel-1 radar, marks which roads are under water, and finds which buildings can still be reached from a base by a dry road.

Golaghat district, Assam, 10 Aug 2026: 1,160 buildings in flood water, 5,507 cut off from the base in Golaghat town, and 7,952 with a long detour (buildings as mapped in 2023).

Water detection scores IoU 0.59 on the Sen1Floods11 test set, and precision 0.85 / recall 0.58 on the chips around Golaghat. These are conservative estimates, likely an undercount.

## How it works

1. **Water.** Two Sentinel-1 radar passes (29 Jul and 10 Aug 2026) are compared in Google Earth Engine. Smooth, dark pixels on 10 Aug are surface water; pixels that darkened since 29 Jul are new water. Permanent rivers and steep slopes are removed.
2. **Roads.** The OpenStreetMap road network is sampled every 10 m against the water mask. A road with 40 m or more of continuous water is marked likely blocked.
3. **Buildings.** Google Open Buildings are counted on a 100 m grid. Each cell is attached to the nearest point on the nearest road.
4. **Routes.** Shortest routes from the base are computed twice: on all roads, and on dry roads only. A cell is cut off if no dry route exists, and has a long detour if the dry route is more than 1.5 times the normal one.
5. **Accuracy.** The water rule is scored pixel by pixel against the hand-labelled chips of Sen1Floods11.

| Radar, 10 Aug 2026 | Water mask | Roads by status |
|---|---|---|
| ![Sentinel-1 VH radar](docs/img/golaghat_radar.png) | ![Surface water and new water](docs/img/golaghat_water.png) | ![Roads by status](docs/img/golaghat_roads.png) |

Full method and results: [docs/methods.md](docs/methods.md).

## Run the app

The app reads the Golaghat results in `demo/golaghat/` (15 MB). It needs no Earth Engine login. You need [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/sanskar-singh111/FloodRoute.git
cd FloodRoute
uv venv --python 3.12
uv pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

It opens a map with toggleable layers (surface water, new water, roads by status, settlement cells by status, the base), a picker that draws the dry route to an OSM place with its normal and dry distance, and a panel with the key numbers.

## Run the pipeline

This needs a Google Cloud project registered for Earth Engine.

```bash
.venv/bin/earthengine authenticate
cp .env.example .env    # then set EE_PROJECT=<your cloud project id>

# 1. Water masks (Earth Engine): writes outputs/Golaghat_2026-08-10/
.venv/bin/python -m floodroute.flood --state Assam --district Golaghat \
    --before 2026-07-15 2026-07-31 --after 2026-08-10 2026-08-11

# 2. Road status, places and dry routes (OpenStreetMap)
.venv/bin/python -m floodroute.access --state Assam --district Golaghat --after-date 2026-08-10

# 3. Buildings and access (Earth Engine for the building grid)
.venv/bin/python -m floodroute.settlements --state Assam --district Golaghat --after-date 2026-08-10

# 4. Optional: accuracy on Sen1Floods11 (download described in docs/methods.md)
.venv/bin/python -m floodroute.evaluate

# 5. Rebuild the app data and the images in docs/img/
.venv/bin/python scripts/make_demo.py --state Assam --district Golaghat --after-date 2026-08-10 \
    --base-name "Golaghat town" --default-place "Uriamghāt"
.venv/bin/python scripts/make_figures.py
```

Tests need no login or network:

```bash
.venv/bin/python -m pytest
```

## Limitations

- **Not validated on the ground.** All results are radar estimates.
- **Water is missed more often than it is invented.** Around Golaghat the rule finds about 6 in 10 water pixels. Water under trees or in towns is often missed. So blocked roads and affected buildings are likely undercounted.
- **Only single-date water detection is scored.** New water, blocked roads, cut-off buildings and routes are not scored.
- **Buildings are from 2023.** Newer buildings are not counted.
- **Roads are as mapped in OpenStreetMap.** An unmapped track, or a raised road above shallow water, can change a result.
- **No radar data** covers a strip in the north-west of the district (2.5% of its area). Roads there are flagged, not judged.
- **Built for plains river floods (Assam, Bihar)**. Not suitable for hill flash floods or landslides.
## Timeline

- **Oct 2026**: idea and Earth Engine prototype for the ORBITRON hackathon, by Team Backscatter. The idea submission is in [docs/ORBITRON_idea_submission.pdf](docs/ORBITRON_idea_submission.pdf); its numbers come from that earlier prototype, not from this code.
- **Dec 2026**: rebuilt as a Python tool and app, by Sanskar Singh.

## Credits

- FAO GAUL 2025 (CC BY 4.0), district outline simplified
- Google Open Buildings v3 (CC BY 4.0), aggregated to a 100 m building-count grid
- © OpenStreetMap contributors (ODbL), roads and places, simplified and with flood status added
- Contains modified Copernicus Sentinel data 2026
- JRC Global Surface Water and SRTM, used in processing
- Sen1Floods11 (Bonafilia et al. 2020), used for scoring only, no data redistributed
- Base map © CARTO, map data © OpenStreetMap contributors

Code licence: MIT, see [LICENSE](LICENSE).
