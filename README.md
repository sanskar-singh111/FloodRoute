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

It opens a map with toggleable layers (surface water, new water, roads by status, settlement cells by status, the base), a picker that draws the dry route to an OSM place with its normal and dry distance, and a panel with the key numbers. A district picker in the sidebar lists every folder in `demo/`: Golaghat (the default) and West Champaran, Bihar (Gandak flood, Sep 2026).

## Run it on your own district

FloodRoute runs on any Indian district hit by a plains river flood. You give the district, the date of the flood and a base; it picks the radar dates itself.

**Setup, once.** You need [uv](https://docs.astral.sh/uv/) and your own Google Cloud project registered for Earth Engine ([non-commercial use is free](https://earthengine.google.com/noncommercial/)).

```bash
git clone https://github.com/sanskar-singh111/FloodRoute.git
cd FloodRoute
uv venv --python 3.12
uv pip install -r requirements.txt
.venv/bin/earthengine authenticate      # signs in with your Google account in the browser
cp .env.example .env                    # then set EE_PROJECT=<your cloud project id>
```

**Names.** District and state names are as in FAO GAUL 2025, which is not always the everyday name: West Champaran is `Pashchimi Champaran`. A name that is not found stops the run and lists the closest names. To see the radar passes over a district:

```bash
.venv/bin/python -m floodroute.scenes --state Bihar --district "Pashchimi Champaran" --start 2026-08-29 --end 2026-10-08
```

**Run.** One command, for example the Gandak flood of 28 Sep 2026:

```bash
.venv/bin/python -m floodroute.run --state Bihar --district "Pashchimi Champaran" \
    --event-date 2026-09-28 --base "Bettiah, Bihar"
```

It lists the Sentinel-1 passes over the district and chooses two:

- **after**: the first pass after the event date (within 10 days, `--after-days`) that covers at least 80% of the district;
- **before**: the latest pass on the same track at least 3 days before the event date (within 30 days, `--before-days`).

It prints both with the reason, asks y/n (`--yes` skips the question), then runs flood, roads, access and settlements with the same settings as Golaghat. The base can be a place name (looked up in OpenStreetMap's Nominatim) or `LAT,LON`; it must be inside the district or its 5 km buffer. The results and a one-page `summary.md` (dates, water, blocked roads, buildings, the largest cut-off area) go to `outputs/<district>_<after date>/`. If the flood masks for the chosen dates already exist there, they are reused.

OpenStreetMap roads and places come from [Geofabrik](https://download.geofabrik.de/asia/india.html) India zone extracts, downloaded once into `data/osm/` (110 to 560 MB each): the zone that contains the district and its 5 km buffer, or the two zones it straddles (West Champaran needs the eastern and central zones). The extract date is recorded in `run.json` and `summary.md`. `--osm-source overpass` uses the Overpass API instead.

**Routes stay in India.** Where the 5 km buffer crosses the international border, the part outside India is dropped from the road network, so no route runs through Nepal, Bangladesh or another neighbour: a route through another country is not practical for Indian rescue teams. The border is India's outline in FAO GAUL 2025 (the states with `GAUL0_NAME = India`, dissolved), the same dataset as the district outlines, so the district itself is never cut. `summary.md` says when this happened and how much was left out (807 km² for West Champaran, nothing for Golaghat). Water is still mapped over the whole buffer.

**How long it takes.** West Champaran (5,232 km²) took about 45 minutes to an hour of mostly Earth Engine time: about 2 minutes to choose the passes and map the water, 3 minutes for roads and access, and 35 to 45 minutes to count buildings on a 100 m grid in Earth Engine (the slow step; it varies with Earth Engine's load). The direct building cross-check is given up after 5 minutes. The first run in a region also downloads its Geofabrik extracts (250 to 560 MB each). Tiles are saved under `outputs/<district>_<date>/tiles/` as they arrive, so a run that stops resumes where it left off: run the same command again, adding `--start-at access` or `--start-at buildings` to skip the steps that finished.

**Add it to the app.**

```bash
.venv/bin/python scripts/make_demo.py --state Bihar --district "Pashchimi Champaran" \
    --after-date 2026-09-29 --name "West Champaran"
```

This writes `demo/west_champaran/`; the app lists it on the next start. A demo folder must stay under 25 MB: for a large district the map shapes are simplified a little more until it fits (the numbers shown come from the results, not from those shapes), and `demo.json` records how much.

**Limits.**

- **Plains river floods only.** The method needs water that stands on flat land until the next radar pass, 1 to 12 days later. It does not work for flash floods in hills or landslides: that water drains within hours, slopes over 5° are removed, and radar is unreliable on steep terrain (shadow and layover). Short urban waterlogging is also missed.
- **A radar estimate, not validated** for your district. The water rule has been scored only on Sen1Floods11 chips; around Golaghat it found about 6 in 10 water pixels, so expect an undercount.
- **One date pair.** The after pass is a snapshot: water that came and went before it, or arrived after it, is not seen.
- Where GAUL's India border lies a little outside OpenStreetMap's (and so outside the Geofabrik zones), thin slivers have no roads: 8 km² of West Champaran's buffer, recorded in `run.json`.

### First test: West Champaran, Gandak flood, Sep 2026

The Gandak reached a record level at Bagaha and breached the Champaran embankment on the night of 28 to 29 Sep 2026, at Khairatwa (Bagaha-1) and Phuliyakhad (Bairia). With event date 28 Sep and base "Bettiah, Bihar", `floodroute.run` chose the 29 Sep descending pass on track 19 as the after image (100% of the district) and 17 Sep on the same track as the before image.

![West Champaran: new water on 29 Sep with the Gandak and the breach points](docs/img/west_champaran_new_water.png)

| | West Champaran, 29 Sep 2026 |
|---|---|
| Surface water in the district | 42,300 ha |
| New water since 17 Sep | 39,030 ha (7.5% of the district) |
| Roads likely blocked | 317 of 9,357 km (3.4%); main roads 7 of 521 km |
| Buildings in the district (Open Buildings, 2023) | 788,102 |
| In flood water | 3,080 |
| Cut off from the base (Bettiah) | 9,415, in 114 groups |
| Long detour (dry route over 1.5x) | 45,512 |
| Largest cut-off group | 1,773 buildings near 27.099, 83.962, sealed by 2 flooded roads |

In this run, the four trans-Gandak blocks (Piprasi, Madhubani, Bhitaha and Thakrahan), mostly between the Gandak and the Uttar Pradesh border, hold 94% of the long-detour buildings and 45% of the cut-off buildings; the largest cut-off group (1,773 buildings) is in Piprasi. The block boundaries are OpenStreetMap administrative boundaries at admin level 6; [`scripts/trans_gandak_check.py`](scripts/trans_gandak_check.py) reproduces these numbers from the run folder and draws the map below.

![West Champaran: cut-off and long-detour buildings and the trans-Gandak blocks](docs/img/trans_gandak.png)

About 40 to 44% of the 29 Sep new water lies more than 3 km from the main Gandak and may be rainwater standing in fields, so some of the road blocks and cut-offs above may come from standing rain rather than the river flood. This has not been verified.

The road network leaves out 807 km² of the 5 km buffer that lies in Nepal. The direct building cross-check in Earth Engine timed out, so the count is the 100 m grid's. Full numbers are in `outputs/Pashchimi_Champaran_2026-09-29/summary.md` when you run it, and in `demo/west_champaran/`.

**The breach-point check was inconclusive on both passes.** Within 2 km of each village centre, the share of land with new water was no higher than the district average, on both passes:

| After pass (before pass) | Village | At the point | Nearest new water | New water within 2 km | District average |
|---|---|---|---|---|---|
| 29 Sep (17 Sep), descending, track 19 | Khairatwa | dry | 407 m | 6.8% | 7.5% |
| | Phuliyakhad | dry | 828 m | 3.3% | 7.5% |
| 8 Oct (14 Sep), ascending, track 158 | Khairatwa | dry | 1.1 km | 0.1% | 0.8% |
| | Phuliyakhad | dry | 1.6 km | 0.1% | 0.8% |

"Inconclusive" means neither point was clearly above the district average (we used twice the average as the bar). Why the check can't settle it:

- The 29 Sep image was taken at 00:19 UTC (05:49 IST), only hours after the overnight breaches, so water coming through them may not yet have spread.
- By 8 Oct, the next pass covering both villages, about 90% of the 29 Sep new water had drained: 3,952 ha in the district against 39,030 ha. That comparison is approximate, because the two passes use different tracks and before dates. (The 3 Oct pass on track 85 does not cover Khairatwa.)
- So the 12-day radar revisit most likely missed the breach flooding itself.
- The coordinates are village centres from Google Maps, not the exact breach points on the embankment.

56% of the 29 Sep new water lies within 3 km of the main Gandak (OpenStreetMap `waterway=river` named Gandak). So about 40 to 44% is more than 3 km from it: 44% counting only the main Gandak, 40% if the Burhi Gandak and the Chhoti Gandak count too. That part may be rainwater standing in fields or water from other rivers. This has not been verified.

[NASA Earth Observatory](https://science.nasa.gov/earth/earth-observatory/rains-swamp-the-gandak-river/) published a MODIS image of the same day (Aqua, 29 Sep). Below it is shown beside our map at the same extent and scale. NASA gives no coordinates for the image, so it was placed by lining up the India-Nepal border drawn on it. The flood band along the Gandak broadly matches NASA's MODIS image of the same day. Right panel: permanent river channel removed (JRC Global Surface Water), so the normal riverbed appears blank; NASA's image shows all water. MODIS is far coarser than Sentinel-1, so this is a visual check only.

![NASA MODIS image of 29 Sep beside FloodRoute's new-water map of 29 Sep](docs/img/west_champaran_vs_modis.png)

<sub>Left: NASA Earth Observatory images by Lauren Dauphin, using MODIS data from NASA EOSDIS LANCE and GIBS/Worldview. Right panel: permanent river channel removed (JRC Global Surface Water), so the normal riverbed appears blank; NASA's image shows all water.</sub>

These numbers are a radar estimate, not validated. The breach-point table comes from `scripts/breach_check.py` (it needs both run folders; the 8 Oct one is a flood-only run with the 8 Oct and 14 Sep passes). The figures are made with `scripts/make_breach_figure.py` and `scripts/make_modis_figure.py`. The second needs NASA's image in `data/modis/`; its docstring has the link.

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
