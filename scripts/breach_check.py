"""West Champaran breach check: new water at and around each breach village, against the district average.

Reproduces the breach-point table in the README. For each run folder it reads run.json and
new_water.tif and prints, for each village:

- whether the village point itself is new water, dry or has no radar data;
- the distance to the nearest new-water pixel;
- the share of land within 2 km that is new water, next to the district's share.

A point counts as "above the district average" only at twice the district share or more;
anything less is "inconclusive". The points are village centres from Google Maps, not the exact
breach points on the embankment.

    .venv/bin/python scripts/breach_check.py
    .venv/bin/python scripts/breach_check.py outputs/Pashchimi_Champaran_2026-09-29 outputs/Pashchimi_Champaran_2026-10-08

The 8 Oct folder comes from a flood-only run with the 8 Oct pass (track 158) and the 14 Sep pass
on the same track as the before image.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.windows import from_bounds

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from make_breach_figure import BREACHES  # noqa: E402  (village centres, Google Maps)

DEFAULT_RUNS = [
    ROOT / "outputs" / "Pashchimi_Champaran_2026-09-29",
    ROOT / "outputs" / "Pashchimi_Champaran_2026-10-08",
]
RADIUS_M = 2000
CLEAR = 2.0  # "clearly above the average": at least twice the district share
UTM_45N = Transformer.from_crs(4326, 32645, always_xy=True)  # West Champaran lies in UTM zone 45N
WATER, DRY, NO_DATA = 1, 0, 255


def check_point(tif: Path, lat: float, lon: float) -> dict:
    """At-point state, nearest new water (m) and new-water share within RADIUS_M of one point."""
    with rasterio.open(tif) as src:
        win = from_bounds(lon - 0.05, lat - 0.05, lon + 0.05, lat + 0.05, src.transform)
        win = win.round_offsets().round_lengths()
        a = src.read(1, window=win, boundless=True, fill_value=NO_DATA)
        t = src.window_transform(win)
    rows, cols = np.indices(a.shape)
    x, y = UTM_45N.transform(t.c + (cols + 0.5) * t.a, t.f + (rows + 0.5) * t.e)
    x0, y0 = UTM_45N.transform(lon, lat)
    dist = np.hypot(x - x0, y - y0)
    near, wet, nodata = dist <= RADIUS_M, a == WATER, a == NO_DATA
    at = a[np.unravel_index(dist.argmin(), dist.shape)]
    seen = near & ~nodata
    return {
        "at_point": {WATER: "water", DRY: "dry"}.get(int(at), "no data"),
        "nearest_m": float(dist[wet].min()) if wet.any() else None,
        "share": float((wet & near).sum() / seen.sum()) if seen.any() else None,
        "no_data_share": float(nodata[near].mean()),
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="*", type=Path, default=DEFAULT_RUNS, help="run folders")
    args = parser.parse_args(argv)
    for folder in args.runs:
        run = json.loads((folder / "run.json").read_text())
        sel, areas = run["selection"], run["areas_ha"]
        avg = areas["new_water"] / areas["district"]
        print(f"\n{folder.name}: after {sel['after_dates'][0]}, before {sel['before_dates'][0]}, "
              f"{sel['pass'].lower()} track {sel['track']}")
        print(f"  district new water {areas['new_water']:,.0f} of {areas['district']:,.0f} ha = {avg:.1%}")
        for name, (lat, lon) in BREACHES.items():
            r = check_point(folder / "new_water.tif", lat, lon)
            nearest = "none nearby" if r["nearest_m"] is None else f"{r['nearest_m']:,.0f} m"
            if r["share"] is None:
                share_txt, verdict = "no radar data", "inconclusive"
            else:
                share_txt = f"{r['share']:.1%} vs district {avg:.1%} ({r['share'] / avg:.1f}x)"
                verdict = "above the district average" if r["share"] >= CLEAR * avg else "inconclusive"
            print(f"  {name:22s} point {r['at_point']}; nearest new water {nearest}; "
                  f"within 2 km {share_txt}; no data {r['no_data_share']:.0%} -> {verdict}")


if __name__ == "__main__":
    main()
