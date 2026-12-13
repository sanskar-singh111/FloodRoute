"""West Champaran, 29 Sep 2026: NASA's MODIS image beside our Sentinel-1 new-water map, for a qualitative look.

    docs/img/west_champaran_vs_modis.png

NASA's image (floodingindianepal_amo_20260929_lrg.jpg, Aqua MODIS bands 7-2-1, 1738 x 1159 px) is from
https://science.nasa.gov/earth/earth-observatory/rains-swamp-the-gandak-river/ and is kept in data/modis/
(not in git). NASA gives no coordinates for it. Its extent below was fitted by lining up the white
India-Nepal border NASA drew on the image with the FAO GAUL 2025 border (a lat/lon stretch and shift):
half the border points fall within 1.6 px (about 300 m) of the drawn line, 90% within 7 px. Good enough
to look at; not for measuring anything.

    .venv/bin/python scripts/make_modis_figure.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from PIL import Image  # noqa: E402
from rasterio.features import geometry_mask  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from floodroute.area import analysis_polygon, district_polygon  # noqa: E402
from make_breach_figure import BREACHES  # noqa: E402
from make_figures import GREY_BG, NEW, OUTLINE, scale_bar  # noqa: E402

MODIS_JPG = "data/modis/floodingindianepal_amo_20260929_lrg.jpg"
MODIS_EXTENT = (82.786520, 85.718350, 26.126331, 28.015162)  # west, east, south, north (fitted, see above)
CREDIT = ("Left: NASA Earth Observatory images by Lauren Dauphin, using MODIS data from NASA EOSDIS LANCE and "
          "GIBS/Worldview (placed by matching the India-Nepal border drawn on it).\n"
          "Right panel: permanent river channel removed (JRC Global Surface Water), so the normal riverbed appears "
          "blank; NASA's image shows all water.\n"
          "Right: contains modified Copernicus Sentinel data 2026; radar estimate, not validated on the ground.")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--outputs", default="outputs/Pashchimi_Champaran_2026-09-29", type=Path)
    p.add_argument("--modis", default=MODIS_JPG, type=Path)
    p.add_argument("--out", default="docs/img/west_champaran_vs_modis.png", type=Path)
    a = p.parse_args(argv)

    run = json.loads((a.outputs / "run.json").read_text())
    district = district_polygon(run["inputs"]["state"], run["inputs"]["district"])
    analysis = analysis_polygon(district, run["settings"]["analysis_buffer_km"])
    west, south, east, north = analysis.bounds
    lat = (south + north) / 2
    aspect = 1 / math.cos(math.radians(lat))

    with rasterio.open(a.outputs / "new_water.tif") as src:
        new = src.read(1)
        transform, tb = src.transform, src.bounds
    img = np.ma.masked_array((new == 1).astype(np.uint8),
                             mask=geometry_mask([analysis], out_shape=new.shape, transform=transform))

    panel_w = 5.2
    panel_h = panel_w * (north - south) * aspect / (east - west)
    fig, axes = plt.subplots(1, 2, figsize=(2 * panel_w + 0.3, panel_h + 1.1), dpi=150)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.11, wspace=0.03)
    outline = gpd.GeoSeries([district], crs="EPSG:4326").boundary

    w, e, s, n = MODIS_EXTENT
    axes[0].imshow(Image.open(a.modis), extent=(w, e, s, n), interpolation="antialiased")
    outline.plot(ax=axes[0], color="#ffe14d", lw=0.7)
    axes[0].set_title("NASA MODIS (Aqua), 29 Sep 2026: water is dark blue", fontsize=9.5, loc="left")

    axes[1].imshow(img, cmap=ListedColormap([GREY_BG, NEW]), vmin=-0.5, vmax=1.5,
                   extent=(tb.left, tb.right, tb.bottom, tb.top), interpolation="nearest")
    outline.plot(ax=axes[1], color=OUTLINE, lw=0.7)
    axes[1].set_title("FloodRoute, Sentinel-1, 29 Sep 2026: new water since 17 Sep", fontsize=9.5, loc="left")

    for ax, mark_edge in zip(axes, ("black", "white")):
        for plat, plon in BREACHES.values():
            ax.plot(plon, plat, marker="X", ms=8, color="#d62d20", mec=mark_edge, mew=1.0, zorder=5)
        ax.set_xlim(west, east)
        ax.set_ylim(south, north)
        ax.set_aspect(aspect)
        ax.set_xticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#999999")
            sp.set_linewidth(0.6)
    scale_bar(axes[0], analysis.bounds, lat, color="white")
    scale_bar(axes[1], analysis.bounds, lat)
    fig.text(0.01, 0.015, CREDIT + "  Red X: embankment breaches, 28-29 Sep (village centres).",
             fontsize=6.5, color="#444444", ha="left", va="bottom")
    fig.savefig(a.out, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"wrote {a.out} ({a.out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
