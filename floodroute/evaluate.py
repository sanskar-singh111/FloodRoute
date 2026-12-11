"""Week 3: score the single-date water rule against Sen1Floods11 hand labels.

Example:
    python -m floodroute.evaluate [--data-dir data/sen1floods11]

Sen1Floods11 (Bonafilia et al. 2020) has 446 hand-labelled 512 x 512 Sentinel-1
chips from 11 flood events. Each chip has two bands, VV and VH, in dB at 10 m in
EPSG:4326. Labels are 1 water, 0 not water, -1 no data.

Only the single-date part of the Golaghat rule is scored here. It is re-implemented in
numpy/scipy on each chip:

1. VH band, circular mean filter of 50 m radius (5 pixels) on dB values,
   like Earth Engine's focal_mean(50, 'circle', 'meters');
2. water = smoothed VH < -22 dB;
3. remove water groups smaller than 8 pixels (8-connected, like connectedPixelCount).

Not scored:
- the slope rule, because the chips have no terrain;
- permanent-water removal, because Sen1Floods11 labels all water;
- the before/after "new water" change detection, because there is no before image.

Pixels whose label is -1 are ignored in every metric. Pixels with no radar (NaN) are
never predicted as water, as in the pipeline. Their count is reported.

Outputs: eval/results.json, eval/per_event.csv and docs/eval/*.png.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage

# The same settings as the Earth Engine pipeline (floodroute/earth.py).
from .earth import MIN_CONNECTED_PX, SMOOTH_RADIUS_M, WATER_DB

PIXEL_M = 10  # Sen1Floods11 nominal resolution
RADIUS_PX = SMOOTH_RADIUS_M // PIXEL_M  # 5
SPLITS = ("train", "valid", "test", "bolivia")
LABEL_NODATA = -1
VH_BAND = 2  # rasterio band index (1-based): 1 = VV, 2 = VH

# Thresholds tried when tuning on the train split, dB.
SWEEP_DB = np.round(np.arange(-30.0, -11.99, 0.5), 2)
OTSU_BINS = 256

HELD_OUT_EVENT = "Bolivia"
DEFAULT_DISTRICT = Path("data/Golaghat_Assam_gaul2025.geojson")


# ---------------- The rule, in numpy/scipy ----------------
def circular_kernel(radius_px: int) -> np.ndarray:
    """Boolean disc: cells whose centre is within radius_px of the middle cell."""
    r = int(radius_px)
    y, x = np.mgrid[-r : r + 1, -r : r + 1]
    return (x * x + y * y) <= r * r


def focal_mean_circle(img: np.ndarray, radius_px: int = RADIUS_PX) -> np.ndarray:
    """Mean of the valid (non-NaN) pixels inside a circle around each pixel.

    NaN pixels and pixels beyond the edge are left out of the mean, as Earth Engine
    leaves out masked pixels. The output is NaN where the input pixel itself is NaN.
    """
    img = np.asarray(img, dtype="float64")
    valid = np.isfinite(img)
    k = circular_kernel(radius_px).astype("float64")
    total = ndimage.convolve(np.where(valid, img, 0.0), k, mode="constant", cval=0.0)
    count = ndimage.convolve(valid.astype("float64"), k, mode="constant", cval=0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = total / count
    out[~valid] = np.nan
    return out


EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)


def remove_small_groups(mask: np.ndarray, min_px: int = MIN_CONNECTED_PX) -> np.ndarray:
    """Keep only 8-connected groups of True pixels with at least min_px pixels."""
    mask = np.asarray(mask, dtype=bool)
    labels, n = ndimage.label(mask, structure=EIGHT_CONNECTED)
    if n == 0:
        return mask.copy()
    sizes = np.bincount(labels.ravel())
    keep = sizes >= min_px
    keep[0] = False
    return keep[labels]


def water_from_smoothed(smooth_vh: np.ndarray, threshold_db: float = WATER_DB,
                        min_px: int = MIN_CONNECTED_PX) -> np.ndarray:
    """Water = smoothed VH below threshold, small groups removed. NaN is never water."""
    with np.errstate(invalid="ignore"):
        raw = smooth_vh < threshold_db  # NaN < x is False
    return remove_small_groups(raw, min_px)


def predict_water(vh_db: np.ndarray, threshold_db: float = WATER_DB) -> np.ndarray:
    """The full single-date rule on one VH chip in dB."""
    return water_from_smoothed(focal_mean_circle(vh_db, RADIUS_PX), threshold_db)


def otsu_threshold(values: np.ndarray, bins: int = OTSU_BINS) -> float:
    """Otsu's threshold of the finite values (between-class variance maximised)."""
    v = np.asarray(values, dtype="float64")
    v = v[np.isfinite(v)]
    if v.size == 0 or v.min() == v.max():
        return float("nan")
    hist, edges = np.histogram(v, bins=bins)
    centres = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    s0 = np.cumsum(hist * centres)
    m0 = s0 / np.where(w0 > 0, w0, 1)
    m1 = (s0[-1] - s0) / np.where(w1 > 0, w1, 1)
    between = w0 * w1 * (m0 - m1) ** 2
    i = int(np.argmax(between[:-1]))  # split after bin i
    return float(edges[i + 1])


# ---------------- Metrics ----------------
@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def __iadd__(self, other: "Counts") -> "Counts":
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn
        self.tn += other.tn
        return self

    @property
    def labelled(self) -> int:
        return self.tp + self.fp + self.fn + self.tn


def confusion(pred: np.ndarray, label: np.ndarray) -> Counts:
    """Pixel counts of pred (bool) against label (1 water, 0 not, -1 no data ignored)."""
    pred = np.asarray(pred, dtype=bool)
    label = np.asarray(label)
    ok = label != LABEL_NODATA
    truth = label == 1
    p, t = pred[ok], truth[ok]
    return Counts(
        tp=int(np.count_nonzero(p & t)),
        fp=int(np.count_nonzero(p & ~t)),
        fn=int(np.count_nonzero(~p & t)),
        tn=int(np.count_nonzero(~p & ~t)),
    )


def _ratio(a: int, b: int):
    return a / b if b else None


def scores(c: Counts) -> dict:
    """IoU, precision, recall and F1 of the water class. None where undefined (0/0)."""
    return {
        "iou": _ratio(c.tp, c.tp + c.fp + c.fn),
        "precision": _ratio(c.tp, c.tp + c.fp),
        "recall": _ratio(c.tp, c.tp + c.fn),
        "f1": _ratio(2 * c.tp, 2 * c.tp + c.fp + c.fn),
        "tp": c.tp, "fp": c.fp, "fn": c.fn, "tn": c.tn,
        "labelled_pixels": c.labelled,
    }


# ---------------- Data ----------------
@dataclass
class Chip:
    name: str  # e.g. Ghana_313799
    event: str
    split: str
    smooth_vh: np.ndarray
    label: np.ndarray
    no_radar_labelled: int  # labelled pixels with NaN VH
    no_radar_water: int  # of those, labelled water
    bounds: tuple = ()  # (west, south, east, north), degrees


def read_splits(data_dir: Path) -> dict[str, str]:
    """chip name -> split, from the official flood_<split>_data.csv files."""
    out = {}
    for split in SPLITS:
        path = data_dir / "splits" / f"flood_{split}_data.csv"
        with open(path, newline="") as f:
            for row in csv.reader(f):
                if not row:
                    continue
                name = row[0].removesuffix("_S1Hand.tif")
                if name in out:
                    raise ValueError(f"{name} is in two splits")
                out[name] = split
    return out


def load_chips(data_dir: Path) -> list[Chip]:
    import rasterio

    splits = read_splits(data_dir)
    chips = []
    for name in sorted(splits):
        with rasterio.open(data_dir / "S1Hand" / f"{name}_S1Hand.tif") as ds:
            if ds.descriptions[VH_BAND - 1] not in (None, "VH"):
                raise ValueError(f"{name}: band {VH_BAND} is {ds.descriptions[VH_BAND - 1]}, not VH")
            vh = ds.read(VH_BAND).astype("float64")
            bounds = tuple(ds.bounds)
        with rasterio.open(data_dir / "LabelHand" / f"{name}_LabelHand.tif") as ds:
            label = ds.read(1)
        if vh.shape != label.shape:
            raise ValueError(f"{name}: S1 {vh.shape} vs label {label.shape}")
        bad = set(np.unique(label).tolist()) - {-1, 0, 1}
        if bad:
            raise ValueError(f"{name}: unexpected label values {bad}")
        chips.append(Chip(
            name=name, event=name.split("_")[0], split=splits[name],
            smooth_vh=focal_mean_circle(vh, RADIUS_PX).astype("float32"), label=label,
            no_radar_labelled=int(np.count_nonzero(~np.isfinite(vh) & (label != LABEL_NODATA))),
            no_radar_water=int(np.count_nonzero(~np.isfinite(vh) & (label == 1))),
            bounds=bounds,
        ))
    return chips


# ---------------- Evaluation ----------------
def total(chips, predict) -> Counts:
    c = Counts()
    for chip in chips:
        c += confusion(predict(chip), chip.label)
    return c


def fixed(threshold_db):
    return lambda chip: water_from_smoothed(chip.smooth_vh, threshold_db)


def otsu(chip: Chip) -> np.ndarray:
    t = otsu_threshold(chip.smooth_vh)
    if not np.isfinite(t):
        return np.zeros(chip.label.shape, dtype=bool)
    return water_from_smoothed(chip.smooth_vh, t)


def tune_on_train(chips: list[Chip]) -> tuple[float, list[dict]]:
    """Threshold with the highest summed IoU on the train split (ties: closest to -22)."""
    train = [c for c in chips if c.split == "train"]
    sweep = []
    for t in SWEEP_DB:
        s = scores(total(train, fixed(float(t))))
        sweep.append({"threshold_db": float(t), "iou": s["iou"], "f1": s["f1"]})
    best = max(sweep, key=lambda r: (r["iou"] or 0.0, -abs(r["threshold_db"] - WATER_DB)))
    return best["threshold_db"], sweep


def subsets(chips, district=None):
    out = {
        "test": [c for c in chips if c.split == "test"],
        "bolivia": [c for c in chips if c.split == "bolivia"],
        "all_hand_labelled": chips,
    }
    if district is not None:
        out["district_overlap"] = chips_in_district(chips, district)
    return out


def chips_in_district(chips, geojson: Path) -> list[Chip]:
    """Chips (any split) whose footprint touches the district polygon (EPSG:4326)."""
    import geopandas as gpd
    from shapely.geometry import box

    area = gpd.read_file(geojson).to_crs(4326).union_all()
    return [c for c in chips if box(*c.bounds).intersects(area)]


def per_chip_iou(chips, predict) -> list[tuple[Chip, float | None, float]]:
    """(chip, IoU, water fraction of labelled pixels)."""
    out = []
    for chip in chips:
        c = confusion(predict(chip), chip.label)
        water = (c.tp + c.fn) / c.labelled if c.labelled else 0.0
        out.append((chip, scores(c)["iou"], water))
    return out


def pick_examples(rows, min_water=0.05):
    """Good, typical and bad test chips by IoU, among chips with radar on every labelled
    pixel and at least min_water of the labelled pixels water."""
    cand = sorted((r for r in rows if r[1] is not None and r[2] >= min_water
                   and r[0].no_radar_labelled == 0), key=lambda r: r[1])
    if len(cand) < 3:
        raise ValueError("not enough test chips with water to pick examples")
    return {"good": cand[-1], "typical": cand[len(cand) // 2], "bad": cand[0]}


# ---------------- Pictures ----------------
WATER_RGB = (31, 120, 180)
DRY_RGB = (235, 235, 235)
NODATA_RGB = (120, 120, 120)
GAP_PX = 8


def _mask_rgb(water: np.ndarray, nodata: np.ndarray) -> np.ndarray:
    rgb = np.empty(water.shape + (3,), dtype="uint8")
    rgb[:] = DRY_RGB
    rgb[water] = WATER_RGB
    rgb[nodata] = NODATA_RGB
    return rgb


def example_png(vh_db: np.ndarray, label: np.ndarray, pred: np.ndarray, path: Path) -> None:
    """Radar (VH, -30..-5 dB grey), label and prediction side by side."""
    import warnings

    import rasterio
    from rasterio.errors import NotGeoreferencedWarning

    v = np.clip((np.nan_to_num(vh_db, nan=-30.0) + 30.0) / 25.0, 0, 1)
    radar = np.repeat((v * 255).astype("uint8")[..., None], 3, axis=2)
    lab = _mask_rgb(label == 1, label == LABEL_NODATA)
    prd = _mask_rgb(pred, ~np.isfinite(vh_db))
    gap = np.full((vh_db.shape[0], GAP_PX, 3), 255, dtype="uint8")
    img = np.concatenate([radar, gap, lab, gap, prd], axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(path, "w", driver="PNG", width=img.shape[1], height=img.shape[0],
                           count=3, dtype="uint8") as ds:
            ds.write(np.moveaxis(img, 2, 0))
    aux = path.with_name(path.name + ".aux.xml")
    if aux.exists():
        aux.unlink()


# ---------------- Main ----------------
def _round(d):
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


def run(data_dir: Path, out_dir: Path, docs_dir: Path, district: Path | None = None) -> dict:
    chips = load_chips(data_dir)
    sets = subsets(chips, district)
    best_t, sweep = tune_on_train(chips)

    methods = {
        "rule_-22dB": fixed(float(WATER_DB)),
        "otsu_per_chip": otsu,
        f"train_tuned_{best_t:g}dB": fixed(best_t),
    }
    results = {
        name: {s: _round(scores(total(cs, predict))) for s, cs in sets.items()}
        for name, predict in methods.items()
    }
    otsu_ts = [otsu_threshold(c.smooth_vh) for c in chips]

    # Per event, over all hand-labelled chips of the event.
    events = sorted({c.event for c in chips})
    per_event = []
    for ev in events:
        cs = [c for c in chips if c.event == ev]
        row = {
            "event": ev,
            "chips": len(cs),
            "splits": "+".join(s for s in SPLITS if any(c.split == s for c in cs)),
        }
        base = scores(total(cs, methods["rule_-22dB"]))
        row["labelled_pixels"] = base["labelled_pixels"]
        row["water_fraction"] = round((base["tp"] + base["fn"]) / base["labelled_pixels"], 4)
        for name, predict in methods.items():
            s = scores(total(cs, predict))
            row[f"iou_{name}"] = None if s["iou"] is None else round(s["iou"], 4)
        row["precision_rule_-22dB"] = round(base["precision"], 4) if base["precision"] is not None else None
        row["recall_rule_-22dB"] = round(base["recall"], 4) if base["recall"] is not None else None
        per_event.append(row)

    # Example chips from the test split, for the -22 dB rule.
    test_rows = per_chip_iou(sets["test"], methods["rule_-22dB"])
    examples = pick_examples(test_rows)
    import rasterio

    example_info = {}
    for kind, (chip, iou, water) in examples.items():
        with rasterio.open(data_dir / "S1Hand" / f"{chip.name}_S1Hand.tif") as ds:
            vh = ds.read(VH_BAND).astype("float64")
        pred = water_from_smoothed(chip.smooth_vh, float(WATER_DB))
        path = docs_dir / f"{kind}_{chip.name}.png"
        example_png(vh, chip.label, pred, path)
        example_info[kind] = {"chip": chip.name, "iou": round(iou, 4),
                              "water_fraction": round(water, 4), "png": str(path)}
    test_ious = [r[1] for r in test_rows if r[1] is not None and r[2] >= 0.05]
    no_radar = {s: {"labelled": sum(c.no_radar_labelled for c in cs),
                    "water": sum(c.no_radar_water for c in cs),
                    "chips": sum(c.no_radar_labelled > 0 for c in cs)}
                for s, cs in sets.items()}

    out = {
        "dataset": "Sen1Floods11 v1.1, hand-labelled chips (Bonafilia et al. 2020)",
        "rule": {
            "band": "VH (dB)",
            "smoothing": f"circular mean, radius {RADIUS_PX} px ({SMOOTH_RADIUS_M} m at {PIXEL_M} m)",
            "water": f"smoothed VH < {WATER_DB} dB",
            "min_group_px": MIN_CONNECTED_PX,
            "connectivity": 8,
            "not_applied": ["slope < 5 deg (no terrain in chips)",
                            "permanent water removal (labels include all water)",
                            "new-water change detection (no before image)"],
        },
        "metrics": "pixel-level, summed over all chips of a split; label -1 ignored; water class",
        "chips": {s: sum(c.split == s for c in chips) for s in SPLITS} | {"all": len(chips)},
        "labelled_pixels_without_radar": {
        "note": "VH is NaN; never predicted as water, so labelled water here counts as missed",
        **no_radar},
        "train_tuning": {"sweep_db": [float(SWEEP_DB[0]), float(SWEEP_DB[-1]), 0.5],
                         "criterion": "highest summed IoU on train",
                         "best_threshold_db": best_t, "sweep": [_round(r) for r in sweep]},
        "otsu": {"applied_to": "smoothed VH of each chip, then the same 8-pixel clean-up",
                 "bins": OTSU_BINS,
                 "threshold_db_median": round(float(np.nanmedian(otsu_ts)), 2),
                 "threshold_db_p10_p90": [round(float(x), 2) for x in np.nanpercentile(otsu_ts, [10, 90])]},
        "results": results,
        "test_per_chip_iou_rule_-22dB": {
            "chips_with_5pct_water": len(test_ious),
            "examples_from": "test chips with >= 5% water and radar on every labelled pixel",
            "median": round(float(np.median(test_ious)), 4),
        },
        "examples": example_info,
    }
    if district is not None:
        dc = sets["district_overlap"]
        out["district_overlap"] = {
            "district_geojson": str(district),
            "chips": [{"chip": c.name, "split": c.split,
                       "iou_rule_-22dB": scores(confusion(fixed(float(WATER_DB))(c), c.label))["iou"]}
                      for c in dc],
            "note": "chips from any split that touch the district; Sen1Floods11 event date, not the "
                    "pipeline's flood date",
        }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(out, indent=2) + "\n")
    with open(out_dir / "per_event.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_event[0]))
        w.writeheader()
        w.writerows(per_event)
    out["per_event"] = per_event
    return out


def _fmt(x):
    return "  n/a" if x is None else f"{x:.3f}"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m floodroute.evaluate",
                                description="Score the single-date water rule on Sen1Floods11 hand labels.")
    p.add_argument("--data-dir", default="data/sen1floods11", type=Path)
    p.add_argument("--out-dir", default="eval", type=Path)
    p.add_argument("--docs-dir", default="docs/eval", type=Path)
    p.add_argument("--district-geojson", default=DEFAULT_DISTRICT, type=Path,
                   help="Also score the chips that touch this district polygon, if the file exists "
                        f"(default {DEFAULT_DISTRICT}, saved by the Week 1 pipeline)")
    a = p.parse_args(argv)
    if not (a.data_dir / "splits").is_dir():
        print(f"No Sen1Floods11 data in {a.data_dir}. See README, 'Accuracy'.", file=sys.stderr)
        return 1
    district = a.district_geojson if a.district_geojson.is_file() else None
    if district is None:
        print(f"No {a.district_geojson}: skipping the district-overlap subset.")
    out = run(a.data_dir, a.out_dir, a.docs_dir, district)
    print(f"Chips: {out['chips']}; train-tuned threshold: {out['train_tuning']['best_threshold_db']} dB")
    print(f"{'method':<24}{'subset':<19}{'IoU':>7}{'prec':>7}{'rec':>7}{'F1':>7}")
    for m, by in out["results"].items():
        for s, r in by.items():
            print(f"{m:<24}{s:<19}{_fmt(r['iou']):>7}{_fmt(r['precision']):>7}"
                  f"{_fmt(r['recall']):>7}{_fmt(r['f1']):>7}")
    print()
    for r in out["per_event"]:
        print(f"{r['event']:<10}{r['chips']:>4}  water {r['water_fraction']:.3f}  "
              f"IoU -22: {_fmt(r['iou_rule_-22dB'])}")
    print(f"Wrote {a.out_dir}/results.json, {a.out_dir}/per_event.csv, PNGs in {a.docs_dir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
