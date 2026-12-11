"""Fill thin no-data seams between consecutive Sentinel-1 slices.

Two consecutive GRD slices of the same pass leave a thin line of no data where they meet
(about 20-80 m wide in Golaghat). This module fills such lines, and nothing else:

* A no-data pixel is a *narrow gap* pixel if, along at least one of four directions
  (east-west, north-south and the two diagonals), the run of no-data through it is
  shorter than MAX_GAP_M and has valid radar at BOTH ends (the raster border does not count).
* A no-data patch (8-connected) is filled only if EVERY pixel in it is a narrow gap pixel.
  A swath edge or a wide gap always has pixels with valid radar on one side only, so the whole
  patch stays no-data (255), including the small staircase corners along its edge.
* Each filled pixel takes the value of the nearest valid pixel (same source pixel for every band).
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

MAX_GAP_M = 100.0
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))  # (row step, column step)
EIGHT = np.ones((3, 3), dtype=bool)


def pixel_size_m(res_deg: float, lat_deg: float, metres_per_degree: float) -> tuple[float, float]:
    """(row step, column step) of a lon/lat pixel in metres at the given latitude."""
    return res_deg * metres_per_degree, res_deg * metres_per_degree * math.cos(math.radians(lat_deg))


def _shift(a: np.ndarray, dr: int, dc: int, fill) -> np.ndarray:
    """out[r, c] = a[r + dr, c + dc], or `fill` where that is outside the array."""
    h, w = a.shape
    out = np.full(a.shape, fill, dtype=a.dtype)
    r0, r1 = max(0, -dr), h - max(0, dr)
    c0, c1 = max(0, -dc), w - max(0, dc)
    if r0 < r1 and c0 < c1:
        out[r0:r1, c0:c1] = a[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
    return out


def _run_one_way(nodata: np.ndarray, dr: int, dc: int, max_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """For each pixel: how many no-data pixels follow it in direction (dr, dc) (counted up to
    max_steps), and whether that run ends at a valid pixel (not at the border, not beyond max_steps)."""
    state = np.where(nodata, 1, 2).astype(np.int8)  # 0 = outside the raster, 1 = no data, 2 = valid
    count = np.zeros(nodata.shape, np.int16)
    ends_valid = np.zeros(nodata.shape, bool)
    still = np.ones(nodata.shape, bool)
    for k in range(1, max_steps + 2):
        s = _shift(state, dr * k, dc * k, 0)
        ends_valid |= still & (s == 2)
        still &= s == 1
        count += still
    return count, ends_valid


def narrow_gap_pixels(nodata: np.ndarray, step_m: tuple[float, float], max_gap_m: float = MAX_GAP_M) -> np.ndarray:
    """No-data pixels whose run along some direction is < max_gap_m with valid radar at both ends."""
    dy, dx = step_m
    out = np.zeros(nodata.shape, bool)
    for dr, dc in DIRECTIONS:
        step = math.hypot(dr * dy, dc * dx)
        max_steps = int(max_gap_m // step) + 1
        a, a_valid = _run_one_way(nodata, dr, dc, max_steps)
        b, b_valid = _run_one_way(nodata, -dr, -dc, max_steps)
        width_m = (a.astype(np.int32) + b + 1) * step
        out |= nodata & a_valid & b_valid & (width_m < max_gap_m)
    return out


def seam_pixels(nodata: np.ndarray, step_m: tuple[float, float], max_gap_m: float = MAX_GAP_M) -> np.ndarray:
    """No-data patches (8-connected) in which every pixel is a narrow gap pixel."""
    narrow = narrow_gap_pixels(nodata, step_m, max_gap_m)
    labels, n = ndimage.label(nodata, structure=EIGHT)
    if n == 0:
        return np.zeros(nodata.shape, bool)
    size = np.bincount(labels.ravel(), minlength=n + 1)
    narrow_count = np.bincount(labels.ravel(), weights=narrow.ravel(), minlength=n + 1)
    keep = (size == narrow_count) & (size > 0)
    keep[0] = False
    return keep[labels]


def fill_from_nearest(bands: np.ndarray, nodata: np.ndarray, to_fill: np.ndarray,
                      step_m: tuple[float, float], pad_px: int = 16) -> np.ndarray:
    """Copy of bands (bands, rows, cols) where each to_fill pixel takes the values of the nearest
    valid pixel (distances in metres). Works patch by patch inside a padded bounding box."""
    out = bands.copy()
    labels, _ = ndimage.label(to_fill, structure=EIGHT)
    h, w = nodata.shape
    for sl in ndimage.find_objects(labels):
        if sl is None:
            continue
        r0, r1 = max(0, sl[0].start - pad_px), min(h, sl[0].stop + pad_px)
        c0, c1 = max(0, sl[1].start - pad_px), min(w, sl[1].stop + pad_px)
        nd = nodata[r0:r1, c0:c1]
        if nd.all():
            raise RuntimeError("No valid pixel near a seam patch; increase pad_px")
        _, (ri, ci) = ndimage.distance_transform_edt(nd, sampling=step_m, return_indices=True)
        target = to_fill[r0:r1, c0:c1]
        for b in range(out.shape[0]):
            win = out[b, r0:r1, c0:c1]
            win[target] = bands[b, r0:r1, c0:c1][ri[target], ci[target]]
    return out


def fill_seams(bands: np.ndarray, nodata_value: int, step_m: tuple[float, float],
               max_gap_m: float = MAX_GAP_M) -> tuple[np.ndarray, np.ndarray]:
    """Fill thin slice seams in all bands. Returns (filled bands, boolean mask of filled pixels).
    The no-data pixels must be the same in every band."""
    nodata = bands[0] == nodata_value
    for b in range(1, bands.shape[0]):
        if not np.array_equal(nodata, bands[b] == nodata_value):
            raise ValueError("No-data pixels differ between bands")
    filled = seam_pixels(nodata, step_m, max_gap_m)
    return fill_from_nearest(bands, nodata, filled, step_m), filled
