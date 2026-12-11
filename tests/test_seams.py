"""Seam fill: only thin no-data lines with valid radar on both sides are filled."""

import numpy as np

from floodroute.seams import fill_seams, narrow_gap_pixels, seam_pixels

N = 255
STEP = (20.0, 18.0)  # metres per row, per column


def grid_with(rows=20, cols=20, value=0):
    return np.full((rows, cols), value, dtype="uint8")


def test_thin_line_is_filled_from_nearest_valid_pixel():
    m = grid_with()
    m[:9, :] = 1          # water above the seam
    m[9:11, :] = N        # 2-pixel seam (40 m) across the whole raster
    bands = np.stack([m, m])
    out, filled = fill_seams(bands, N, STEP)
    assert filled.sum() == 40
    assert (out != N).all()
    assert (out[0, 9] == 1).all()   # row 9 is next to the water rows
    assert (out[0, 10] == 0).all()  # row 10 is next to the dry rows


def test_swath_edge_with_valid_radar_on_one_side_only_stays_nodata():
    m = grid_with()
    m[:, :3] = N  # 3 pixels wide, but it touches the raster border: one side only
    out, filled = fill_seams(np.stack([m]), N, STEP)
    assert filled.sum() == 0
    assert (out[0, :, :3] == N).all()


def test_wide_gap_stays_nodata():
    m = grid_with(rows=30)
    m[8:14, :] = N  # 6 rows = 120 m tall
    out, filled = fill_seams(np.stack([m]), N, STEP)
    assert filled.sum() == 0
    assert (out[0, 8:14] == N).all()


def test_thin_tongue_joined_to_a_wide_gap_is_not_filled():
    # A wide no-data block (a swath edge) with a 1-pixel tongue sticking out of it. The tongue
    # pixels alone pass the narrow-gap test, but they belong to the wide patch, so nothing is filled.
    m = grid_with()
    m[2:18, :8] = N     # wide block on the west border
    m[9, 8:12] = N      # thin tongue, valid radar above and below it
    nodata = m == N
    assert narrow_gap_pixels(nodata, STEP)[9, 8:12].all()
    assert not seam_pixels(nodata, STEP).any()


def test_short_isolated_hole_is_filled_but_raster_border_is_not_a_valid_end():
    m = grid_with()
    m[5, 5:8] = N      # 3-pixel hole surrounded by valid radar
    m[0, 15:18] = N    # hole on the top border: vertical run ends at the border...
    out, filled = fill_seams(np.stack([m]), N, STEP)
    assert filled[5, 5:8].all()
    # ...but it is still bounded east-west by valid pixels and only 54 m long, so it is filled too
    assert filled[0, 15:18].all()
    m2 = grid_with()
    m2[0:6, 0] = N     # corner strip along the left border: no valid pixel on its west side,
    m2[0, 0:6] = N     # and the column/row runs are 120 m long
    assert not fill_seams(np.stack([m2]), N, STEP)[1].any()


def test_bands_must_share_nodata():
    a = grid_with()
    b = grid_with()
    a[3, 3] = N
    try:
        fill_seams(np.stack([a, b]), N, STEP)
    except ValueError:
        return
    raise AssertionError("expected ValueError")
