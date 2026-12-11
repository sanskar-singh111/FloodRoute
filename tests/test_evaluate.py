"""Week 3 evaluation: metrics, the circular filter and small-group removal. No network."""

import numpy as np
import pytest

from floodroute.evaluate import (
    Counts,
    circular_kernel,
    confusion,
    focal_mean_circle,
    otsu_threshold,
    predict_water,
    read_splits,
    remove_small_groups,
    scores,
)


# ---------------- Metrics ----------------
def test_iou_f1_precision_recall_on_tiny_arrays():
    label = np.array([[1, 1, 0, 0]])
    pred = np.array([[True, False, True, False]])
    c = confusion(pred, label)
    assert (c.tp, c.fp, c.fn, c.tn) == (1, 1, 1, 1)
    s = scores(c)
    assert s["iou"] == pytest.approx(1 / 3)
    assert s["precision"] == pytest.approx(0.5)
    assert s["recall"] == pytest.approx(0.5)
    assert s["f1"] == pytest.approx(0.5)


def test_label_nodata_is_ignored():
    label = np.array([[1, -1, -1, 0]])
    pred = np.array([[True, True, False, False]])
    c = confusion(pred, label)
    assert (c.tp, c.fp, c.fn, c.tn) == (1, 0, 0, 1)
    assert c.labelled == 2
    assert scores(c)["iou"] == 1.0


def test_counts_are_summed_over_chips_not_averaged():
    a = confusion(np.array([True, True]), np.array([1, 1]))          # IoU 1 on 2 px
    b = confusion(np.array([False] * 6), np.array([1] * 6))           # IoU 0 on 6 px
    c = Counts()
    c += a
    c += b
    assert scores(c)["iou"] == pytest.approx(2 / 8)  # not the mean 0.5


def test_undefined_scores_are_none():
    s = scores(confusion(np.array([False, False]), np.array([0, 0])))
    assert s["iou"] is None and s["precision"] is None and s["recall"] is None and s["f1"] is None


# ---------------- Circular filter ----------------
def test_circular_kernel_radius_5_has_81_cells():
    k = circular_kernel(5)
    assert k.shape == (11, 11)
    assert k.sum() == 81  # integer points with x^2 + y^2 <= 25
    assert k[5, 0] and k[0, 5] and not k[0, 0] and not k[1, 1]


def test_focal_mean_of_constant_is_constant_even_at_edges():
    img = np.full((12, 12), -15.0)
    np.testing.assert_allclose(focal_mean_circle(img, 5), -15.0)


def test_focal_mean_is_circular_mean_of_neighbours():
    img = np.zeros((21, 21))
    img[10, 10 + 5] = 81.0  # on the circle edge: inside the kernel of the centre
    img[10 + 4, 10 + 4] = 1000.0  # 4^2 + 4^2 = 32 > 25: outside
    out = focal_mean_circle(img, 5)
    assert out[10, 10] == pytest.approx(1.0)


def test_focal_mean_skips_nan_and_keeps_nan_centres():
    img = np.full((11, 11), -20.0)
    img[5, 6] = np.nan
    img[5, 4] = -10.0
    out = focal_mean_circle(img, 5)
    assert np.isnan(out[5, 6])
    assert out[5, 5] == pytest.approx((-20.0 * 79 + -10.0) / 80)  # 80 valid cells


# ---------------- Small-group removal ----------------
def test_groups_under_8_pixels_are_removed():
    m = np.zeros((10, 10), dtype=bool)
    m[0, :7] = True        # 7 pixels: removed
    m[3, :8] = True        # 8 pixels: kept
    out = remove_small_groups(m, 8)
    assert not out[0].any()
    assert out[3, :8].all()
    assert out.sum() == 8


def test_diagonal_pixels_are_one_group():
    m = np.zeros((10, 10), dtype=bool)
    for i in range(8):
        m[i, i] = True  # 8 pixels touching only by corners
    assert remove_small_groups(m, 8).sum() == 8


def test_empty_mask_stays_empty():
    assert not remove_small_groups(np.zeros((4, 4), dtype=bool), 8).any()


# ---------------- Whole rule and Otsu ----------------
def test_rule_finds_dark_block_and_drops_dark_speck():
    vh = np.full((60, 60), -12.0)
    vh[10:30, 10:30] = -28.0   # big dark lake: water
    vh[50, 50] = -40.0         # single dark pixel: smoothed away
    vh[0, 0] = np.nan          # no radar: never water
    w = predict_water(vh, -22.0)
    assert w[20, 20]
    assert not w[50, 50]
    assert not w[0, 0]
    assert not w[45, 10]


def test_otsu_splits_two_modes():
    rng = np.random.default_rng(0)
    v = np.concatenate([rng.normal(-25, 1, 1000), rng.normal(-12, 1, 1000)])
    t = otsu_threshold(v)
    assert -22 < t < -15


def test_otsu_of_constant_is_nan():
    assert np.isnan(otsu_threshold(np.full(10, -5.0)))


def test_read_splits(tmp_path):
    d = tmp_path / "splits"
    d.mkdir()
    for s in ("train", "valid", "test", "bolivia"):
        (d / f"flood_{s}_data.csv").write_text(
            f"{s.title()}_1_S1Hand.tif,{s.title()}_1_LabelHand.tif\n"
        )
    assert read_splits(tmp_path) == {"Train_1": "train", "Valid_1": "valid",
                                     "Test_1": "test", "Bolivia_1": "bolivia"}


def test_chips_in_district_uses_footprint_overlap(tmp_path):
    from floodroute.evaluate import Chip, chips_in_district

    gj = tmp_path / "d.geojson"
    gj.write_text('{"type":"FeatureCollection","features":[{"type":"Feature","properties":{},'
                  '"geometry":{"type":"Polygon","coordinates":[[[93,26],[94,26],[94,27],[93,27],[93,26]]]}}]}')
    z = np.zeros((1, 1))
    inside = Chip("India_1", "India", "test", z, z, 0, 0, (93.5, 26.5, 93.6, 26.6))
    edge = Chip("India_2", "India", "train", z, z, 0, 0, (93.95, 26.5, 94.05, 26.6))
    away = Chip("India_3", "India", "train", z, z, 0, 0, (95.0, 26.5, 95.1, 26.6))
    assert [c.name for c in chips_in_district([inside, edge, away], gj)] == ["India_1", "India_2"]
