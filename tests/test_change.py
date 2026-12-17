"""Change-detection unit tests on synthetic rasters (no Earth Engine needed)."""
import numpy as np

from forestloss import change


def test_detect_loss_only_flags_tree_to_non_tree():
    before = np.array([[1, 1, 0, 0]])
    after = np.array([[0, 1, 1, 0]])
    np.testing.assert_array_equal(change.detect_loss(before, after), [[1, 0, 0, 0]])


def test_hysteresis_ignores_pixels_drifting_around_the_threshold():
    p_before = np.array([[0.90, 0.52, 0.90, 0.45, np.nan]])
    p_after = np.array([[0.10, 0.48, 0.35, 0.05, 0.10]])
    loss = change.detect_loss_from_probability(p_before, p_after, before_min=0.5, after_max=0.3)
    # only the first pixel is a clear tree -> non-tree transition
    np.testing.assert_array_equal(loss, [[1, 0, 0, 0, 0]])


def test_hysteresis_works_on_binary_masks():
    loss = change.detect_loss_from_probability(np.array([[1, 1, 0]]), np.array([[0, 1, 0]]))
    np.testing.assert_array_equal(loss, [[1, 0, 0]])


def test_neighbourhood_filter_removes_isolated_pixels_and_keeps_patch_edges():
    mask = np.zeros((9, 9), dtype=np.uint8)
    mask[1, 1] = 1                 # isolated noise pixel
    mask[4:8, 4:8] = 1             # a real 4x4 cleared patch
    out = change.neighbourhood_filter(mask, size=3, min_count=3)
    assert out[1, 1] == 0
    # the full patch survives, including its corner pixels
    np.testing.assert_array_equal(out[4:8, 4:8], 1)
    assert out.sum() == 16


def test_exclusion_mask_with_keep_override():
    loss = np.array([[1, 1, 1]])
    cropland = np.array([[1, 1, 0]])
    plantation = np.array([[0, 1, 0]])
    out = change.apply_exclusion(loss, exclude=cropland, keep=plantation)
    # pixel 0: cropland -> dropped; pixel 1: cropland but plantation -> kept
    np.testing.assert_array_equal(out, [[0, 1, 1]])


def test_binarize_treats_nan_as_non_tree():
    np.testing.assert_array_equal(change.binarize(np.array([0.7, 0.2, np.nan]), 0.5), [1, 0, 0])


def test_area_summary_in_hectares():
    class_map = np.zeros((10, 10), dtype=np.uint8)
    class_map[0, :4] = 1
    class_map[1, :6] = 3
    df = change.area_summary(class_map, scale_m=10).set_index("class_code")
    assert df.loc[1, "area_ha"] == 0.04          # 4 px x 100 m^2
    assert df.loc[3, "share_of_loss_pct"] == 60.0
    assert df.loc[2, "pixels"] == 0
