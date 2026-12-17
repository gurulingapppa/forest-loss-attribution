"""
change.py
---------
Bi-temporal tree-cover change detection: pure NumPy, no Earth Engine, so it
is fully unit-tested and works on any pair of aligned tree-cover rasters.
"""
import numpy as np
import pandas as pd
from scipy.ndimage import convolve

from . import config


def binarize(prob, threshold=config.TREE_PROB_THRESHOLD):
    """Tree probability -> 0/1 tree mask. NaN (no data) becomes 0."""
    prob = np.nan_to_num(np.asarray(prob, dtype=np.float32), nan=0.0)
    return (prob >= threshold).astype(np.uint8)


def detect_loss(before, after):
    """1 where a pixel was tree BEFORE and is not tree AFTER.

    Gain (0 -> 1) and stable pixels are 0: this pipeline answers "where did
    tree cover disappear, and what replaced it?"."""
    before = np.asarray(before) == 1
    after = np.asarray(after) == 1
    return (before & ~after).astype(np.uint8)


def detect_loss_from_probability(prob_before, prob_after,
                                 before_min=config.TREE_BEFORE_MIN, after_max=config.TREE_AFTER_MAX):
    """Loss with hysteresis: prob_before >= before_min AND prob_after <= after_max.

    Works for probability rasters and for binary 0/1 tree masks alike
    (1 >= 0.5 and 0 <= 0.3). NaN (no data) never counts as loss."""
    p1 = np.asarray(prob_before, dtype=np.float32)
    p2 = np.asarray(prob_after, dtype=np.float32)
    valid = np.isfinite(p1) & np.isfinite(p2)
    with np.errstate(invalid="ignore"):
        return (valid & (p1 >= before_min) & (p2 <= after_max)).astype(np.uint8)


def neighbourhood_filter(mask, size=config.NEIGHBOURHOOD_SIZE, min_count=config.MIN_NEIGHBOURS):
    """Remove isolated loss pixels while keeping the full extent of real patches.

    1. Core pixels: loss pixels with at least `min_count` loss pixels in their
       size x size window (the pixel itself included).
    2. Grow: keep every loss pixel that is a core pixel or touches one.

    Step 2 matters: a plain majority filter erodes patch edges and
    under-reports cleared area. Growing back from the cores restores edges
    without letting isolated noise back in."""
    binary = (np.asarray(mask) == 1).astype(np.uint8)
    kernel = np.ones((size, size), dtype=np.uint8)
    counts = convolve(binary, kernel, mode="constant", cval=0)
    core = (binary == 1) & (counts >= min_count)
    near_core = convolve(core.astype(np.uint8), kernel, mode="constant", cval=0) > 0
    return (near_core & (binary == 1)).astype(np.uint8)


def apply_exclusion(loss, exclude=None, keep=None):
    """Drop loss inside `exclude` (e.g. existing cropland), except where `keep`
    (e.g. known plantation sites) says the loss always counts."""
    loss = np.asarray(loss) == 1
    out = loss.copy()
    if exclude is not None:
        out &= ~(np.asarray(exclude) == 1)
    if keep is not None:
        out |= loss & (np.asarray(keep) == 1)
    return out.astype(np.uint8)


def pixel_area_ha(scale_m=config.SCALE_M):
    return scale_m * scale_m / 10_000.0


def area_summary(class_map, classes=config.CLASSES, scale_m=config.SCALE_M):
    """Hectares and share of total loss for each driver class."""
    px_ha = pixel_area_ha(scale_m)
    rows = []
    total = int(np.isin(class_map, list(classes)).sum())
    for code, name in classes.items():
        n = int((class_map == code).sum())
        rows.append({"class_code": code, "driver": name, "pixels": n,
                     "area_ha": round(n * px_ha, 2),
                     "share_of_loss_pct": round(100 * n / total, 1) if total else 0.0})
    return pd.DataFrame(rows)
