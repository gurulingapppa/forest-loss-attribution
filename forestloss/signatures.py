"""
signatures.py
-------------
Loss-driver attribution by NDVI time-series shape matching.

Every pixel that lost tree cover gets the NDVI curve of the year AFTER the
loss. That curve's shape says what replaced the trees:

  Agriculture      one or two sharp green-ups per year (Kharif / Rabi)
  Barren & others  flat and low all year
  Seasonal herbs   one broad monsoon flush, then a long dry decline

Curves are cloud-gap-filled, z-normalised (shape only, not absolute
greenness), and assigned to the nearest reference signature by Euclidean
distance. Signatures are either derived automatically from Dynamic World
labels (default) or loaded from .npy files.
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from sklearn.cluster import KMeans

from . import config


# ---------------------------------------------------------------------------
# Time-series preparation
# ---------------------------------------------------------------------------
def fill_clouds(curves, sigma=config.GAUSSIAN_SIGMA):
    """curves: (n_pixels, T) with NaN where cloud-masked.

    Linear interpolation across interior gaps, constant extrapolation at the
    series edges, then Gaussian smoothing along time. Vectorised over all
    pixels; rows with no valid observation at all stay NaN."""
    curves = np.asarray(curves, dtype=np.float32)
    if curves.ndim == 1:
        curves = curves[None, :]
    empty = np.isnan(curves).all(axis=1)
    filled = (pd.DataFrame(curves.T)
              .interpolate(method="linear", axis=0, limit_direction="both")
              .to_numpy(dtype=np.float32, copy=True).T)
    if sigma and sigma > 0:
        filled = gaussian_filter1d(np.nan_to_num(filled), sigma=sigma, axis=1, mode="nearest")
    filled[empty] = np.nan
    return filled


def znormalize(curves):
    """Per-curve z-score: removes absolute level and amplitude, keeps shape."""
    curves = np.asarray(curves, dtype=np.float32)
    mean = np.nanmean(curves, axis=1, keepdims=True)
    std = np.nanstd(curves, axis=1, keepdims=True)
    std[std == 0] = 1.0
    return (curves - mean) / std


def resample_rows(curves, target_len):
    """Linearly resample each row to `target_len` steps (shape alignment only)."""
    curves = np.asarray(curves, dtype=np.float32)
    n, t_in = curves.shape
    if t_in == target_len:
        return curves
    x_in = np.linspace(0, 1, t_in)
    x_out = np.linspace(0, 1, target_len)
    return np.vstack([np.interp(x_out, x_in, row) for row in curves]).astype(np.float32)


# ---------------------------------------------------------------------------
# Signatures
# ---------------------------------------------------------------------------
def derive_signatures(curves_by_class, k=config.SIGNATURE_CENTROIDS_PER_CLASS, seed=config.RANDOM_SEED):
    """curves_by_class: {class_code: (n, T) z-normalised curves}.

    K-means each class into `k` shape centroids (one class can have several
    typical curves, e.g. single- vs double-cropped fields).
    Returns (centroids (m, T), labels (m,)). Classes with fewer than k
    samples are skipped and reported in the returned `skipped` list."""
    centroids, labels, skipped = [], [], []
    for code, curves in sorted(curves_by_class.items()):
        curves = curves[~np.isnan(curves).any(axis=1)]
        if len(curves) < k:
            skipped.append(code)
            continue
        km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(curves)
        centroids.append(km.cluster_centers_)
        labels.extend([code] * k)
    if not centroids:
        raise ValueError("No class had enough sample pixels to derive signatures.")
    return np.vstack(centroids).astype(np.float32), np.asarray(labels, dtype=np.int16), skipped


def _to_curve(x):
    try:
        arr = np.asarray(x, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if arr.ndim == 1 and arr.size:
        return arr
    if arr.ndim == 2 and 1 in arr.shape:
        return arr.reshape(-1)
    return None


def load_centroid_file(path):
    """Load one .npy signature file as (n_curves, T), without re-normalising.

    Accepts a 1-D curve, a 2-D array of curves, or an object array of
    curves with different lengths (resampled to the longest)."""
    raw = np.load(path, allow_pickle=True)
    if raw.dtype == object:
        items = list(raw.ravel())
    elif raw.ndim == 1:
        items = [raw]
    elif raw.ndim == 2:
        items = list(raw)
    else:
        items = [raw.reshape(-1)]
    curves = [c for c in (_to_curve(i) for i in items) if c is not None]
    if not curves:
        raise ValueError(f"No usable signature curves in {path}")
    t_max = max(len(c) for c in curves)
    return np.vstack([resample_rows(c[None, :], t_max) for c in curves])


def load_signature_dir(directory):
    """One .npy file per class, sorted by name -> class codes 1, 2, 3, ...
    (e.g. 1_agriculture.npy, 2_barren.npy, 3_seasonal_herbs.npy)."""
    files = sorted(glob.glob(os.path.join(directory, "*.npy")))
    if not files:
        raise FileNotFoundError(f"No .npy signature files in {directory}")
    arrays = [load_centroid_file(f) for f in files]
    t_max = max(a.shape[1] for a in arrays)
    centroids, labels = [], []
    for code, arr in enumerate(arrays, start=1):
        centroids.append(resample_rows(arr, t_max))
        labels.extend([code] * len(arr))
    return np.vstack(centroids), np.asarray(labels, dtype=np.int16)


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------
def nearest_centroid(curves_norm, centroids, labels):
    """Assign each z-normalised curve to the class of its nearest centroid.

    Returns (class_labels, distance_to_nearest). Computed in chunks so
    millions of loss pixels don't build one huge distance matrix."""
    curves_norm = np.asarray(curves_norm, dtype=np.float32)
    if curves_norm.shape[1] != centroids.shape[1]:
        curves_norm = resample_rows(curves_norm, centroids.shape[1])
    out_lab = np.empty(len(curves_norm), dtype=np.int16)
    out_dist = np.empty(len(curves_norm), dtype=np.float32)
    c_sq = (centroids ** 2).sum(axis=1)
    for s in range(0, len(curves_norm), 200_000):
        block = curves_norm[s:s + 200_000]
        d2 = (block ** 2).sum(axis=1)[:, None] - 2 * block @ centroids.T + c_sq[None, :]
        idx = d2.argmin(axis=1)
        out_lab[s:s + len(block)] = labels[idx]
        out_dist[s:s + len(block)] = np.sqrt(np.maximum(d2[np.arange(len(block)), idx], 0))
    return out_lab, out_dist
