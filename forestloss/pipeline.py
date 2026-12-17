"""
pipeline.py
-----------
End-to-end run for one AOI and one pair of years:

  1. Tree cover BEFORE (year1) and AFTER (year2) on one shared 10 m grid
  2. Loss = tree -> non-tree, neighbourhood-filtered, cropland-excluded
  3. NDVI curve of the AFTER year for every loss pixel, cloud-gap-filled
  4. Driver attribution by nearest NDVI signature
     (Agriculture / Barren & others / Seasonal herbs)
  5. GeoTIFF + area table + run summary (+ optional Hansen GFC cross-check)
"""
import json
import os
import time

import numpy as np
import rasterio

from . import change, config, layers, signatures
from .grid import aoi_mask, fetch, grid_for_aoi, load_aoi, read_raster_onto_grid


def _log(msg, t0):
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def _write_tif(path, array, grid, dtype, nodata=None):
    profile = {"driver": "GTiff", "dtype": dtype, "count": 1, "compress": "lzw",
               "height": grid.height, "width": grid.width, "crs": grid.crs,
               "transform": grid.transform, "nodata": nodata}
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array.astype(dtype), 1)


def _sample_signature_curves(ndvi, labels_after, candidate, rng):
    """Pull example NDVI curves per driver class from Dynamic World's
    AFTER-year labels (pixels outside the loss mask)."""
    curves = {}
    for code, dw_codes in config.DW_CLASS_GROUPS.items():
        idx = np.flatnonzero((np.isin(labels_after, dw_codes) & candidate).ravel())
        if len(idx) > config.SIGNATURE_SAMPLES_PER_CLASS:
            idx = rng.choice(idx, config.SIGNATURE_SAMPLES_PER_CLASS, replace=False)
        raw = ndvi.reshape(ndvi.shape[0], -1)[:, idx].T
        curves[code] = signatures.znormalize(signatures.fill_clouds(raw))
    return curves


def run(aoi_path, year1, year2, out_dir=None, before_tif=None, after_tif=None,
        keep_path=None, signature_dir=None, exclude_cropland=True, hansen_check=True):
    t0 = time.time()
    out_dir = out_dir or config.OUTPUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    tag = f"{os.path.splitext(os.path.basename(aoi_path))[0]}_{year1}_{year2}"
    rng = np.random.default_rng(config.RANDOM_SEED)

    layers.init_ee()
    gdf = load_aoi(aoi_path)
    grid = grid_for_aoi(gdf)
    inside = aoi_mask(gdf, grid)
    region = layers.aoi_geometry(gdf)
    _log(f"AOI {aoi_path}: {grid.width}x{grid.height} px @ {grid.scale:.0f} m ({grid.crs})", t0)

    # 1. tree cover before / after -------------------------------------------
    if before_tif and after_tif:
        p1, p2 = read_raster_onto_grid(before_tif, grid), read_raster_onto_grid(after_tif, grid)
        source = "user-supplied rasters"
    else:
        img = layers.tree_probability(region, year1).addBands(layers.tree_probability(region, year2))
        probs, _ = fetch(img, grid)
        p1, p2 = probs[0], probs[1]
        source = "Dynamic World tree probability"
    tree1 = change.binarize(p1) & inside
    tree2 = change.binarize(p2) & inside
    _log(f"Tree cover ({source}): {tree1.mean() / max(inside.mean(), 1e-9):.1%} of AOI in {year1}, "
         f"{tree2.mean() / max(inside.mean(), 1e-9):.1%} in {year2}", t0)

    # 2. change detection ------------------------------------------------------
    raw_loss = change.detect_loss_from_probability(p1, p2) & inside
    loss = change.neighbourhood_filter(raw_loss)
    n_filtered = int(loss.sum())
    exclude = keep = None
    if exclude_cropland:
        exclude = fetch(layers.cropland_mask(region), grid)[0][0] == 1
    if keep_path:
        keep = aoi_mask(load_aoi(keep_path), grid)
    loss = change.apply_exclusion(loss, exclude, keep)
    _log(f"Loss pixels (before >= {config.TREE_BEFORE_MIN}, after <= {config.TREE_AFTER_MAX}): "
         f"raw {raw_loss.sum():,} -> neighbourhood-filtered {n_filtered:,} "
         f"-> after cropland mask {loss.sum():,}", t0)

    # 3. NDVI curves for the AFTER year ---------------------------------------
    stack = layers.ndvi_composites(region, year2).addBands(layers.dw_label_mode(region, year2))
    data, _ = fetch(stack, grid)
    ndvi, labels_after = data[:-1], np.nan_to_num(data[-1], nan=-1).astype(np.int16)
    _log(f"NDVI stack {ndvi.shape}: {np.isnan(ndvi[:, inside]).mean():.1%} cloud/no-data before gap-fill", t0)

    loss_idx = np.flatnonzero(loss.ravel())
    loss_curves = signatures.fill_clouds(ndvi.reshape(ndvi.shape[0], -1)[:, loss_idx].T)
    valid = ~np.isnan(loss_curves).any(axis=1)
    loss_idx, loss_norm = loss_idx[valid], signatures.znormalize(loss_curves[valid])

    # 4. signatures + attribution ---------------------------------------------
    if signature_dir:
        centroids, centroid_labels = signatures.load_signature_dir(signature_dir)
        skipped, sig_source = [], f"files in {signature_dir}"
    else:
        candidate = inside & (loss == 0)
        curves = _sample_signature_curves(ndvi, labels_after, candidate, rng)
        centroids, centroid_labels, skipped = signatures.derive_signatures(curves)
        sig_source = "self-derived from Dynamic World labels"
        np.savez(os.path.join(out_dir, f"{tag}_signatures.npz"),
                 centroids=centroids, labels=centroid_labels)
    _log(f"Signatures: {len(centroids)} centroids ({sig_source}); skipped classes {skipped}", t0)

    pred, dist = signatures.nearest_centroid(loss_norm, centroids, centroid_labels)
    class_map = np.zeros(grid.shape, dtype=np.uint8)
    class_map.ravel()[loss_idx] = pred

    # 5. outputs ---------------------------------------------------------------
    class_tif = os.path.join(out_dir, f"{tag}_loss_drivers.tif")
    _write_tif(class_tif, class_map, grid, "uint8", nodata=0)
    areas = change.area_summary(class_map)
    areas_csv = os.path.join(out_dir, f"{tag}_loss_area.csv")
    areas.to_csv(areas_csv, index=False)

    px_ha = change.pixel_area_ha(grid.scale)
    summary = {
        "aoi": aoi_path, "year_before": year1, "year_after": year2,
        "tree_cover_source": source, "signature_source": sig_source,
        "aoi_area_ha": round(inside.sum() * px_ha, 1),
        "tree_area_before_ha": round(tree1.sum() * px_ha, 1),
        "tree_area_after_ha": round(tree2.sum() * px_ha, 1),
        "loss_raw_ha": round(raw_loss.sum() * px_ha, 1),
        "loss_final_ha": round(loss.sum() * px_ha, 1),
        "loss_attributed_ha": round(len(loss_idx) * px_ha, 1),
        "mean_signature_distance": round(float(dist.mean()), 3) if len(dist) else None,
        "areas": areas.to_dict(orient="records"),
    }

    # Consistency check: how often our driver label matches Dynamic World's
    # own AFTER-year label at the loss pixels. NOT independent (signatures
    # come from DW labels) -- reported to catch gross failures only.
    dw_at_loss = labels_after.ravel()[loss_idx]
    dw_driver = np.zeros_like(dw_at_loss)
    for code, dw_codes in config.DW_CLASS_GROUPS.items():
        dw_driver[np.isin(dw_at_loss, dw_codes)] = code
    has_dw = dw_driver > 0
    if has_dw.any():
        summary["agreement_with_dw_label_pct"] = round(100 * float((pred[has_dw] == dw_driver[has_dw]).mean()), 1)

    if hansen_check:
        hansen = fetch(layers.hansen_loss(region, year1, year2), grid)[0][0] == 1
        hansen &= inside
        if loss.sum() and hansen.sum():
            summary["hansen_check"] = {
                "our_loss_confirmed_by_hansen_pct": round(100 * float(hansen[loss == 1].mean()), 1),
                "hansen_loss_detected_by_us_pct": round(100 * float((loss[hansen] == 1).mean()), 1),
                "hansen_loss_ha": round(hansen.sum() * px_ha, 1),
            }

    with open(os.path.join(out_dir, f"{tag}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    _log(f"Wrote {class_tif}", t0)
    print(areas.to_string(index=False))
    return {"class_tif": class_tif, "areas_csv": areas_csv, "summary": summary, "grid": grid,
            "tree1": tree1, "tree2": tree2, "loss": loss, "class_map": class_map,
            "centroids": centroids, "centroid_labels": centroid_labels}
