"""
exp_change_thresholds.py
------------------------
How strict should "tree -> non-tree" be?

A single 0.5 cut on Dynamic World's annual-median tree probability flags
every pixel that drifts from 0.52 to 0.48 as "loss". This sweeps a
hysteresis rule -- tree BEFORE needs prob >= hi, non-tree AFTER needs
prob <= lo -- and scores each setting against Hansen Global Forest Change
(independent, Landsat 30 m, stand-replacing loss):

  precision  = share of our loss that Hansen also records
  recall     = share of Hansen loss that we detect

Usage:  python experiments/exp_change_thresholds.py aois/khammam_east.geojson 2019 2024
"""
import sys

import numpy as np
import pandas as pd

from forestloss import change, layers
from forestloss.grid import aoi_mask, fetch, grid_for_aoi, load_aoi


def main(aoi_path, year1, year2):
    layers.init_ee()
    gdf = load_aoi(aoi_path)
    grid = grid_for_aoi(gdf)
    inside = aoi_mask(gdf, grid)
    region = layers.aoi_geometry(gdf)
    img = (layers.tree_probability(region, year1)
           .addBands(layers.tree_probability(region, year2))
           .addBands(layers.cropland_mask(region))
           .addBands(layers.hansen_loss(region, year1, year2)))
    data, _ = fetch(img, grid)
    p1, p2 = np.nan_to_num(data[0]), np.nan_to_num(data[1])
    crop, hansen = data[2] == 1, (data[3] == 1) & inside
    px_ha = change.pixel_area_ha(grid.scale)

    rows = []
    for hi in (0.5, 0.55, 0.6, 0.65, 0.7):
        for lo in (0.5, 0.4, 0.3, 0.2):
            if lo > hi:
                continue
            loss = ((p1 >= hi) & (p2 <= lo) & inside).astype(np.uint8)
            loss = change.apply_exclusion(change.neighbourhood_filter(loss), crop) == 1
            n = loss.sum()
            prec = hansen[loss].mean() if n else np.nan
            rec = loss[hansen].mean() if hansen.sum() else np.nan
            f1 = 2 * prec * rec / (prec + rec) if n and prec + rec else np.nan
            rows.append({"tree_before_min": hi, "tree_after_max": lo, "loss_ha": round(n * px_ha, 1),
                         "precision_vs_hansen": round(prec, 3), "recall_vs_hansen": round(rec, 3),
                         "f1": round(f1, 3)})
    df = pd.DataFrame(rows).sort_values("f1", ascending=False)
    print(f"Hansen loss in AOI: {hansen.sum() * px_ha:.1f} ha")
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    aoi, y1, y2 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    df = main(aoi, y1, y2)
    tag = aoi.split("/")[-1].rsplit(".", 1)[0]
    df.to_csv(f"results/threshold_sweep_{tag}_{y1}_{y2}.csv", index=False)
