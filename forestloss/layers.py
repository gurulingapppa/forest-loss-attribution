"""
layers.py
---------
Earth Engine image builders. Every function returns an ee.Image; nothing
is downloaded here (see grid.fetch).
"""
import ee
import pandas as pd

from . import config


def init_ee():
    if not config.GEE_PROJECT:
        raise RuntimeError("Set the GEE_PROJECT environment variable to your Earth Engine-enabled "
                           "Google Cloud project ID (see README).")
    try:
        ee.Initialize(project=config.GEE_PROJECT)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=config.GEE_PROJECT)


def monitor_window(year):
    m, d = config.MONITOR_START_MONTH_DAY
    return f"{year}-{m:02d}-{d:02d}", f"{year + 1}-{m:02d}-{d:02d}"


def aoi_geometry(gdf):
    return ee.Geometry(gdf.to_crs("EPSG:4326").union_all().__geo_interface__)


def _dw(region, year):
    start, end = monitor_window(year)
    return ee.ImageCollection(config.DW_COLLECTION).filterBounds(region).filterDate(start, end)


def tree_probability(region, year):
    """Dynamic World median 'trees' probability over the monitoring year."""
    return _dw(region, year).select("trees").median().rename(f"trees_{year}")


def dw_label_mode(region, year):
    """Most frequent Dynamic World class over the monitoring year."""
    return _dw(region, year).select("label").mode().rename(f"label_{year}")


def cropland_mask(region):
    """Static ESA WorldCover cropland mask (class 40)."""
    wc = ee.ImageCollection(config.WORLDCOVER).filterBounds(region).first().select("Map")
    return wc.eq(config.WORLDCOVER_CROPLAND_CLASS).rename("cropland")


def _mask_clouds(img):
    scl = img.select("SCL")
    keep = scl.remap(config.SCL_CLOUD_CLASSES, [0] * len(config.SCL_CLOUD_CLASSES), 1)
    return img.updateMask(keep)


def _ndvi(img):
    # normalizedDifference drops image properties; keep the timestamp or
    # the per-period filterDate below silently matches nothing.
    return (img.normalizedDifference(["B8", "B4"]).toFloat().rename("NDVI")
            .copyProperties(img, ["system:time_start"]))


def ndvi_composites(region, year, n=config.N_COMPOSITES_PER_YEAR):
    """n equal-length median NDVI composites over the monitoring year, one
    band each. Periods with no clear observation stay masked (NaN after
    fetch) and are gap-filled locally."""
    start, end = monitor_window(year)
    s2 = (ee.ImageCollection(config.S2_COLLECTION).filterBounds(region)
          .filterDate(start, end).map(_mask_clouds).map(_ndvi))
    # A fully masked placeholder guarantees one band per period even when a
    # period has zero clear scenes (common in the monsoon).
    empty = ee.ImageCollection([ee.Image.constant(0).toFloat().rename("NDVI").updateMask(0)])
    edges = pd.date_range(start, end, periods=n + 1)
    bands = [s2.filterDate(edges[i].strftime("%Y-%m-%d"), edges[i + 1].strftime("%Y-%m-%d"))
             .merge(empty).median().rename(f"ndvi_{i:02d}") for i in range(n)]
    return ee.Image.cat(bands)


def true_colour(region, year):
    """Cloud-masked dry-season (Jan-Apr) RGB median, reflectance 0-1, for figures."""
    start, end = f"{year + 1}-01-01", f"{year + 1}-04-30"
    return (ee.ImageCollection(config.S2_COLLECTION).filterBounds(region).filterDate(start, end)
            .map(_mask_clouds).select(["B4", "B3", "B2"]).median().divide(10000))


def hansen_loss(region, year1, year2):
    """Hansen Global Forest Change: 1 where loss was recorded in a year
    overlapping our window. Independent reference at 30 m, from Landsat,
    counting stand-replacing loss of vegetation > 5 m tall; its definition
    differs from ours, so agreement is indicative only."""
    gfc = ee.Image(config.HANSEN_GFC)
    first, last = (year1 + 1) - 2000, min(year2 + 1, 2025) - 2000
    lossyear = gfc.select("lossyear")
    return lossyear.gte(first).And(lossyear.lte(last)).rename("hansen_loss")
