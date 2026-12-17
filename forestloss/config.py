"""
config.py
---------
All tunables for the forest-loss attribution pipeline. No credentials live
here: the Earth Engine project comes from the GEE_PROJECT environment variable.
"""
import os

# Google Cloud project with the Earth Engine API enabled.
#   export GEE_PROJECT="your-cloud-project-id"
GEE_PROJECT = os.environ.get("GEE_PROJECT")

OUTPUT_DIR = os.environ.get("FORESTLOSS_OUTPUT_DIR", "outputs")

# ---------------------------------------------------------------------------
# Monitoring calendar
# ---------------------------------------------------------------------------
# A "year" Y means the agricultural/forestry year 1 May Y -> 30 Apr Y+1, so
# one Kharif + one Rabi season fall inside every window.
MONITOR_START_MONTH_DAY = (5, 1)
N_COMPOSITES_PER_YEAR = 36          # ~10-day Sentinel-2 composites

# ---------------------------------------------------------------------------
# Data sources (all public, via Google Earth Engine)
# ---------------------------------------------------------------------------
S2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
DW_COLLECTION = "GOOGLE/DYNAMICWORLD/V1"
WORLDCOVER = "ESA/WorldCover/v200"
HANSEN_GFC = "UMD/hansen/global_forest_change_2025_v1_13"
# Sentinel-2 Scene Classification Layer: shadow, cloud medium/high, cirrus
SCL_CLOUD_CLASSES = [3, 8, 9, 10]

# ---------------------------------------------------------------------------
# Step 1-2: tree cover and change detection
# ---------------------------------------------------------------------------
SCALE_M = 10
# Dynamic World annual-median tree probability >= this -> tree. Users can pass
# their own tree-cover GeoTIFFs instead (e.g. from sentinel2-tree-cover-mapping).
TREE_PROB_THRESHOLD = 0.5

# Loss needs hysteresis: clearly tree BEFORE, clearly not tree AFTER. With a
# single 0.5 cut, pixels drifting from 0.52 to 0.48 count as "loss"; in a
# stable forest (Gadchiroli) that produced 936 ha of loss of which only 0.7 %
# matched Hansen GFC. Swept in experiments/exp_change_thresholds.py on two
# AOIs; before >= 0.5 / after <= 0.3 doubled precision vs Hansen in the
# plantation landscape (0.20 -> 0.40) and removed 97 % of the false loss in
# the stable forest, with the best F1 across both AOIs within 0.015.
TREE_BEFORE_MIN = 0.5
TREE_AFTER_MAX = 0.3

# Neighbourhood ("majority-core") filter that removes salt-and-pepper loss:
# a loss pixel survives only if it is a core pixel (>= MIN_NEIGHBOURS loss
# pixels in its NEIGHBOURHOOD_SIZE window, itself included) or touches one.
# 3x3 / 3 keeps patches of >= ~3 pixels (300 m^2) while dropping isolated
# pixels from co-registration jitter and single-date noise.
NEIGHBOURHOOD_SIZE = 3
MIN_NEIGHBOURS = 3

# Loss inside land that was already cropland is mostly farm trees / field
# bunds flickering in and out of the tree class, not forest loss. ESA
# WorldCover cropland (class 40) is used as a static exclusion mask; an
# optional --keep polygon layer (e.g. known plantation sites) overrides it.
WORLDCOVER_CROPLAND_CLASS = 40

# ---------------------------------------------------------------------------
# Step 3: loss-driver attribution by NDVI signature matching
# ---------------------------------------------------------------------------
CLASSES = {1: "Agriculture", 2: "Barren & others", 3: "Seasonal herbs"}

# Self-derived signatures: Dynamic World labels in the AFTER year give free
# example pixels for each driver class (no hand-built signature library).
# DW label codes: 0 water, 1 trees, 2 grass, 3 flooded veg, 4 crops,
#                 5 shrub & scrub, 6 built, 7 bare, 8 snow & ice
DW_CLASS_GROUPS = {
    1: [4],        # Agriculture     <- crops
    2: [6, 7],     # Barren & others <- bare ground, built-up
    3: [2, 5],     # Seasonal herbs  <- grass, shrub & scrub
}
SIGNATURE_SAMPLES_PER_CLASS = 3000
SIGNATURE_CENTROIDS_PER_CLASS = 3   # captures e.g. single- vs double-cropped curves
RANDOM_SEED = 42

# Cloud-gap fill: linear interpolation + constant edge extrapolation, then a
# Gaussian smoothing pass along time.
GAUSSIAN_SIGMA = 1.0

# ---------------------------------------------------------------------------
# Earth Engine pixel fetching
# ---------------------------------------------------------------------------
# computePixels caps one response at 48 MB; tiles are sized from the real
# band count so each request stays well under it.
EE_MAX_BYTES = 48 * 1024 * 1024
EE_BYTES_SAFETY = 0.6
FETCH_WORKERS = 8
NODATA = -9999.0
