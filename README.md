# Forest Loss Attribution

[![tests](https://github.com/gurulingapppa/forest-loss-attribution/actions/workflows/tests.yml/badge.svg)](https://github.com/gurulingapppa/forest-loss-attribution/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Where did tree cover disappear, and what replaced it?** This pipeline detects tree-cover loss between
any two years at 10 m resolution, then attributes each lost pixel to a **driver** (agriculture, barren
land, or seasonal herbs) by matching the NDVI time series of the year after the loss against
reference signatures. It runs on free public data (Sentinel-2, Dynamic World, ESA WorldCover) through
Google Earth Engine and cross-checks itself against Hansen Global Forest Change.

![Khammam, Telangana](docs/images/khammam_east_2019_2024_figure.png)

*Khammam, Telangana, 2019 → 2024: 499 ha of tree-cover loss in a forest–plantation mosaic. The
rectangular cleared blocks are harvested plantations. Right: the NDVI signature shapes each loss pixel
was matched against.*

## Why attribution matters

A loss map alone tells a forest department *that* trees disappeared. Deciding *what to do* depends on
*why*:

| Driver | What the NDVI curve looks like the year after | Typical response |
|---|---|---|
| **Agriculture** | one or two sharp green-ups (Kharif / Rabi) | encroachment enforcement |
| **Barren & others** | flat and low all year | erosion control, mining/construction check |
| **Seasonal herbs** | one broad monsoon flush, long dry decline | natural regeneration / assisted planting |

## How it works

```mermaid
flowchart LR
    A[AOI + two years] --> G[Shared 10 m UTM grid]
    G --> B[Tree probability<br/>BEFORE / AFTER<br/>Dynamic World or own maps]
    B --> C[Loss with hysteresis<br/>≥ 0.5 before, ≤ 0.3 after]
    C --> D[Neighbourhood filter<br/>core + grow]
    D --> E[Exclude existing cropland<br/>ESA WorldCover<br/>keep-mask override]
    E --> F[AFTER-year NDVI<br/>36 composites<br/>cloud gap-fill + smooth]
    F --> H[z-normalise<br/>nearest-signature match]
    S[Signatures: k-means on<br/>Dynamic World-labelled pixels] --> H
    H --> O[Driver map GeoTIFF<br/>area table · summary]
    O --> V[Cross-check vs<br/>Hansen GFC]
```

1. **One pixel grid for everything.** Every layer is requested through `ee.data.computePixels` on the
   same UTM affine transform, in parallel tiles sized under Earth Engine's 48 MB response cap. Before and
   after pixels line up exactly by construction, which pixel-wise change detection depends on.
2. **Loss with hysteresis.** A pixel counts as loss only if it was *clearly* tree before (probability
   ≥ 0.5) and is *clearly* not tree after (≤ 0.3); see [the experiment](#tuning-against-an-independent-reference) below.
3. **Neighbourhood filter.** Keep "core" loss pixels (≥ 3 loss pixels in a 3×3 window), then grow back
   to the loss pixels touching a core. Isolated noise is removed without eroding real patch edges, which
   a plain majority filter would do.
4. **Cropland exclusion.** Loss inside land that was already cropland is farm trees flickering in and out
   of the tree class, not forest loss. An optional `--keep` layer (e.g. plantation boundaries) overrides it.
5. **Driver attribution.** For each loss pixel, the AFTER year's 36-step NDVI curve is cloud-gap-filled
   (linear interpolation, edge extrapolation, Gaussian smoothing), z-normalised to keep *shape* rather
   than greenness, and assigned to the nearest signature by Euclidean distance.
6. **Self-derived signatures.** No hand-built library is needed: Dynamic World's AFTER-year labels give
   example pixels per driver (crops → agriculture; bare/built → barren; grass/scrub → seasonal herbs),
   and k-means turns each class into 3 shape centroids. Your own `.npy` signature files can be used
   instead (`--signatures`).

## Results

| | Khammam, Telangana | Gadchiroli, Maharashtra |
|---|---:|---:|
| Landscape | forest + pulpwood plantations | dry-deciduous forest |
| AOI | 11,753 ha | 11,593 ha |
| Tree-cover loss detected | **499 ha** | **28 ha** |
| → Agriculture | 87 ha (17%) | 3 ha (10%) |
| → Barren & others | 124 ha (25%) | 8 ha (28%) |
| → Seasonal herbs | 287 ha (58%) | 17 ha (62%) |
| Our loss also in Hansen GFC | 40% | 14% |
| Hansen loss we detect | 20% | 42% |
| Runtime (M-series laptop) | ~95 s | ~90 s |

Full outputs: [`results/`](results/).

![Gadchiroli, Maharashtra](docs/images/gadchiroli_2019_2024_figure.png)

*Gadchiroli is a control area. Dynamic World's tree share drops from 51% to 44% here, mostly
probabilities sliding from ~0.55 to ~0.45 in a forest that did not change. The pipeline correctly
reports only 28 ha of loss.*

### Tuning against an independent reference

My first version used a single 0.5 cut-off on both dates. Scored against Hansen Global Forest Change
([`exp_change_thresholds.py`](experiments/exp_change_thresholds.py)):

| Rule | Khammam loss | Confirmed by Hansen | Gadchiroli loss | Confirmed by Hansen |
|---|---:|---:|---:|---:|
| tree ≥ 0.5 → < 0.5 (single cut) | 1,634 ha | 20% | **936 ha** | **0.7%** |
| tree ≥ 0.5 → ≤ 0.3 (**hysteresis, default**) | 499 ha | **40%** | 28 ha | 14% |

The single cut produced 936 ha of almost entirely false loss in an unchanged forest. Requiring a clear
drop removed 97% of it and doubled precision in the plantation landscape. The full 20-setting sweep is in
[`results/threshold_sweep_*.csv`](results/).

### How to read the Hansen numbers

Hansen GFC is independent (Landsat, 30 m, stand-replacing loss of vegetation > 5 m tall), but it is *not*
ground truth for this question:
- Hansen misses **degradation** and loss of open-canopy trees that Dynamic World still calls "trees".
- The time windows differ (Hansen uses calendar years; this uses May–April years).
- Hansen-confirmed pixels are a lower bound on our precision, not a measure of it.

The honest summary: the hysteresis rule is clearly better than a single cut, and the remaining
disagreement is partly definitional. A proper accuracy assessment needs a stratified sample of
reference points labelled from high-resolution imagery, which is the next step.

## Quick start

```bash
git clone https://github.com/gurulingapppa/forest-loss-attribution.git
cd forest-loss-attribution
pip install -r requirements.txt

earthengine authenticate                      # one-time
export GEE_PROJECT="your-cloud-project-id"

python run.py --aoi aois/khammam_east.geojson --before 2019 --after 2024 --figure
```

Outputs in `outputs/`: `*_loss_drivers.tif` (0 = no loss, 1 = agriculture, 2 = barren, 3 = seasonal
herbs), `*_loss_area.csv`, `*_summary.json`, `*_figure.png`.

Use your own tree-cover maps (for example from
[sentinel2-tree-cover-mapping](https://github.com/gurulingapppa/sentinel2-tree-cover-mapping)) and
protect known plantation sites from the cropland mask:

```bash
python run.py --aoi district.geojson --before 2020 --after 2024 \
    --before-tif tree_cover_2020.tif --after-tif tree_cover_2024.tif --keep plantations.geojson
```

Unit tests (synthetic data, no Earth Engine account needed): `pip install pytest && pytest -q`

## Repository layout

```
forestloss/
  config.py      tunables, each with the reason for its value
  grid.py        shared UTM grid + tiled parallel computePixels fetcher
  layers.py      Earth Engine layers: Dynamic World, Sentinel-2 NDVI, WorldCover, Hansen
  change.py      loss detection, neighbourhood filter, masks, areas   (pure NumPy)
  signatures.py  gap-fill, z-normalise, k-means signatures, matching  (pure NumPy)
  pipeline.py    end-to-end run
  figures.py     summary figure
run.py           CLI
experiments/     threshold sweep against Hansen GFC
aois/            demo areas
results/         run summaries and experiment tables
tests/           14 unit tests on synthetic rasters and curves
```

## Limitations

- **Barren signatures are the weakest.** z-normalising an almost flat curve magnifies noise, so barren
  pixels can match any shape. A flatness test (NDVI amplitude below a threshold → barren) before shape
  matching would be more robust.
- **Dynamic World is weak on dry-deciduous forest**, which can look like scrub after leaf-fall. Passing
  better tree maps via `--before-tif/--after-tif` is the intended fix.
- **Signatures come from Dynamic World labels**, so the reported agreement with Dynamic World (60–65%)
  is a sanity check, not an accuracy figure.

## Background

This is a public-data rebuild of a loss-attribution pipeline I developed for a state forestry monitoring
programme. The original used proprietary tree-cover products and a hand-curated signature library; this
version swaps those for Dynamic World and self-derived signatures, adds the shared-grid fetcher,
hysteresis rule and independent cross-check, and is fully reproducible with a free Earth Engine account.

## Tech stack

Google Earth Engine · Sentinel-2 L2A · Dynamic World · ESA WorldCover · Hansen GFC · Python · NumPy /
SciPy · scikit-learn · rasterio · GeoPandas · matplotlib

## License

MIT. See [LICENSE](LICENSE).
