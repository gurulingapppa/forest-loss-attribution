"""
CLI entry point.

    python run.py --aoi aois/example.geojson --before 2019 --after 2024
    python run.py --aoi my_forest.geojson --before 2020 --after 2023 \
        --before-tif tc_2020.tif --after-tif tc_2023.tif --keep plantations.geojson

Years are monitoring years: 2019 means 1 May 2019 -> 30 Apr 2020.
"""
import argparse
import sys

from forestloss.pipeline import run


def main():
    ap = argparse.ArgumentParser(description="Detect tree-cover loss and attribute its driver.")
    ap.add_argument("--aoi", required=True, help="AOI boundary (GeoJSON / shapefile / GeoPackage)")
    ap.add_argument("--before", type=int, required=True, help="Earlier monitoring year")
    ap.add_argument("--after", type=int, required=True, help="Later monitoring year")
    ap.add_argument("--out", default=None, help="Output folder (default: outputs/)")
    ap.add_argument("--before-tif", default=None, help="Own tree-cover/probability raster for --before")
    ap.add_argument("--after-tif", default=None, help="Own tree-cover/probability raster for --after")
    ap.add_argument("--keep", default=None, help="Polygons where loss always counts (e.g. plantations)")
    ap.add_argument("--signatures", default=None, help="Folder of .npy signature files (one per class)")
    ap.add_argument("--no-cropland-mask", action="store_true", help="Keep loss inside existing cropland")
    ap.add_argument("--no-hansen", action="store_true", help="Skip the Hansen GFC cross-check")
    ap.add_argument("--figure", action="store_true", help="Also save a summary PNG")
    ap.add_argument("--title", default=None, help="Figure title")
    a = ap.parse_args()

    if a.after <= a.before:
        ap.error("--after must be later than --before")
    if bool(a.before_tif) != bool(a.after_tif):
        ap.error("pass both --before-tif and --after-tif, or neither")

    try:
        result = run(a.aoi, a.before, a.after, out_dir=a.out, before_tif=a.before_tif, after_tif=a.after_tif,
            keep_path=a.keep, signature_dir=a.signatures,
            exclude_cropland=not a.no_cropland_mask, hansen_check=not a.no_hansen)
        if a.figure:
            from forestloss.figures import make_figure
            png = result["class_tif"].replace("_loss_drivers.tif", "_figure.png")
            print("Figure:", make_figure(result, a.aoi, a.before, a.after, png, title=a.title))
    except Exception as e:
        print(f"FAILED: {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
