"""
figures.py
----------
One summary figure per run: true-colour BEFORE / AFTER, the loss-driver
map over the AFTER image, and the NDVI signature shapes the drivers were
matched against.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from . import config, layers  # noqa: E402
from .grid import fetch, load_aoi  # noqa: E402

DRIVER_COLOURS = {1: "#e8a33d", 2: "#8c5a3c", 3: "#3f9c5a"}   # agriculture, barren, herbs
INK, INK2, GRID_C, SURF = "#1b1b1b", "#55534e", "#e4e2dd", "#fcfcfb"


def _stretch(rgb):
    """(3, H, W) reflectance -> (H, W, 3) display image, 2-98 % stretch."""
    rgb = np.nan_to_num(rgb.astype(np.float32))
    lo, hi = np.nanpercentile(rgb[rgb > 0], [2, 98]) if (rgb > 0).any() else (0, 1)
    return np.clip((rgb - lo) / max(hi - lo, 1e-6), 0, 1).transpose(1, 2, 0)


def make_figure(result, aoi_path, year1, year2, out_png, title=None):
    grid = result["grid"]
    region = layers.aoi_geometry(load_aoi(aoi_path))
    before, _ = fetch(layers.true_colour(region, year1), grid)
    after, _ = fetch(layers.true_colour(region, year2), grid)
    class_map = result["class_map"]
    s = result["summary"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold",
                         "axes.titlesize": 11, "axes.titlecolor": INK, "figure.facecolor": SURF})
    fig = plt.figure(figsize=(19, 5.4))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1], wspace=0.12)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]

    axes[0].imshow(_stretch(before))
    axes[0].set_title(f"Before: dry season {year1 + 1}", loc="left")
    axes[1].imshow(_stretch(after))
    axes[1].set_title(f"After: dry season {year2 + 1}", loc="left")
    axes[2].imshow(_stretch(after) * 0.55 + 0.45)          # washed-out context
    cmap = ListedColormap([DRIVER_COLOURS[k] for k in sorted(DRIVER_COLOURS)])
    shown = np.ma.masked_equal(class_map, 0)
    axes[2].imshow(shown, cmap=cmap, vmin=0.5, vmax=3.5, interpolation="nearest")
    axes[2].set_title(f"Tree-cover loss by driver: {s['loss_final_ha']:,.0f} ha", loc="left")
    axes[2].legend(handles=[Patch(color=DRIVER_COLOURS[k], label=f"{v}  {a['area_ha']:,.0f} ha")
                            for (k, v), a in zip(config.CLASSES.items(), s["areas"])],
                   loc="lower left", frameon=True, framealpha=0.9, fontsize=9)
    for ax in axes:
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(GRID_C)

    ax = fig.add_subplot(gs[0, 3])
    t = np.arange(result["centroids"].shape[1])
    for c, lab in zip(result["centroids"], result["centroid_labels"]):
        ax.plot(t, c, color=DRIVER_COLOURS[int(lab)], lw=1.8, alpha=0.85)
    months = ["May", "Jul", "Sep", "Nov", "Jan", "Mar"]
    ax.set_xticks(np.linspace(0, len(t) - 1, len(months) + 1)[:-1], months)
    ax.set_title("NDVI signatures matched against (z-score)", loc="left")
    ax.set_box_aspect(1)
    ax.grid(color=GRID_C, lw=0.8), ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    hc = s.get("hansen_check")
    sub = (f"  ·  Hansen GFC cross-check: {hc['our_loss_confirmed_by_hansen_pct']:.0f}% of our loss confirmed"
           if hc else "")
    fig.suptitle((title or "Tree-cover loss attribution") + f"  ·  {year1} → {year2}{sub}",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_png
