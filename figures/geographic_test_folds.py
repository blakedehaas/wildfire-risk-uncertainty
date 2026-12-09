"""Plot the frozen five outer TEST folds on the original EPSG:5070 grid.

Run from the repository root:
    .venv/bin/python figures/geographic_test_folds.py

Reads the accepted Checkpoint 5B fold partitions. No clustering, cross-validation,
model training, or inference is performed. The 16-cell (4.32 km) display blocks
match the original Phase 10 presentation map.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from matplotlib.colors import BoundaryNorm, ListedColormap
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
FOLDS = ROOT / "artifacts/spatial_validation/05b/partitions"
MANIFEST = ROOT / "artifacts/spatial_validation/05b/manifest.json"
SUMMARY = ROOT / "reports/spatial_validation/05b/tables/fold_summary.csv"
ORIGINAL_GRID = (ROOT / "artifacts/analysis/phase10_lab_presentation_20261104"
                 / "data/national_4p32km.npz")

# Frozen canonical EPSG:5070 geometry, as used by the original figure.
HEIGHT, WIDTH = 11283, 17372
X0, Y0, CELL_M = -2362635.000000001, 3267674.999999998, 270.0
BLOCK = 16
MAP_HEIGHT, MAP_WIDTH = math.ceil(HEIGHT / BLOCK), math.ceil(WIDTH / BLOCK)
BLOCK_COUNT = MAP_HEIGHT * MAP_WIDTH

# Muted, distinguishable categorical colors. Numerals provide a second cue.
COLORS = ("#786A9B", "#D49052", "#549C89", "#6E88AF", "#B96F91")


def fold_counts() -> np.ndarray:
    """Aggregate saved row-level fold labels to the original display grid."""
    manifest = json.loads(MANIFEST.read_text())
    with SUMMARY.open(newline="") as stream:
        expected = np.array([int(row["test_rows"]) for row in csv.DictReader(stream)], dtype=np.int64)
    if len(expected) != 5 or len(manifest["partition_hashes"]) != manifest["partition_count"]:
        raise ValueError("Accepted outer-fold metadata is incomplete")

    counts = np.zeros((5, BLOCK_COUNT), dtype=np.int32)
    totals = np.zeros(5, dtype=np.int64)
    for record in manifest["partition_hashes"]:
        path = FOLDS / record["partition"]
        table = pq.read_table(path, columns=["cell_id", "outer_fold"])
        ids = table["cell_id"].to_numpy()
        fold = table["outer_fold"].to_numpy()
        if (len(ids) != len(fold) or np.any((ids < 0) | (ids >= HEIGHT * WIDTH)) or
                np.any((fold < 1) | (fold > 5))):
            raise ValueError(f"Invalid frozen fold rows: {path}")
        totals += np.bincount(fold, minlength=6)[1:]
        row, column = np.divmod(ids, WIDTH)
        block = (row // BLOCK) * MAP_WIDTH + column // BLOCK
        key, n = np.unique((fold.astype(np.int64) - 1) * BLOCK_COUNT + block,
                           return_counts=True)
        counts.reshape(-1)[key] += n.astype(np.int32)

    if not np.array_equal(totals, expected) or int(counts.sum()) != manifest["row_count"]:
        raise ValueError("Fold totals differ from the accepted Checkpoint 5B summary")
    result = counts.reshape(5, MAP_HEIGHT, MAP_WIDTH)
    if ORIGINAL_GRID.exists():
        with np.load(ORIGINAL_GRID) as original:
            if not np.array_equal(result, original["fold_counts"]):
                raise ValueError("Fold display grid differs from the original Phase 10 map")
        print("Validated against the original Phase 10 fold grid", flush=True)
    print("Validated TEST rows per fold:", totals.tolist(), flush=True)
    return result


def plot(counts: np.ndarray) -> None:
    """Draw the original fold geometry with direct labels and no map furniture."""
    support = counts.sum(axis=0) > 0
    fold = np.argmax(counts, axis=0).astype(np.uint8) + 1
    display = np.ma.array(fold, mask=~support)
    cmap = ListedColormap(COLORS)
    cmap.set_bad("white")
    extent = (X0 / 1000, (X0 + WIDTH * CELL_M) / 1000,
              (Y0 - HEIGHT * CELL_M) / 1000, Y0 / 1000)

    # A one-pixel neutral seam marks only adjacent display blocks with different folds.
    seam = np.zeros(support.shape, dtype=bool)
    horizontal = support[:, 1:] & support[:, :-1] & (fold[:, 1:] != fold[:, :-1])
    vertical = support[1:, :] & support[:-1, :] & (fold[1:, :] != fold[:-1, :])
    seam[:, 1:] |= horizontal
    seam[1:, :] |= vertical
    overlay = np.ma.array(np.ones(support.shape), mask=~seam)

    plt.rcParams.update({"figure.facecolor": "white", "savefig.facecolor": "white",
                         "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(5.5, 3.65))
    ax.imshow(display, extent=extent, origin="upper", interpolation="nearest",
              cmap=cmap, norm=BoundaryNorm(np.arange(.5, 6.5), 5))
    ax.imshow(overlay, extent=extent, origin="upper", interpolation="nearest",
              cmap=ListedColormap(["#F1F0ED"]), vmin=0, vmax=1, alpha=.8)

    for number in range(1, 6):
        inside = distance_transform_edt(support & (fold == number))
        row, column = np.unravel_index(np.argmax(inside), inside.shape)
        x = extent[0] + (column + .5) * (extent[1] - extent[0]) / MAP_WIDTH
        y = extent[3] - (row + .5) * (extent[3] - extent[2]) / MAP_HEIGHT
        ax.text(x, y, str(number), ha="center", va="center", fontsize=17,
                fontweight="bold", color="#25313B",
                bbox={"boxstyle": "circle,pad=0.25", "facecolor": "white",
                      "edgecolor": "#52606A", "linewidth": .65, "alpha": .94})

    rows, columns = np.nonzero(support)
    pad_km = 35
    ax.set_xlim(extent[0] + columns.min() * (extent[1] - extent[0]) / MAP_WIDTH - pad_km,
                extent[0] + (columns.max() + 1) * (extent[1] - extent[0]) / MAP_WIDTH + pad_km)
    ax.set_ylim(extent[3] - (rows.max() + 1) * (extent[3] - extent[2]) / MAP_HEIGHT - pad_km,
                extent[3] - rows.min() * (extent[3] - extent[2]) / MAP_HEIGHT + pad_km)
    ax.set_aspect("equal")
    ax.set_axis_off()
    stem = OUT / "geographic_test_folds"
    fig.savefig(stem.with_suffix(".png"), dpi=350, bbox_inches="tight", pad_inches=.03)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=.03)
    plt.close(fig)
    print(f"Wrote {stem.with_suffix('.png')} and {stem.with_suffix('.pdf')}")


if __name__ == "__main__":
    plot(fold_counts())
