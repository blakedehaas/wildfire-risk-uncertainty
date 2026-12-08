"""Plot national FSim BP and geographically held-out ensemble reconstruction.

Run from the repository root:
    .venv/bin/python figures/bp_geographic_reconstruction.py

Reads the frozen Phase 9 prediction exports, canonical BP targets, and outer folds.
Only the final PNG and PDF are written; no intermediate aggregate is saved.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from matplotlib.colors import PowerNorm

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
PHASE9 = ROOT / "artifacts/evaluation/phase9/phase9-20261104-v1"
CANONICAL = ROOT / "artifacts/dataset/canonical/partitions"
FOLDS = ROOT / "artifacts/spatial_validation/05b/partitions"

# Frozen canonical raster geometry; 16 native 270 m cells give a 4.32 km map block.
HEIGHT, WIDTH = 11283, 17372
X0, Y0, CELL_M = -2362635.000000001, 3267674.999999998, 270.0
BLOCK = 16
MAP_HEIGHT, MAP_WIDTH = math.ceil(HEIGHT / BLOCK), math.ceil(WIDTH / BLOCK)
BLOCK_COUNT = MAP_HEIGHT * MAP_WIDTH
EXPECTED_TEST = (19595079, 19594646, 21984912, 22597733, 27044861)


def column(table, name):
    return table[name].to_numpy(zero_copy_only=False)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def aggregate():
    """Read one prediction tile at a time and validate frozen TEST support."""
    gate = json.loads((PHASE9 / "predictions_complete.json").read_text())
    complete = json.loads((PHASE9 / "complete.json").read_text())
    if (gate["studies"] != 5 or gate["manifest_sha256"] != complete["manifest_sha256"] or
            sha256(PHASE9 / "evaluation_manifest.json") != gate["manifest_sha256"]):
        raise ValueError("Phase 9 completion or manifest mismatch")

    count = np.zeros(BLOCK_COUNT, dtype=np.int64)
    target_sum = np.zeros(BLOCK_COUNT, dtype=np.float64)
    prediction_sum = np.zeros(BLOCK_COUNT, dtype=np.float64)
    seen = np.zeros(HEIGHT * WIDTH, dtype=bool)

    for study in range(1, 6):
        n = 0
        absolute_error_sum = 0.0
        paths = sorted((PHASE9 / "predictions" / f"outer_{study}").glob("*.parquet"))
        if not paths:
            raise ValueError(f"No predictions for study {study}")
        for path in paths:
            part = json.loads((PHASE9 / "partitions" / f"outer_{study}" / f"{path.stem}.json").read_text())
            sidecar = json.loads(path.with_suffix(".sha256.json").read_text())
            if (part["manifest_sha256"] != gate["manifest_sha256"] or
                    sidecar["sha256"] != sha256(path) or sidecar["n"] != part["n"] or
                    sidecar["input_cell_id_sha256"] != part["test_cell_id_sha256"]):
                raise ValueError(f"Frozen prediction integrity mismatch: {path}")

            tile = part["tile_name"]
            fold = pq.read_table(FOLDS / tile, columns=["cell_id", "outer_fold", f"train_eligible_fold_{study}"])
            canonical = pq.read_table(CANONICAL / tile, columns=["cell_id", "row", "column", "BP"])
            fold_ids = column(fold, "cell_id")
            if not np.array_equal(fold_ids, column(canonical, "cell_id")):
                raise ValueError(f"Canonical/fold IDs differ: {tile}")
            test = column(fold, "outer_fold") == study
            if np.any(test & column(fold, f"train_eligible_fold_{study}")):
                raise ValueError("TRAIN/TEST overlap")
            ids = fold_ids[test]
            if (len(ids) != part["n"] or
                    hashlib.sha256(np.ascontiguousarray(ids).tobytes()).hexdigest() != part["test_cell_id_sha256"]):
                raise ValueError(f"Phase 9 TEST cell IDs changed: {tile}")
            pred = pq.read_table(path, columns=["cell_id", "bp_mean"])
            if not np.array_equal(column(pred, "cell_id"), ids):
                raise ValueError(f"Prediction/TEST IDs differ: {path}")
            row = column(canonical, "row")[test]
            col = column(canonical, "column")[test]
            if (np.any(ids < 0) or np.any(ids >= len(seen)) or
                    not np.array_equal(ids, row.astype(np.int64) * WIDTH + col)):
                raise ValueError(f"Canonical raster geometry changed: {tile}")
            if np.any(seen[ids]):
                raise ValueError("A cell occurs in more than one TEST prediction")
            seen[ids] = True
            y = column(canonical, "BP")[test].astype(np.float64)
            p = column(pred, "bp_mean").astype(np.float64)
            if (not np.isfinite(y).all() or not np.isfinite(p).all() or
                    np.any((y < 0) | (y > 1)) or np.any((p < 0) | (p > 1))):
                raise ValueError(f"Invalid BP values: {tile}")

            block_index = (row // BLOCK) * MAP_WIDTH + col // BLOCK
            blocks, inverse = np.unique(block_index, return_inverse=True)
            count[blocks] += np.bincount(inverse, minlength=len(blocks))
            target_sum[blocks] += np.bincount(inverse, weights=y, minlength=len(blocks))
            prediction_sum[blocks] += np.bincount(inverse, weights=p, minlength=len(blocks))
            n += len(ids)
            absolute_error_sum += np.abs(p - y).sum(dtype=np.float64)

        phase9 = json.loads((PHASE9 / "summaries" / f"outer_{study}.json").read_text())
        if (n != EXPECTED_TEST[study - 1] or n != phase9["bp"]["n"] or
                abs(absolute_error_sum / n - phase9["bp"]["mae"]) > 2e-7):
            raise ValueError(f"Phase 9 support or BP MAE mismatch: study {study}")
        print(f"Study {study}: {n:,} validated TEST cells", flush=True)

    if int(count.sum()) != sum(EXPECTED_TEST) or int(seen.sum()) != sum(EXPECTED_TEST):
        raise ValueError("National TEST coverage mismatch")
    shape = (MAP_HEIGHT, MAP_WIDTH)
    mask = count.reshape(shape) == 0
    denominator = np.maximum(count.reshape(shape), 1)
    target = np.ma.array(target_sum.reshape(shape) / denominator * 100, mask=mask)
    prediction = np.ma.array(prediction_sum.reshape(shape) / denominator * 100, mask=mask)
    return target, prediction


def plot(target, prediction):
    """Use one full-range color scale for both maps."""
    maximum = max(float(target.max()), float(prediction.max()))
    norm = PowerNorm(gamma=.65, vmin=0, vmax=maximum)
    extent = [X0 / 1000, (X0 + WIDTH * CELL_M) / 1000,
              (Y0 - HEIGHT * CELL_M) / 1000, Y0 / 1000]
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.2), layout="constrained")
    for ax, values, title in zip(
        axes, (target, prediction),
        ("A  FSim simulated burn probability", "B  Held-out ensemble prediction"), strict=True,
    ):
        image = ax.imshow(values, extent=extent, origin="upper", interpolation="nearest",
                          cmap="viridis", norm=norm)
        ax.set(title=title, aspect="equal")
        ax.set_axis_off()
    colorbar = fig.colorbar(image, ax=axes, shrink=.78, pad=.015)
    colorbar.set_label("Burn probability (%)")
    stem = OUT / "bp_geographic_reconstruction"
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {stem.with_suffix('.png')} and {stem.with_suffix('.pdf')}")


def main():
    plot(*aggregate())


if __name__ == "__main__":
    main()
