"""Manuscript BP/FLP rejection curves from frozen Phase 10A and Phase 12 methods.

From the repository root, compute only the missing 30% and 40% thresholds once:
    .venv/bin/python figures/uncertainty_reliability.py --compute-missing

Thereafter, reproduce the figure from the tracked CSVs without scanning predictions:
    .venv/bin/python figures/uncertainty_reliability.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
PHASE9 = ROOT / "artifacts/evaluation/phase9/phase9-20261104-v1"
BP_CSV = ROOT / "reports/uncertainty/10a/rejection_performance.csv"
FLP_CSV = ROOT / "reports/uncertainty/12/rejection_performance.csv"
EXTRA_CSV = OUT / "uncertainty_reliability_additional.csv"
FRACTIONS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
EXISTING = (0.0, 0.1, 0.2, 0.5)
MISSING = (0.3, 0.4)
METHODS = {"bp": ("disagreement", "predicted_bp", "random"),
           "flp": ("disagreement", "entropy", "random")}
COLORS = {"disagreement": "#2166ac", "predicted_bp": "#d95f0e",
          "entropy": "#c99700", "random": "#555555"}
LABELS = {"disagreement": "Ensemble disagreement", "predicted_bp": "Predicted BP",
          "entropy": "Predictive entropy", "random": "Random (expected)"}


def original_rows():
    """Use the tracked evaluation results exactly at published thresholds."""
    result = {}
    for task, path, metric in (("bp", BP_CSV, "remaining_mae"),
                               ("flp", FLP_CSV, "remaining_mean_tv")):
        with path.open(newline="") as stream:
            source = list(csv.DictReader(stream))
        by_key = {(int(r["study"]), r["method"], float(r["rejected_fraction"])): r for r in source}
        if len(by_key) != len(source):
            raise ValueError(f"Duplicate rows in {path}")
        for study in range(1, 6):
            for method in METHODS[task]:
                for fraction in EXISTING:
                    record = by_key[(study, method, fraction)]
                    result[(task, study, method, fraction)] = (
                        float(record[metric]), float(record["high_error_recall"])
                    )
            baseline = result[(task, study, "random", 0.0)][0]
            for method in METHODS[task]:
                if abs(result[(task, study, method, 0.0)][0] - baseline) > 2e-7:
                    raise ValueError(f"{task} zero-rejection values differ: study {study}")
            for fraction in EXISTING:
                if task == "bp":
                    # All exported BP values are below 0.5, making entropy and
                    # predicted BP identical rankings in Phase 10A.
                    a = by_key[(study, "predicted_bp", fraction)]
                    b = by_key[(study, "entropy", fraction)]
                    if (abs(float(a[metric]) - float(b[metric])) > 1e-12 or
                            abs(float(a["high_error_recall"]) - float(b["high_error_recall"])) > 1e-12):
                        raise ValueError("Phase 10A predicted BP and entropy rows differ")
                random = result[(task, study, "random", fraction)]
                if (abs(random[1] - fraction) > 1e-6 or
                        abs(random[0] - result[(task, study, "random", 0.0)][0]) > 1e-12):
                    raise ValueError(f"Invalid random expectation: {task}, study {study}")
    return result


def tracked_support():
    """Read support counts from tracked Phase 10A and Phase 12 tables."""
    result = {}
    with (ROOT / "reports/uncertainty/10a/associations.csv").open(newline="") as stream:
        for record in csv.DictReader(stream):
            if record["study"].isdigit():
                result[("bp", int(record["study"]))] = int(record["n"])
    with (ROOT / "reports/uncertainty/12/study_summary.csv").open(newline="") as stream:
        for record in csv.DictReader(stream):
            result[("flp", int(record["study"]))] = int(record["flp_valid_n"])
    if len(result) != 10:
        raise ValueError("Tracked support tables must contain five BP and five FLP studies")
    return result


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def flp_arrays(study):
    """Reuse Phase 12's valid-mask and score definitions, one study at a time."""
    from wildfire_risk_uncertainty.analysis.phase12 import (
        categorical_entropy,
        columns,
        disagreement,
        fold_and_target,
        total_variation,
        validate_distribution,
    )

    ids_parts, error_parts, disagreement_parts, entropy_parts = [], [], [], []
    valid_n = test_n = 0
    tv_sum = 0.0
    gate = json.loads((PHASE9 / "predictions_complete.json").read_text())
    paths = sorted((PHASE9 / "predictions" / f"outer_{study}").glob("*.parquet"))
    if not paths:
        raise ValueError(f"Missing frozen predictions for study {study}")
    for path in paths:
        part = json.loads((PHASE9 / "partitions" / f"outer_{study}" / f"{path.stem}.json").read_text())
        sidecar = json.loads(path.with_suffix(".sha256.json").read_text())
        if (part["manifest_sha256"] != gate["manifest_sha256"] or
                sidecar["sha256"] != sha256(path) or sidecar["n"] != part["n"] or
                sidecar["input_cell_id_sha256"] != part["test_cell_id_sha256"]):
            raise ValueError(f"Prediction integrity mismatch: {path}")
        ids, test, _, valid, target = fold_and_target(part["tile_name"], study)
        test_ids = ids[test]
        if (len(test_ids) != part["n"] or
                hashlib.sha256(np.ascontiguousarray(test_ids).tobytes()).hexdigest() != part["test_cell_id_sha256"]):
            raise ValueError(f"Frozen TEST support changed: {path}")
        pred = pq.read_table(path, columns=["cell_id", *[f"flp{k}_mean" for k in range(1, 7)],
                                             *[f"flp{k}_between_variance" for k in range(1, 7)]])
        if not np.array_equal(pred["cell_id"].to_numpy(), test_ids):
            raise ValueError(f"Prediction/TEST IDs differ: {path}")
        p_all = columns(pred, [f"flp{k}_mean" for k in range(1, 7)])
        validate_distribution(p_all)
        keep = valid[test]
        test_n += len(test_ids)
        valid_n += int(keep.sum())
        if not keep.any():
            if part["stats"]["flp"]["n"]:
                raise ValueError(f"Phase 9 FLP mask differs: {path}")
            continue
        y = target[test][keep]
        p = p_all[keep]
        v = columns(pred, [f"flp{k}_between_variance" for k in range(1, 7)])[keep]
        validate_distribution(y)
        error = total_variation(p, y)
        tile = part["stats"]["flp"]
        if (int(keep.sum()) != tile["n"] or
                abs(float(error.mean()) - tile["tv"] / tile["n"]) > 2e-7):
            raise ValueError(f"Phase 9 tile FLP result changed: {path}")
        tv_sum += error.sum(dtype=np.float64)
        ids_parts.append(test_ids[keep])
        error_parts.append(error.astype(np.float32))
        disagreement_parts.append(disagreement(v).astype(np.float32))
        entropy_parts.append(categorical_entropy(p).astype(np.float32))
    summary = json.loads((PHASE9 / "summaries" / f"outer_{study}.json").read_text())
    if (valid_n != summary["flp"]["n"] or test_n != summary["bp"]["n"] or
            abs(tv_sum / valid_n - summary["flp"]["mean_tv"]) > 2e-7):
        raise ValueError(f"Phase 9 FLP support or TV differs: study {study}")
    return tuple(np.concatenate(parts) for parts in
                 (ids_parts, error_parts, disagreement_parts, entropy_parts))


def compute_missing(existing):
    """Compute 30% and 40% using each evaluation's original ranking rules."""
    from wildfire_risk_uncertainty.analysis.phase10a import (
        exact_tail_mask,
        load_study,
        rejection_metrics,
    )
    from wildfire_risk_uncertainty.analysis.phase12 import (
        high_error_mask,
        stable_descending,
    )

    gate = json.loads((PHASE9 / "predictions_complete.json").read_text())
    complete = json.loads((PHASE9 / "complete.json").read_text())
    if (gate["studies"] != 5 or gate["manifest_sha256"] != complete["manifest_sha256"] or
            sha256(PHASE9 / "evaluation_manifest.json") != gate["manifest_sha256"]):
        raise ValueError("Frozen Phase 9 completion or manifest mismatch")
    rows = []
    for study in range(1, 6):
        ids, target, pred, variance = load_study(study)
        error = np.abs(pred.astype(np.float64) - target).astype(np.float32)
        baseline = float(error.mean(dtype=np.float64))
        if abs(baseline - existing[("bp", study, "random", 0.0)][0]) > 2e-7:
            raise ValueError(f"BP baseline differs from Phase 10A: study {study}")
        high = exact_tail_mask(error, .10, largest=True)
        if high.sum() != round(len(error) * .10):
            raise ValueError("BP high-error support differs")
        for fraction in MISSING:
            for method, score in (("disagreement", variance), ("predicted_bp", pred)):
                remaining, recall, _ = rejection_metrics(score, error, high, fraction)
                rows.append(("bp", study, method, fraction, len(error), round(len(error) * fraction),
                             remaining, recall))
            rows.append(("bp", study, "random", fraction, len(error), round(len(error) * fraction),
                         baseline, fraction))
        del ids, target, pred, variance, error, high

        ids, error, disagreement, entropy = flp_arrays(study)
        baseline = float(error.mean())
        if abs(baseline - existing[("flp", study, "random", 0.0)][0]) > 2e-7:
            raise ValueError(f"FLP baseline differs from Phase 12: study {study}")
        high = high_error_mask(error, ids)
        if high.sum() != round(len(error) * .10):
            raise ValueError("FLP high-error support differs")
        for method, score in (("disagreement", disagreement), ("entropy", entropy)):
            order = stable_descending(score, ids)
            cumulative_error = np.cumsum(error[order], dtype=np.float64)
            cumulative_high = np.cumsum(high[order], dtype=np.int64)
            total_error = float(cumulative_error[-1])
            for fraction in MISSING:
                k = round(len(error) * fraction)
                rows.append(("flp", study, method, fraction, len(error), k,
                             (total_error - cumulative_error[k - 1]) / (len(error) - k),
                             int(cumulative_high[k - 1]) / int(high.sum())))
            del order, cumulative_error, cumulative_high
        for fraction in MISSING:
            k = round(len(error) * fraction)
            rows.append(("flp", study, "random", fraction, len(error), k, baseline, k / len(error)))
        print(f"Computed missing thresholds for study {study}", flush=True)
    with EXTRA_CSV.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("task", "study", "method", "rejected_fraction", "support_n", "rejected_n",
                         "remaining_error", "high_error_recall"))
        writer.writerows(rows)


def load_additional(existing):
    with EXTRA_CSV.open(newline="") as stream:
        records = list(csv.DictReader(stream))
    if len(records) != 60:
        raise ValueError("Expected 60 additional study-level rows")
    result = dict(existing)
    support = tracked_support()
    for record in records:
        task = record["task"]
        study = int(record["study"])
        method = record["method"]
        fraction = float(record["rejected_fraction"])
        key = (task, study, method, fraction)
        if key in result or task not in METHODS or method not in METHODS[task] or fraction not in MISSING:
            raise ValueError(f"Unexpected additional row: {key}")
        n = int(record["support_n"])
        k = int(record["rejected_n"])
        if n != support[(task, study)] or k != round(n * fraction):
            raise ValueError(f"Invalid support or rejection count: {key}")
        value = (float(record["remaining_error"]), float(record["high_error_recall"]))
        if not np.isfinite(value).all() or value[0] < 0 or not 0 <= value[1] <= 1:
            raise ValueError(f"Invalid rejection metrics: {key}")
        if (method == "random" and
                (abs(value[0] - existing[(task, study, "random", 0.0)][0]) > 2e-7 or
                 abs(value[1] - k / n) > 1e-6)):
            raise ValueError(f"Random expectation differs: {key}")
        result[key] = value
    expected_keys = {(task, study, method, fraction) for task in METHODS for study in range(1, 6)
                     for method in METHODS[task] for fraction in FRACTIONS}
    if result.keys() != expected_keys:
        raise ValueError("Missing or extra plotting rows")
    return result


def plot(rows):
    """Equal-fold means; convert only the displayed BP and recall units."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10,
                         "axes.labelsize": 9.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
                         "legend.fontsize": 9, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.95))
    fig.subplots_adjust(left=.075, right=.985, bottom=.27, top=.91, wspace=.68)
    panels = (("bp", 0, "A. BP error", "BP MAE (pp)"),
              ("bp", 1, "B. BP high-error recall", "High-error recall (%)"),
              ("flp", 0, "C. FLP error", "FLP mean TV"),
              ("flp", 1, "D. FLP high-error recall", "High-error recall (%)"))
    for ax, (task, metric_index, title, ylabel) in zip(axes, panels, strict=True):
        for method in METHODS[task]:
            values = [float(np.mean([rows[(task, study, method, f)][metric_index]
                                     for study in range(1, 6)])) for f in FRACTIONS]
            if (task == "bp" and metric_index == 0) or metric_index == 1:
                values = [100 * value for value in values]
            ax.plot(np.array(FRACTIONS) * 100, values, marker="o", markersize=3.3,
                    linewidth=1.6, color=COLORS[method], clip_on=False,
                    linestyle="--" if method == "random" else "-")
        ax.set(title=title, ylabel=ylabel, xlim=(0, 50), xticks=np.arange(0, 51, 10))
        ax.grid(axis="y", color="0.90", linewidth=.5)
        ax.set_axisbelow(True)
        if metric_index == 1:
            ax.set(ylim=(0, 100), yticks=np.arange(0, 101, 10))
        elif task == "bp":
            ax.set(ylim=(.255, .40), yticks=np.arange(.26, .401, .02))
        else:
            ax.set(ylim=(.430, .455), yticks=np.arange(.430, .4551, .005))
    handles = [Line2D([], [], color=COLORS[method], marker="o", markersize=3.3,
                      linewidth=1.6, linestyle="--" if method == "random" else "-",
                      label=LABELS[method])
               for method in ("disagreement", "predicted_bp", "entropy", "random")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .015),
               ncol=4, frameon=False, columnspacing=1.3, handlelength=1.6)
    fig.supxlabel("Predictions Rejected (%)", y=.13, fontsize=9.5)
    stem = OUT / "uncertainty_reliability"
    fig.savefig(stem.with_suffix(".png"), dpi=350, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {stem.with_suffix('.png')} and {stem.with_suffix('.pdf')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compute-missing", action="store_true",
                        help="Compute only 30% and 40% from frozen full-support exports")
    args = parser.parse_args()
    existing = original_rows()
    if args.compute_missing:
        compute_missing(existing)
    plot(load_additional(existing))


if __name__ == "__main__":
    main()
