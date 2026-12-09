# Evaluating Uncertainty Through Ensemble Disagreement in Wildfire Hazard Prediction

Research code for predicting simulated wildfire hazard from Dillon/FSim and SILVIS WUI data, then testing whether disagreement among five model predictions identifies higher-error locations. The study uses five geographic outer folds, a 25-model ensemble, and separate burn probability (BP) and conditional flame-length probability (FLP) evaluations. The completed independent-study report accompanies this repository; no report PDF or public report URL is tracked here.

**Targets are simulated FSim wildfire hazard estimates, not observed wildfire outcomes.**

## Data and setup

- Dillon et al., [Spatial datasets of probabilistic wildfire risk components for the United States (270 m), 3rd edition](https://www.fs.usda.gov/rds/archive/catalog/RDS-2016-0034-3): BP and six FLP rasters.
- SILVIS, [CONUS Wildland–Urban Interface change, 1990–2020, version 4](https://geoserver.silvis.forest.wisc.edu/geodata/wui_change_2020_v4/): 2020 WUI predictors.

The raw downloads, extracted data, canonical Parquet partitions, spatial-fold partitions, HPO SQLite databases, training cache, model checkpoints, and prediction exports are excluded from Git. The exact raw archive names and SHA-256 hashes are in [data/SOURCES.md](data/SOURCES.md). Python 3.12 and `uv` are required. The pinned PyTorch build uses the CUDA 13.0 wheel index; training and full inference require a compatible GPU.

```sh
uv sync --locked
```

Commands below describe the original pipeline and require the relevant untracked inputs. They have **not** been verified as a fresh-checkout reproduction of the full study.

## Pipeline

Run from the repository root. Generated compact manifests and tables are under ignored `artifacts/reports/`; large data and checkpoints are under ignored `artifacts/`.

```sh
# Construct the canonical 270 m dataset from extracted source data.
PYTHONHASHSEED=42 uv run wildfire-create-dataset --pilot
PYTHONHASHSEED=42 uv run wildfire-create-dataset --full --output artifacts/dataset/canonical/partitions --reports artifacts/dataset/canonical/run_reports
uv run wildfire-validate-dataset

# Derive the spatial radius, construct and validate five outer and inner folds.
PYTHONHASHSEED=42 uv run wildfire-spatial-dependence
uv run wildfire-spatial-folds
uv run wildfire-validate-folds
uv run wildfire-reproduce-folds
uv run wildfire-inner-folds
uv run wildfire-validate-inner-folds

# Train five members per outer fold from the frozen HPO selections.
uv run wildfire-train-ensembles launch
# The command prints an experiment path. Use status, pause, or resume with its name.

# Evaluate the frozen ensemble and the two reported rejection analyses.
uv run wildfire-evaluate-ensembles preflight
uv run wildfire-evaluate-ensembles evaluate
uv run wildfire-evaluate-ensembles export
uv run wildfire-evaluate-bp-uncertainty
uv run wildfire-evaluate-flp-uncertainty
```

The frozen outer-fold sample and centroid reference is tracked in `data/spatial_fold_reference.json`. The training command reads the original Optuna databases in `artifacts/hpo/` and a prebuilt `artifacts/training/hpo_cache_v1/`. The evaluation and uncertainty commands refer to frozen experiment paths in their source files and require the corresponding 25 checkpoints, canonical and fold partitions, and prediction exports. Those artifacts are not published here. Earlier `dev` commits contain the historical HPO implementation if that provenance needs to be examined. Full dataset construction, HPO, training, and large-scale inference were outside this repository cleanup.

## Published figures

The three report figures and PDF copies are in `figures/`:

- [Geographic test folds](figures/geographic_test_folds.png) — `uv run python figures/geographic_test_folds.py`
- [BP geographic reconstruction](figures/bp_geographic_reconstruction.png) — `uv run python figures/bp_geographic_reconstruction.py`
- [Uncertainty reliability](figures/uncertainty_reliability.png) — `uv run python figures/uncertainty_reliability.py`

Each script is retained beside its figure. The fold and uncertainty scripts use small included CSV inputs in `figures/`; the geographic maps also need the excluded fold, target, or prediction partitions. The uncertainty figure includes rejection levels of 0%, 10%, 20%, 30%, 40%, and 50%. Its 30% and 40% results are preserved in `figures/uncertainty_reliability_additional.csv`.
