# Pakistan Flood Risk ML Project

This project builds a district-level flood-risk modeling workflow for Pakistan using the Kaggle **Pakistan Flood Risk Dataset (GEE Derived)**. The goal is to turn daily rainfall, vegetation, snow, river, dam, soil, terrain, and flood-label data into an operational model that can answer three practical questions for a district-date:

1. Is flooding likely during monsoon season?
2. If flooding happens, how large might the affected area be?
3. What risk tier should be assigned for planning: `low`, `watch`, `warning`, or `severe`?

## Dataset Description

This project uses the **[Pakistan Flood Risk Dataset (GEE Derived)](https://www.kaggle.com/datasets/geeti23/pakistan-flood-risk-dataset-gee-derived)** from Kaggle. The dataset provides district-level daily flood-risk data for Pakistan, combining flood labels with environmental, terrain, hydrological, and remote-sensing indicators derived through Google Earth Engine.

The raw data includes district-day records along with supporting national-day and static geographic features. These sources are joined into a single modeling table where each row represents a district on a specific date.

The main feature groups used in this project include:

| Feature group | Examples                                                   |
| ------------- | ---------------------------------------------------------- |
| Rainfall      | Daily rainfall, rolling rainfall totals                    |
| Vegetation    | NDVI-based indicators                                      |
| Snow          | Snow-cover related variables                               |
| Hydrology     | River and dam-related indicators                           |
| Soil          | Soil moisture and soil condition features                  |
| Terrain       | Elevation, slope, and other static geographic features     |
| Calendar      | Month, monsoon-season indicator, and date-derived features |
| Flood labels  | Flood occurrence and affected flood area                   |

The project treats the raw Kaggle files as read-only source data. The processed modeling table is generated locally by joining the raw sources, creating calendar fields, and adding 1-day lagged dynamic predictors for flood forecasting.

## Modeling Approach

The project uses a two-stage design:

1. **Flood occurrence classifier**
   - Target: `flood_occurred`
   - Main model: gradient-boosted decision trees
   - Training scope: monsoon-season rows
   - Reason: non-monsoon rows have zero flood events in this dataset, so a full-year classifier would mostly learn the calendar instead of the hard flood-risk signal.

2. **Flood severity regressor**
   - Target: `log1p(flood_area_km2)` on positive flood rows
   - Main model: gradient-boosted regression
   - Reason: flood area is zero-inflated and highly skewed, so occurrence and severity are cleaner as separate tasks.

3. **Risk-tier layer**
   - Inputs: calibrated flood probability and predicted flood area
   - Output: `low`, `watch`, `warning`, or `severe`
   - Reason: emergency-planning decisions need an interpretable action tier, not just raw model scores.

## Results

The final models were evaluated on a held-out **2024–2025** test split. The occurrence model was evaluated on monsoon-season district-days, and the severity model was evaluated on positive flood rows.

### Flood Occurrence

The main occurrence model is a calibrated gradient-boosted classifier. The binary threshold was selected on the 2023 validation split by maximizing F1.

| Metric      | Test Value |
| ----------- | ---------: |
| ROC-AUC     |     0.9806 |
| PR-AUC      |     0.9928 |
| Brier score |     0.0451 |
| Precision   |     0.9500 |
| Recall      |     0.9733 |
| F1          |     0.9615 |

### Flood Severity

The severity model predicts `log1p(flood_area_km2)` for positive flood rows.

| Metric                |  Test Value |
| --------------------- | ----------: |
| MAE                   | 25.3273 km² |
| RMSE                  | 57.9550 km² |
| Median absolute error |  5.0023 km² |
| R²                    |      0.8516 |

### Risk Tiers

The risk-tier layer combines calibrated flood probability and predicted flood area into `low`, `watch`, `warning`, and `severe`.

| Risk tier |   Rows | Actual flood rate | Mean actual area | Mean predicted area | Mean probability |
| --------- | -----: | ----------------: | ---------------: | ------------------: | ---------------: |
| low       |  5,538 |             5.81% |       0.1574 km² |          1.5523 km² |           0.0309 |
| watch     |    934 |            28.80% |       0.5782 km² |          0.9397 km² |           0.3064 |
| warning   | 17,863 |            93.69% |      25.4575 km² |         18.1766 km² |           0.9393 |
| severe    |  4,701 |           100.00% |     283.1942 km² |        263.2620 km² |           0.9996 |

The tiers increase cleanly in actual flood rate, from **5.81%** in `low` to **100.00%** in `severe`, while the `severe` tier captures much larger flood-area events.

## Limitations

* The dataset is GEE-derived, so high metrics may partly reflect how separable the dataset labels are from the available remote-sensing and hydrological features.
* The model predicts **district-day risk**, not neighborhood-level or infrastructure-level exposure.
* The main occurrence model is **monsoon-focused** because the dataset has no flood events outside monsoon season.
* The severity model is trained only on positive flood rows, so area predictions are most meaningful after meaningful flood risk has already been identified.
* Risk-tier thresholds are project-defined and could be adjusted for different planning preferences.
* The dataset covers a limited historical window, with the final test split covering **2024–2025**.

## Project Structure

```text
.
├── data/
│   ├── raw/                         # Kaggle dataset files go here locally
│   └── processed/                   # Generated modeling table and feature schema
├── src/flood_risk/                  # Reusable data, feature, model, evaluation, and risk logic
├── scripts/                         # End-to-end commands
├── configs/baseline.yaml            # Canonical feature, split, path, and risk-tier config
├── reports/                         # Generated result tables
├── models/                          # Saved model artifacts
└── tests/                           # Small project logic tests
```

## Environment Setup

This project uses `uv`.

```bash
uv sync
```

For local commands, use:

```bash
uv run python <script>
```

## Download The Kaggle Data

1. Open the Kaggle dataset page.
2. Download and unzip the dataset.
3. Move all unzipped files directly into `data/raw/`.

## Workflow 1: Process Data And Train From Scratch

Use this section when you want to rebuild the project end to end from raw Kaggle files.

### 1. Build The Processed Modeling Table

```bash
uv run python scripts/build_dataset.py
```

This reads the raw files from `data/raw/`, joins the district-day and national-day sources, creates calendar features, creates 1-day lagged predictors, and writes:

```text
data/processed/district_day_modeling_table.parquet
data/processed/feature_schema.json
```

### 2. Train The Models

```bash
uv run python scripts/train.py
```

This trains:

- a rainfall-threshold baseline
- a logistic-regression occurrence baseline
- a gradient-boosted flood occurrence classifier
- an isotonic probability calibrator
- a median-area severity baseline
- a gradient-boosted flood severity regressor

The training script uses a time split:

```text
Train:      2017-2022
Validation: 2023
Test:       2024-2025
```

It writes model artifacts to:

```text
models/
```

and result tables to:

```text
reports/tables/
```

It also regenerates:

```text
project_notes/MODELING_FINDINGS.md
```

### 3. Print The Saved Evaluation Tables

```bash
uv run python scripts/evaluate.py
```

This prints the saved occurrence metrics, severity metrics, and risk-tier summary from `reports/tables/`.

### 4. Run Tests

```bash
uv run pytest
```

The tests check risk-tier logic, raw/processed data contracts, saved model artifacts, feature-schema consistency, and minimum expected model-quality thresholds from the generated evaluation tables.

## Workflow 2: Run The Existing Saved Models

Use this section when the processed table and saved model artifacts already exist and you want to generate predictions without retraining.

Required files:

```text
data/processed/district_day_modeling_table.parquet
data/processed/feature_schema.json
models/occurrence_boosted.joblib
models/occurrence_calibrator.joblib
models/severity_boosted.joblib
models/model_metadata.json
```

If `data/processed/` does not exist yet, run the data-processing step first:

```bash
uv run python scripts/build_dataset.py
```

Then generate predictions with the existing trained models:

```bash
uv run python scripts/predict.py
```

By default, this scores monsoon-season rows only, because the occurrence model was designed around the EDA finding that floods occur only in monsoon rows in this dataset.

To score specific years:

```bash
uv run python scripts/predict.py --years 2024 2025
```

To score all seasons:

```bash
uv run python scripts/predict.py --all-seasons
```

The prediction output is written to:

```text
reports/tables/existing_model_predictions.csv
```

The output includes district/date identifiers, actual labels where available, predicted flood probability, predicted flood area, predicted binary flood label, and the operational risk tier.