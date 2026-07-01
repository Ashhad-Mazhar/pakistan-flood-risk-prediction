"""Generate flood-risk predictions with saved model artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from flood_risk.config import load_config
from flood_risk.data import load_processed_dataset
from flood_risk.risk import assign_risk_tier
from flood_risk.utils import MODELS_DIR, TABLES_DIR, project_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run saved flood-risk models on the processed table.")
    parser.add_argument(
        "--years",
        nargs="*",
        type=int,
        help="Optional year filter, for example: --years 2024 2025",
    )
    parser.add_argument(
        "--all-seasons",
        action="store_true",
        help="Score all rows instead of only monsoon-season rows.",
    )
    parser.add_argument(
        "--output",
        default=str(TABLES_DIR / "existing_model_predictions.csv"),
        help="CSV path for prediction output.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config()
    table, _schema = load_processed_dataset()

    with (MODELS_DIR / "model_metadata.json").open(encoding="utf-8") as file:
        metadata = json.load(file)

    features = metadata["features"]
    occurrence_model = joblib.load(MODELS_DIR / "occurrence_boosted.joblib")
    calibrator = joblib.load(MODELS_DIR / "occurrence_calibrator.joblib")
    severity_model = joblib.load(MODELS_DIR / "severity_boosted.joblib")

    scoring_frame = table.copy()
    if args.years:
        scoring_frame = scoring_frame.loc[scoring_frame["year"].isin(args.years)].copy()
    if not args.all_seasons:
        scoring_frame = scoring_frame.loc[scoring_frame["is_monsoon_season"] == 1].copy()

    raw_probability = occurrence_model.predict_proba(scoring_frame[features])[:, 1]
    flood_probability = calibrator.predict(raw_probability)
    predicted_area = np.expm1(severity_model.predict(scoring_frame[features]))
    predicted_area = np.clip(predicted_area, 0, None)

    output = scoring_frame[
        ["province", "district", "date", "year", "month", "flood_occurred", "flood_area_km2"]
    ].copy()
    output["flood_probability"] = flood_probability
    output["predicted_flood_area_km2"] = predicted_area
    output["predicted_flood_label"] = (
        output["flood_probability"] >= float(metadata["probability_threshold"])
    ).astype(int)
    output["risk_tier"] = [
        assign_risk_tier(probability, area, **config["risk_tiers"])
        for probability, area in zip(output["flood_probability"], output["predicted_flood_area_km2"])
    ]

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = project_path(str(output_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)

    print(f"Rows scored: {len(output)}")
    print(f"Output: {output_path}")
    print("\nRisk tier counts:")
    print(output["risk_tier"].value_counts().to_string())


if __name__ == "__main__":
    main()
