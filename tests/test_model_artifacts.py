import json
from pathlib import Path

import joblib

from flood_risk.data import load_processed_dataset


MODEL_FILES = [
    "models/occurrence_logistic.joblib",
    "models/occurrence_boosted.joblib",
    "models/occurrence_calibrator.joblib",
    "models/severity_boosted.joblib",
    "models/model_metadata.json",
]


def test_saved_model_artifacts_exist_and_load() -> None:
    missing = [path for path in MODEL_FILES if not Path(path).exists()]
    assert not missing, f"Missing model artifacts: {missing}"

    for path in MODEL_FILES:
        if path.endswith(".joblib"):
            assert joblib.load(path) is not None


def test_model_metadata_matches_processed_feature_schema() -> None:
    _table, schema = load_processed_dataset()

    with Path("models/model_metadata.json").open(encoding="utf-8") as file:
        metadata = json.load(file)

    expected_features = schema["categorical"] + schema["numeric"]

    assert metadata["features"] == expected_features
    assert metadata["categorical_features"] == schema["categorical"]
    assert metadata["numeric_features"] == schema["numeric"]
    assert 0.05 <= metadata["probability_threshold"] <= 0.95
    assert metadata["train_rows_monsoon"] > metadata["validation_rows_monsoon"]
    assert metadata["test_rows_monsoon"] > metadata["validation_rows_monsoon"]
