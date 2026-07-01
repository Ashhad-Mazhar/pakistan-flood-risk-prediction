from pathlib import Path

import pandas as pd

from flood_risk.config import load_config
from flood_risk.data import load_processed_dataset
from flood_risk.utils import project_path


def test_configured_raw_files_exist() -> None:
    config = load_config()
    required_paths = [config["project"]["target_table"], *config["input_files"].values()]

    missing = [path for path in required_paths if not project_path(path).exists()]

    assert not missing, f"Missing raw input files: {missing}"


def test_processed_table_matches_feature_schema() -> None:
    table, schema = load_processed_dataset()
    features = schema["categorical"] + schema["numeric"]
    required_columns = features + schema["targets"] + schema["identifier"]
    missing_columns = [column for column in required_columns if column not in table.columns]

    assert not missing_columns, f"Processed table is missing columns: {missing_columns}"
    assert len(table) > 300_000
    assert table["district"].nunique() >= 100
    assert pd.api.types.is_datetime64_any_dtype(table["date"])
    assert table["date"].min().year == 2017
    assert table["date"].max().year == 2025


def test_dynamic_model_features_are_lagged() -> None:
    _table, schema = load_processed_dataset()
    numeric_features = schema["numeric"]
    dynamic_keywords = [
        "rainfall",
        "ndvi",
        "snow",
        "river",
        "tarbela",
        "nowshera",
        "mangla",
        "marala",
        "inflow",
        "outflow",
    ]

    unlagged_dynamic_features = [
        feature
        for feature in numeric_features
        if any(keyword in feature for keyword in dynamic_keywords) and not feature.startswith("lag1_")
    ]

    assert not unlagged_dynamic_features, (
        "Dynamic hydrometeorological features should be lagged for the 1-day-ahead framing: "
        f"{unlagged_dynamic_features}"
    )


def test_processed_artifacts_are_in_expected_location() -> None:
    assert Path("data/processed/district_day_modeling_table.parquet").exists()
    assert Path("data/processed/feature_schema.json").exists()
