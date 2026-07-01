"""Model factories for the flood-risk project."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def describe_recommended_models() -> dict[str, str]:
    """Return the intended model choices before concrete dependencies are added."""
    return {
        "occurrence_baseline": "season/rainfall threshold and logistic regression",
        "occurrence_main": "gradient-boosted decision-tree classifier",
        "severity_main": "gradient-boosted decision-tree regressor on log1p area",
        "calibration": "isotonic or sigmoid probability calibration",
    }


def preprocessing_pipeline(categorical_features: list[str], numeric_features: list[str], *, dense: bool) -> ColumnTransformer:
    """Create preprocessing for mixed tabular data."""
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense)),
        ]
    )
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler() if not dense else "passthrough"),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("categorical", categorical, categorical_features),
            ("numeric", numeric, numeric_features),
        ],
        remainder="drop",
        sparse_threshold=0.0 if dense else 0.3,
        verbose_feature_names_out=False,
    )


def logistic_occurrence_model(categorical_features: list[str], numeric_features: list[str]) -> Pipeline:
    """Create a logistic-regression baseline classifier."""
    return Pipeline(
        steps=[
            ("preprocess", preprocessing_pipeline(categorical_features, numeric_features, dense=False)),
            (
                "model",
                LogisticRegression(
                    max_iter=500,
                    class_weight="balanced",
                    solver="lbfgs",
                    random_state=42,
                ),
            ),
        ]
    )


def boosted_occurrence_model(categorical_features: list[str], numeric_features: list[str]) -> Pipeline:
    """Create the main gradient-boosted occurrence classifier."""
    return Pipeline(
        steps=[
            ("preprocess", preprocessing_pipeline(categorical_features, numeric_features, dense=True)),
            (
                "model",
                HistGradientBoostingClassifier(
                    learning_rate=0.05,
                    max_iter=250,
                    max_leaf_nodes=31,
                    l2_regularization=0.05,
                    early_stopping=True,
                    validation_fraction=0.15,
                    random_state=42,
                ),
            ),
        ]
    )


def boosted_severity_model(categorical_features: list[str], numeric_features: list[str]) -> Pipeline:
    """Create the main gradient-boosted severity regressor."""
    return Pipeline(
        steps=[
            ("preprocess", preprocessing_pipeline(categorical_features, numeric_features, dense=True)),
            (
                "model",
                HistGradientBoostingRegressor(
                    loss="squared_error",
                    learning_rate=0.05,
                    max_iter=300,
                    max_leaf_nodes=31,
                    l2_regularization=0.05,
                    early_stopping=True,
                    validation_fraction=0.15,
                    random_state=42,
                ),
            ),
        ]
    )


def tune_rainfall_threshold(
    frame: pd.DataFrame,
    *,
    feature: str,
    target: str = "flood_occurred",
) -> float:
    """Tune a simple rainfall threshold baseline on balanced accuracy."""
    candidates = np.unique(np.nanquantile(frame[feature], np.linspace(0.05, 0.95, 91)))
    y = frame[target].to_numpy()
    best_threshold = float(candidates[0])
    best_score = -1.0
    for threshold in candidates:
        pred = (frame[feature].to_numpy() >= threshold).astype(int)
        tp = ((pred == 1) & (y == 1)).sum()
        fp = ((pred == 1) & (y == 0)).sum()
        fn = ((pred == 0) & (y == 1)).sum()
        tn = ((pred == 0) & (y == 0)).sum()
        true_positive_rate = tp / (tp + fn) if tp + fn else 0.0
        true_negative_rate = tn / (tn + fp) if tn + fp else 0.0
        score = (true_positive_rate + true_negative_rate) / 2
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold
