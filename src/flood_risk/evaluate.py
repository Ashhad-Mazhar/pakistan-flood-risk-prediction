"""Evaluation helpers for classification, severity, and risk-tier reporting."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


def confusion_counts(y_true: list[int], y_pred: list[int]) -> dict[str, int]:
    """Return binary-classification confusion matrix counts."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")

    true_positive = sum(1 for actual, pred in zip(y_true, y_pred) if actual == 1 and pred == 1)
    false_positive = sum(1 for actual, pred in zip(y_true, y_pred) if actual == 0 and pred == 1)
    true_negative = sum(1 for actual, pred in zip(y_true, y_pred) if actual == 0 and pred == 0)
    false_negative = sum(1 for actual, pred in zip(y_true, y_pred) if actual == 1 and pred == 0)

    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "false_negative": false_negative,
    }


def classification_metrics(
    y_true: pd.Series | np.ndarray,
    y_probability: pd.Series | np.ndarray,
    *,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    """Return common binary classification metrics."""
    y_true_array = np.asarray(y_true).astype(int)
    y_probability_array = np.asarray(y_probability).astype(float)
    y_pred = (y_probability_array >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true_array, y_pred, labels=[0, 1]).ravel()

    return {
        "threshold": threshold,
        "roc_auc": roc_auc_score(y_true_array, y_probability_array),
        "pr_auc": average_precision_score(y_true_array, y_probability_array),
        "brier_score": brier_score_loss(y_true_array, y_probability_array),
        "accuracy": accuracy_score(y_true_array, y_pred),
        "precision": precision_score(y_true_array, y_pred, zero_division=0),
        "recall": recall_score(y_true_array, y_pred, zero_division=0),
        "f1": f1_score(y_true_array, y_pred, zero_division=0),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def find_best_f1_threshold(y_true: pd.Series | np.ndarray, y_probability: pd.Series | np.ndarray) -> float:
    """Find a probability threshold that maximizes F1 on a validation set."""
    thresholds = np.linspace(0.05, 0.95, 181)
    scores = [
        f1_score(np.asarray(y_true).astype(int), np.asarray(y_probability) >= threshold, zero_division=0)
        for threshold in thresholds
    ]
    return float(thresholds[int(np.argmax(scores))])


def regression_metrics(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> dict[str, float]:
    """Return common severity-regression metrics in km2 space."""
    y_true_array = np.asarray(y_true).astype(float)
    y_pred_array = np.asarray(y_pred).astype(float)
    return {
        "mae": mean_absolute_error(y_true_array, y_pred_array),
        "rmse": mean_squared_error(y_true_array, y_pred_array) ** 0.5,
        "median_absolute_error": median_absolute_error(y_true_array, y_pred_array),
        "r2": r2_score(y_true_array, y_pred_array),
    }


def risk_tier_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Summarize actual outcomes by predicted operational risk tier."""
    tier_order = ["low", "watch", "warning", "severe"]
    summary = (
        frame.groupby("risk_tier", observed=True)
        .agg(
            rows=("flood_occurred", "size"),
            actual_flood_rows=("flood_occurred", "sum"),
            actual_flood_rate=("flood_occurred", "mean"),
            mean_actual_area=("flood_area_km2", "mean"),
            median_actual_area=("flood_area_km2", "median"),
            mean_predicted_area=("predicted_area_km2", "mean"),
            mean_probability=("flood_probability", "mean"),
        )
        .reindex(tier_order)
        .dropna(how="all")
        .reset_index()
    )
    summary["actual_flood_rate_pct"] = summary["actual_flood_rate"] * 100
    return summary
