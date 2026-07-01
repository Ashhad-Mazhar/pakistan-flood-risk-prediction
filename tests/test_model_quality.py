import pandas as pd


def _row(frame: pd.DataFrame, *, model: str, split: str) -> pd.Series:
    matches = frame.loc[(frame["model"] == model) & (frame["split"] == split)]
    assert len(matches) == 1, f"Expected one row for model={model!r}, split={split!r}"
    return matches.iloc[0]


def test_occurrence_model_meets_quality_bar() -> None:
    metrics = pd.read_csv("reports/tables/model_occurrence_metrics.csv")
    boosted = _row(metrics, model="boosted_calibrated", split="test")
    baseline = _row(metrics, model="rainfall_threshold", split="test")

    assert boosted["roc_auc"] >= 0.95
    assert boosted["pr_auc"] >= 0.98
    assert boosted["precision"] >= 0.90
    assert boosted["recall"] >= 0.90
    assert boosted["f1"] >= 0.90
    assert boosted["brier_score"] <= 0.08
    assert boosted["f1"] > baseline["f1"]
    assert boosted["brier_score"] < baseline["brier_score"]


def test_severity_model_meets_quality_bar() -> None:
    metrics = pd.read_csv("reports/tables/model_severity_metrics.csv")
    boosted = _row(metrics, model="boosted_log_area", split="test_positive_flood_rows")
    baseline = _row(metrics, model="median_positive_area", split="test_positive_flood_rows")

    assert boosted["mae"] <= 40
    assert boosted["rmse"] <= 90
    assert boosted["median_absolute_error"] <= 10
    assert boosted["r2"] >= 0.75
    assert boosted["mae"] < baseline["mae"]
    assert boosted["rmse"] < baseline["rmse"]


def test_risk_tiers_are_ordered_by_actual_flood_rate() -> None:
    summary = pd.read_csv("reports/tables/model_risk_tier_summary.csv").set_index("risk_tier")

    assert {"low", "watch", "warning", "severe"}.issubset(summary.index)
    assert summary.loc["low", "actual_flood_rate"] < summary.loc["watch", "actual_flood_rate"]
    assert summary.loc["watch", "actual_flood_rate"] < summary.loc["warning", "actual_flood_rate"]
    assert summary.loc["warning", "actual_flood_rate"] <= summary.loc["severe", "actual_flood_rate"]
    assert summary.loc["severe", "mean_actual_area"] > summary.loc["warning", "mean_actual_area"]
