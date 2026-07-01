"""Build the processed flood-risk modeling table."""

from __future__ import annotations

import pandas as pd

from flood_risk.config import load_config
from flood_risk.data import build_modeling_table, feature_schema, write_processed_dataset


def main() -> None:
    config = load_config()
    horizon = int(config["project"]["forecast_horizon_days"])
    table = build_modeling_table(config, forecast_horizon_days=horizon)
    schema = feature_schema(horizon)
    dataset_path, schema_path = write_processed_dataset(table, schema)

    summary = pd.Series(
        {
            "rows": len(table),
            "columns": len(table.columns),
            "districts": table["district"].nunique(),
            "date_min": table["date"].min().date().isoformat(),
            "date_max": table["date"].max().date().isoformat(),
            "flood_rows": int(table["flood_occurred"].sum()),
            "monsoon_rows": int(table["is_monsoon_season"].sum()),
            "forecast_horizon_days": horizon,
        }
    )
    print(summary.to_string())
    print(f"Wrote dataset: {dataset_path}")
    print(f"Wrote schema: {schema_path}")


if __name__ == "__main__":
    main()
