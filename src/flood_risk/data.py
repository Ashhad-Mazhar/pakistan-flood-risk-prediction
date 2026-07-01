"""Data loading and canonical table construction helpers."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from flood_risk.utils import PROCESSED_DATA_DIR, project_path


def read_csv_rows(path: Path) -> Iterable[dict[str, str]]:
    """Yield rows from a CSV file as dictionaries."""
    with path.open(newline="", encoding="utf-8-sig") as file:
        yield from csv.DictReader(file)


def district_day_key(row: dict[str, str]) -> tuple[str, str, str]:
    """Return the standard district-day key for cleaned panel files."""
    return row["province"], row["district"], row["date"]


def district_static_key(row: dict[str, str]) -> tuple[str, str]:
    """Return the standard district key for cleaned static files."""
    return row["province"], row["district"]


def national_day_key(row: dict[str, str]) -> str:
    """Return the date key for national daily hydrology files."""
    return row["date"]


DISTRICT_DAY_KEYS = ["province", "district", "date"]
DISTRICT_STATIC_KEYS = ["province", "district"]
NATIONAL_DAY_KEYS = ["date"]


DISTRICT_DYNAMIC_COLUMNS = [
    "rainfall_mm",
    "rainfall_mm_log1p",
    "rainfall_3day_rolling_mm",
    "rainfall_7day_rolling_mm",
    "ndvi_value",
    "snow_cover_pct",
    "snow_present",
]


NATIONAL_DYNAMIC_COLUMNS = [
    "river_total_inflow_cusecs",
    "river_total_outflow_cusecs",
    "river_max_inflow_cusecs",
    "river_max_outflow_cusecs",
    "tarbela_water_level_ft",
    "tarbela_inflow_cusecs",
    "tarbela_outflow_cusecs",
    "nowshera_kabul_inflow_cusecs",
    "mangla_water_level_ft",
    "mangla_inflow_cusecs",
    "mangla_outflow_cusecs",
    "marala_chenab_inflow_cusecs",
    "total_inflows_current_year_cusecs",
    "total_inflows_last_year_cusecs",
]


STATIC_NUMERIC_COLUMNS = [
    "lat",
    "lon",
    "landcover_max",
    "landcover_mean",
    "landcover_min",
    "soil_oc_max",
    "soil_oc_mean",
    "soil_oc_min",
    "elevation_max_m",
    "elevation_mean_m",
    "elevation_min_m",
    "slope_max_deg",
    "slope_mean_deg",
    "has_below_sea_level_area",
    "elevation_min_m_clipped",
    "soil_texture_id",
    "is_mixed_soil_type",
]


CATEGORICAL_COLUMNS = ["province", "district", "soil_texture_name"]
CALENDAR_COLUMNS = ["month", "day_of_year", "day_of_year_sin", "day_of_year_cos"]
TARGET_COLUMNS = ["flood_occurred", "flood_area_km2"]


def read_project_csv(relative_path: str | Path, *, parse_dates: list[str] | None = None) -> pd.DataFrame:
    """Read a CSV using a path relative to the project root."""
    return pd.read_csv(project_path(str(relative_path)), parse_dates=parse_dates)


def build_modeling_table(config: dict[str, Any], *, forecast_horizon_days: int | None = None) -> pd.DataFrame:
    """Build the canonical district-day modeling table.

    The table uses flood labels as the base, joins all feature sources, and adds
    lagged dynamic features so row date `t` can be predicted from information as
    of `t - forecast_horizon_days`.
    """
    input_files = config["input_files"]
    horizon = forecast_horizon_days or int(config["project"]["forecast_horizon_days"])

    flood = read_project_csv(input_files["flood"], parse_dates=["date"])

    rainfall = read_project_csv(input_files["rainfall"], parse_dates=["date"]).drop(columns=["lat", "lon"])
    ndvi = read_project_csv(input_files["ndvi"], parse_dates=["date"])
    snow = read_project_csv(input_files["snow"], parse_dates=["date"])
    soil = read_project_csv(input_files["soil"])
    topography = read_project_csv(input_files["topography"])
    river = read_project_csv(input_files["river"], parse_dates=["date"])
    dam = read_project_csv(input_files["dam"], parse_dates=["date"])

    table = (
        flood.merge(rainfall, on=["province", "district", "date", "year", "month", "day"], how="left")
        .merge(ndvi, on=["province", "district", "date", "year", "month"], how="left")
        .merge(snow, on=["province", "district", "date", "year", "month"], how="left")
        .merge(soil, on=DISTRICT_STATIC_KEYS, how="left")
        .merge(topography, on=DISTRICT_STATIC_KEYS, how="left")
        .merge(river, on=["date", "year", "month", "day"], how="left")
        .merge(dam, on="date", how="left")
    )

    table = table.sort_values(["province", "district", "date"]).reset_index(drop=True)
    table["day_of_year"] = table["date"].dt.dayofyear
    angle = 2 * 3.141592653589793 * table["day_of_year"] / 365.25
    table["day_of_year_sin"] = angle.map(__import__("math").sin)
    table["day_of_year_cos"] = angle.map(__import__("math").cos)

    dynamic_columns = DISTRICT_DYNAMIC_COLUMNS + NATIONAL_DYNAMIC_COLUMNS
    for column in dynamic_columns:
        table[f"lag{horizon}_{column}"] = table.groupby(["province", "district"], observed=True)[column].shift(
            horizon
        )

    lag_columns = [f"lag{horizon}_{column}" for column in dynamic_columns]
    table = table.dropna(subset=lag_columns).reset_index(drop=True)
    table["forecast_horizon_days"] = horizon

    return table


def feature_schema(forecast_horizon_days: int) -> dict[str, list[str]]:
    """Return the model feature schema for the processed table."""
    lag_dynamic = [
        f"lag{forecast_horizon_days}_{column}" for column in DISTRICT_DYNAMIC_COLUMNS + NATIONAL_DYNAMIC_COLUMNS
    ]
    numeric = CALENDAR_COLUMNS + lag_dynamic + STATIC_NUMERIC_COLUMNS
    return {
        "categorical": CATEGORICAL_COLUMNS,
        "numeric": numeric,
        "targets": TARGET_COLUMNS,
        "identifier": ["province", "district", "date", "year", "month", "day", "is_monsoon_season"],
    }


def write_processed_dataset(
    table: pd.DataFrame,
    schema: dict[str, list[str]],
    *,
    output_path: Path | None = None,
    schema_path: Path | None = None,
) -> tuple[Path, Path]:
    """Write the processed table and feature schema."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    output_path = output_path or PROCESSED_DATA_DIR / "district_day_modeling_table.parquet"
    schema_path = schema_path or PROCESSED_DATA_DIR / "feature_schema.json"

    table.to_parquet(output_path, index=False)
    with schema_path.open("w", encoding="utf-8") as file:
        json.dump(schema, file, indent=2)

    return output_path, schema_path


def load_processed_dataset(
    path: Path | None = None,
    schema_path: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Load the processed modeling table and feature schema."""
    dataset_path = path or PROCESSED_DATA_DIR / "district_day_modeling_table.parquet"
    schema_file = schema_path or PROCESSED_DATA_DIR / "feature_schema.json"
    table = pd.read_parquet(dataset_path)
    table["date"] = pd.to_datetime(table["date"])
    with schema_file.open(encoding="utf-8") as file:
        schema = json.load(file)
    return table, schema
