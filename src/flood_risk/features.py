"""Feature engineering helpers for flood-risk modeling."""

from __future__ import annotations

from datetime import date
from math import cos, pi, sin


def day_of_year_features(value: date) -> dict[str, float | int]:
    """Return cyclic calendar features for a date."""
    day_of_year = value.timetuple().tm_yday
    angle = 2 * pi * day_of_year / 365.25
    return {
        "day_of_year": day_of_year,
        "day_of_year_sin": sin(angle),
        "day_of_year_cos": cos(angle),
    }


def log1p_target(value: float) -> float:
    """Apply the project severity-target transform."""
    from math import log1p

    return log1p(value)
