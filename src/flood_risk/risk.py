"""Operational risk-tier rules for model outputs."""

from __future__ import annotations


def assign_risk_tier(
    flood_probability: float,
    predicted_area_km2: float,
    *,
    watch_probability: float = 0.25,
    warning_probability: float = 0.50,
    severe_probability: float = 0.70,
    warning_area_km2: float = 25.0,
    severe_area_km2: float = 100.0,
) -> str:
    """Convert flood probability and predicted area into an action tier."""
    if flood_probability >= severe_probability and predicted_area_km2 >= severe_area_km2:
        return "severe"
    if flood_probability >= warning_probability or predicted_area_km2 >= warning_area_km2:
        return "warning"
    if flood_probability >= watch_probability:
        return "watch"
    return "low"
