"""Configuration loading for the flood-risk project."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from flood_risk.utils import project_path


DEFAULT_CONFIG_PATH = project_path("configs", "baseline.yaml")


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load a YAML project configuration."""
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = project_path(str(config_path))
    with config_path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)
