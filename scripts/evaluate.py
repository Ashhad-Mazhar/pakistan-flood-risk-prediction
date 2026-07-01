"""Print saved flood-risk model evaluation artifacts."""

from __future__ import annotations

import pandas as pd

from flood_risk.utils import TABLES_DIR


def main() -> None:
    for filename in [
        "model_occurrence_metrics.csv",
        "model_severity_metrics.csv",
        "model_risk_tier_summary.csv",
    ]:
        path = TABLES_DIR / filename
        print(f"\n# {filename}")
        print(pd.read_csv(path).to_string(index=False))


if __name__ == "__main__":
    main()
