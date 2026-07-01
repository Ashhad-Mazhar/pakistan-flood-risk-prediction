from flood_risk.risk import assign_risk_tier


def test_assign_risk_tier_low() -> None:
    assert assign_risk_tier(0.10, 0.0) == "low"


def test_assign_risk_tier_watch() -> None:
    assert assign_risk_tier(0.30, 0.0) == "watch"


def test_assign_risk_tier_warning_by_probability() -> None:
    assert assign_risk_tier(0.55, 5.0) == "warning"


def test_assign_risk_tier_warning_by_area() -> None:
    assert assign_risk_tier(0.10, 30.0) == "warning"


def test_assign_risk_tier_severe() -> None:
    assert assign_risk_tier(0.75, 120.0) == "severe"
