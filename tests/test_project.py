"""Core checks: KPI maths, detector behaviour and explanation honesty. Run: pytest -q"""
import numpy as np
import pandas as pd
import pytest

from src.detection import detect_seasonal, robust_scores
from src.explain import DISCLAIMER, explain_day
from src.kpis import METRICS, add_ratios
from src.synthetic import generate


# ---------------------------------------------------------------- KPIs
def test_ratios_handle_zero_denominators():
    d = pd.DataFrame({"orders": [0, 10], "canceled_orders": [0, 2], "revenue": [0.0, 800.0],
                      "delivered_orders": [0, 4], "late_deliveries": [0, 1]})
    out = add_ratios(d)
    assert out.loc[0, ["avg_order_value", "cancel_rate", "late_delivery_rate"]].isna().all()
    assert out.loc[1, "avg_order_value"] == 100.0       # 800 / (10 - 2) paid orders
    assert out.loc[1, "cancel_rate"] == 20.0
    assert out.loc[1, "late_delivery_rate"] == 25.0


# ---------------------------------------------------------------- detection
def weekly_series(n=140, spike_at=None, spike=3.0, seed=0):
    rng = np.random.default_rng(seed)
    pattern = np.array([120, 115, 110, 105, 100, 70, 80], dtype=float)  # strong weekly cycle
    values = pattern[np.arange(n) % 7] * (1 + rng.normal(0, 0.04, n))
    if spike_at is not None:
        values[spike_at] *= spike
    days = pd.date_range("2022-01-03", periods=n, freq="D")
    return pd.DataFrame({"day": days, "orders": values})


def test_weekly_pattern_alone_is_not_flagged():
    df = weekly_series()
    flags = detect_seasonal(df, {"orders": "down"})
    assert flags.empty, "a regular weekend dip must not be an anomaly"


def test_injected_spike_is_flagged_with_correct_details():
    df = weekly_series(spike_at=100)
    flags = detect_seasonal(df, {"orders": "down"})
    assert list(flags["day"]) == [df.loc[100, "day"]]
    row = flags.iloc[0]
    assert row["direction"] == "up" and row["score"] > 3.5
    assert not row["harmful"]          # more orders is not bad for the business


def test_detector_uses_only_past_data():
    df = weekly_series(spike_at=100)
    before = robust_scores(df["orders"].iloc[:100], "orders")["score"]
    full = robust_scores(df["orders"], "orders")["score"].iloc[:100]
    pd.testing.assert_series_equal(before, full)      # future spike cannot change past scores


def test_synthetic_truth_matches_injected_events():
    data = generate(seed=1)
    assert len(data.events) > 20
    assert set(data.truth["metric"]) <= set(METRICS)
    assert data.truth["day"].isin(data.daily["day"]).all()


# ---------------------------------------------------------------- explanations
@pytest.fixture
def black_friday_flags():
    day = pd.Timestamp("2017-11-24")
    return day, pd.DataFrame([
        {"day": day, "metric": "orders", "method": "seasonal", "actual": 1176, "baseline": 154,
         "score": 34.9, "deviation_pct": 663.6, "direction": "up", "severity": "Critical", "harmful": False},
        {"day": day, "metric": "revenue", "method": "seasonal", "actual": 152653.74, "baseline": 21610.8,
         "score": 26.4, "deviation_pct": 606.4, "direction": "up", "severity": "Critical", "harmful": False},
    ])


def test_explanation_numbers_and_calendar(black_friday_flags):
    day, flags = black_friday_flags
    ins = explain_day(day, flags)
    assert ins["headline"].startswith("Orders spiked 664%")
    assert "1,176" in ins["what_changed"][0]["text"] and "154" in ins["what_changed"][0]["text"]
    assert ins["calendar"] == "Coincides with Black Friday."
    assert any("volume-driven" in o for o in ins["observations"])


def test_explanation_never_claims_a_cause(black_friday_flags):
    day, flags = black_friday_flags
    ins = explain_day(day, flags)
    assert ins["disclaimer"] == DISCLAIMER and "not confirmed" in DISCLAIMER
    text = " ".join([ins["headline"], *ins["observations"], *(c["text"] for c in ins["what_changed"])]).lower()
    for word in ("because", "caused by", "due to"):
        assert word not in text


def test_rates_are_described_in_points_not_percent():
    day = pd.Timestamp("2018-07-12")
    flags = pd.DataFrame([{"day": day, "metric": "cancel_rate", "method": "seasonal", "actual": 4.84,
                           "baseline": 0.205, "score": 7.7, "deviation_pct": 2261.0, "direction": "up",
                           "severity": "Medium", "harmful": True}])
    ins = explain_day(day, flags)
    assert ins["headline"] == "Cancellation rate rose to 4.8% (typical 0.2%)"
    assert "+4.6 pts" in ins["what_changed"][0]["text"]
