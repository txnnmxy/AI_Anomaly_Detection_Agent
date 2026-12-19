"""Bring-your-own-data: column guessing, messy formats, aggregation and error messages."""
import numpy as np
import pandas as pd
import pytest

from src import upload
from src.explain import explain_all


def store_csv(n=120, spike_at=None, dayfirst=False):
    rng = np.random.default_rng(3)
    days = pd.date_range("2025-01-06", periods=n, freq="D")
    weekly = np.array([1.1, 1.05, 1.0, 1.0, 0.95, 0.75, 0.8])
    orders = (200 * weekly[days.day_of_week] * rng.normal(1, 0.04, n)).round()
    if spike_at is not None:
        orders[spike_at] *= 3
    fmt = "%d/%m/%Y" if dayfirst else "%Y-%m-%d"
    return pd.DataFrame({"Order Date": days.strftime(fmt), "Total Sales": [f"{v * 140:,.0f}" for v in orders],
                         "Orders": orders, "Refunds": rng.poisson(5, n)})


def test_guesses_date_types_and_bad_direction():
    df = store_csv()
    assert upload.guess_date_column(df) == "Order Date"
    specs = upload.default_specs(df, "Order Date").set_index("column")
    assert specs.loc["Total Sales", "kpi_type"] == "Revenue"      # synonym match, with "1,234" strings
    assert specs.loc["Orders", "kpi_type"] == "Orders"
    assert specs.loc["Refunds", "kpi_type"] == "Other metric"
    assert specs.loc["Refunds", "bad_when"] == "up"               # refunds rising is bad
    assert specs.loc["Orders", "bad_when"] == "down"


def test_day_first_dates_are_read():
    df = store_csv(dayfirst=True)                                 # 31/01/2025 style
    daily, *_ = upload.prepare(df, "Order Date", upload.default_specs(df, "Order Date"))
    assert daily["day"].min() == pd.Timestamp("2025-01-06") and len(daily) == 120


def test_month_first_dates_are_read():
    df = store_csv()
    df["Order Date"] = pd.to_datetime(df["Order Date"]).dt.strftime("%m/%d/%Y")   # US style
    daily, *_ = upload.prepare(df, "Order Date", upload.default_specs(df, "Order Date"))
    assert daily["day"].min() == pd.Timestamp("2025-01-06") and len(daily) == 120


def test_several_rows_per_day_are_combined():
    df = store_csv()
    doubled = pd.concat([df, df], ignore_index=True)              # e.g. two stores or order-level rows
    daily, _, _, notes = upload.prepare(doubled, "Order Date", upload.default_specs(df, "Order Date"))
    assert len(daily) == 120
    assert daily["orders"].iloc[0] == 2 * df["Orders"].iloc[0]    # counts summed
    assert any("combined" in n for n in notes)


def test_only_real_date_columns_are_offered():
    df = store_csv()
    assert upload.date_columns(df) == ["Order Date"]      # not 'Total Sales' ("28,000") or numbers


def test_choosing_a_non_date_column_gives_a_clear_error():
    df = store_csv()
    with pytest.raises(ValueError, match="doesn't look like a date column"):
        upload.prepare(df, "Total Sales", upload.default_specs(df, "Order Date"))


def test_too_little_data_gives_a_clear_error():
    df = store_csv(n=30)
    with pytest.raises(ValueError, match="at least 60 days"):
        upload.prepare(df, "Order Date", upload.default_specs(df, "Order Date"))


def test_duplicate_kpi_type_is_rejected():
    df = store_csv()
    specs = upload.default_specs(df, "Order Date")
    specs.loc[specs["column"] == "Refunds", "kpi_type"] = "Orders"
    with pytest.raises(ValueError, match="once"):
        upload.prepare(df, "Order Date", specs)


def test_spike_in_uploaded_data_is_found_and_explained():
    df = store_csv(spike_at=100)
    daily, labels, directions, _ = upload.prepare(df, "Order Date", upload.default_specs(df, "Order Date"))
    anomalies = upload.analyse(daily, directions)
    spike_day = daily.loc[100, "day"]
    assert ((anomalies["day"] == spike_day) & (anomalies["metric"] == "orders")).any()
    insights = explain_all(anomalies, labels=labels, use_calendar=False, currency="$")
    top = next(i for i in insights if i["day"] == spike_day.strftime("%Y-%m-%d"))
    assert top["headline"].startswith("Orders spiked") and top["calendar"] is None
    assert any("$" in c["text"] for c in top["what_changed"] if c["metric"] == "revenue")
