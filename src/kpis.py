"""Phase 2: run the SQL KPI queries and derive ratio metrics in pandas.

Run:  python -m src.kpis
"""
import sqlite3

import pandas as pd

from src.config import ANALYSIS_END, ANALYSIS_START, DB_PATH, PROCESSED_DIR, SQL_DIR

# Metrics the detectors monitor, with the direction that is bad for the business.
METRICS = {
    "orders": "down",
    "revenue": "down",
    "avg_order_value": "both",
    "cancel_rate": "up",
    "new_customers": "down",
    "avg_review_score": "down",
    "late_delivery_rate": "up",
}


def run_sql(file_name: str, start: str = ANALYSIS_START, end: str = ANALYSIS_END) -> pd.DataFrame:
    query = (SQL_DIR / file_name).read_text(encoding="utf-8")
    with sqlite3.connect(DB_PATH) as con:
        return pd.read_sql_query(query, con, params={"start_date": start, "end_date": end})


def add_ratios(daily: pd.DataFrame) -> pd.DataFrame:
    """Ratios are computed from the SQL counts; zero denominators give NaN, not errors."""
    d = daily.copy()
    paid_orders = (d["orders"] - d["canceled_orders"]).where(lambda s: s > 0)
    d["avg_order_value"] = (d["revenue"] / paid_orders).round(2)
    d["cancel_rate"] = (d["canceled_orders"] / d["orders"].where(d["orders"] > 0) * 100).round(2)
    d["late_delivery_rate"] = (
        d["late_deliveries"] / d["delivered_orders"].where(d["delivered_orders"] > 0) * 100
    ).round(2)
    return d


def daily_kpis(start: str = ANALYSIS_START, end: str = ANALYSIS_END) -> pd.DataFrame:
    d = run_sql("daily_kpis.sql", start, end)
    d["day"] = pd.to_datetime(d["day"])
    # Make sure every calendar day exists, so a day with no orders shows up as 0, not a gap
    full = pd.date_range(start, end, freq="D")
    d = d.set_index("day").reindex(full).rename_axis("day").reset_index()
    count_cols = ["orders", "canceled_orders", "new_customers", "delivered_orders", "late_deliveries"]
    d[count_cols] = d[count_cols].fillna(0).astype(int)
    d[["revenue", "freight"]] = d[["revenue", "freight"]].fillna(0.0)
    return add_ratios(d)


def summary(d: pd.DataFrame) -> dict:
    paid = d["orders"].sum() - d["canceled_orders"].sum()
    return {
        "days": len(d),
        "total_orders": int(d["orders"].sum()),
        "total_revenue": round(float(d["revenue"].sum()), 2),
        "avg_order_value": round(float(d["revenue"].sum() / paid), 2),
        "cancel_rate_pct": round(float(d["canceled_orders"].sum() / d["orders"].sum() * 100), 2),
        "late_delivery_rate_pct": round(float(d["late_deliveries"].sum() / d["delivered_orders"].sum() * 100), 2),
    }


if __name__ == "__main__":
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    kpis = daily_kpis()
    kpis.to_csv(PROCESSED_DIR / "daily_kpis.csv", index=False)
    run_sql("daily_category_revenue.sql").to_csv(PROCESSED_DIR / "daily_category_revenue.csv", index=False)
    print(kpis.head(10).to_string(index=False))
    print("\nSummary:", summary(kpis))
