"""Run the whole thing end to end and save outputs for the dashboard.

  python -m src.pipeline            # uses data/olist.db if present, else the saved CSVs
  python -m src.pipeline --rebuild  # rebuild the SQLite DB from data/raw first

Outputs (data/processed/): daily_kpis.csv, daily_category_revenue.csv,
anomalies.csv, insights.json, kpi_summary.json
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from src.config import DB_PATH, PROCESSED_DIR
from src.detection import run_all
from src.explain import explain_all
from src.kpis import METRICS, daily_kpis, run_sql, summary


def load_inputs(rebuild: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    if rebuild:
        from src.load_data import build_database
        build_database()
    if DB_PATH.exists():
        daily = daily_kpis()
        cat = run_sql("daily_category_revenue.sql")
        daily.to_csv(PROCESSED_DIR / "daily_kpis.csv", index=False)
        cat.to_csv(PROCESSED_DIR / "daily_category_revenue.csv", index=False)
    else:
        print("data/olist.db not found - using saved CSVs in data/processed/")
        daily = pd.read_csv(PROCESSED_DIR / "daily_kpis.csv")
        cat = pd.read_csv(PROCESSED_DIR / "daily_category_revenue.csv")
    daily["day"] = pd.to_datetime(daily["day"])
    cat["day"] = pd.to_datetime(cat["day"])
    return daily, cat


def run(rebuild: bool = False) -> tuple[pd.DataFrame, list[dict]]:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    daily, cat = load_inputs(rebuild)
    anomalies = run_all(daily, METRICS)
    insights = explain_all(anomalies, cat)

    anomalies.to_csv(PROCESSED_DIR / "anomalies.csv", index=False)
    (PROCESSED_DIR / "insights.json").write_text(json.dumps(insights, indent=2, default=str), encoding="utf-8")
    (PROCESSED_DIR / "kpi_summary.json").write_text(json.dumps(summary(daily), indent=2), encoding="utf-8")
    return anomalies, insights


if __name__ == "__main__":
    anomalies, insights = run(rebuild="--rebuild" in sys.argv)
    print(anomalies.groupby("method").size().to_string())
    print(f"\n{len(insights)} anomalous days explained. Top 8:")
    for i in insights[:8]:
        print(f"  {i['day']} [{i['severity']:<8}] {i['headline']}"
              + (f"  | {i['calendar']}" if i["calendar"] else ""))
