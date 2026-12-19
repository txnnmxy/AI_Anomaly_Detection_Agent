"""Bring-your-own-data: turn any CSV of daily metrics into the format the detectors use.

The user maps a date column and the metric columns to monitor. Known KPI types
(orders, revenue, ...) get the tuned scale floors and investigation hints; any other
numeric column is monitored as a generic metric.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.detection import chronological_train_mask, detect_isolation_forest, detect_seasonal
from src.explain import LABELS
from src.synthetic import generate

OTHER = "other"
KPI_TYPES = {**{k: v for k, v in LABELS.items()}, OTHER: "Other metric"}
AVERAGED = {"avg_order_value", "cancel_rate", "avg_review_score", "late_delivery_rate"}  # mean, not sum, per day
DEFAULT_BAD = {"orders": "down", "revenue": "down", "avg_order_value": "both", "cancel_rate": "up",
               "new_customers": "down", "avg_review_score": "down", "late_delivery_rate": "up"}
MIN_DAYS = 60          # 4 weeks for the weekday baseline + 3 weeks for the noise scale + a little to test
MIN_DAYS_FOREST = 90   # Isolation Forest trains on the first 60% of days

SYNONYMS = {
    "orders": ["orders", "order_count", "num_orders", "n_orders", "transactions", "purchases", "sales_count"],
    "revenue": ["revenue", "sales", "gmv", "total_sales", "net_sales", "gross_sales", "turnover", "income"],
    "avg_order_value": ["aov", "avg_order_value", "average_order_value", "basket_size", "avg_basket"],
    "cancel_rate": ["cancel_rate", "cancellation_rate", "cancel_pct", "cancellation_pct"],
    "new_customers": ["new_customers", "new_users", "signups", "sign_ups", "new_buyers", "first_time_customers"],
    "avg_review_score": ["avg_review_score", "review_score", "rating", "avg_rating", "average_rating", "csat"],
    "late_delivery_rate": ["late_delivery_rate", "late_rate", "late_pct", "late_deliveries_pct"],
}
BAD_WHEN_UP_WORDS = ("cancel", "refund", "return", "late", "churn", "complaint", "ticket", "error", "bounce",
                     "cost", "fail", "chargeback", "fraud", "delay", "defect")


def norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def guess_date_column(df: pd.DataFrame) -> str | None:
    named = [c for c in df.columns if re.search(r"date|day|time|period|dt", norm(c))]
    for c in named + [c for c in df.columns if c not in named]:
        if pd.api.types.is_numeric_dtype(df[c]):
            continue
        parsed = parse_dates(df[c])
        if parsed.notna().mean() >= 0.9:
            return c
    return None


def date_columns(df: pd.DataFrame, min_share: float = 0.5) -> list[str]:
    """Columns that mostly contain dates, best guess first. Numeric columns never count:
    plain numbers like 20250131 or 45000 parse as dates far too easily."""
    found = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])
             and parse_dates(df[c]).notna().mean() >= min_share]
    guess = guess_date_column(df)
    return sorted(found, key=lambda c: c != guess)


def parse_dates(s: pd.Series) -> pd.Series:
    """Parse dates with ONE day/month order for the whole column.

    Parsing each value on its own would read 06/01 as June 1st but 13/01 as January 13th.
    For dd/mm vs mm/dd styles, the order is decided from values above 12; if the column is
    fully ambiguous, day-first (the international convention) is used.
    """
    text = s.astype(str).str.strip()
    parts = text.str.extract(r"^(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{2,4})")
    if parts.notna().all(axis=1).mean() > 0.5:
        first, second = parts[0].astype(float), parts[1].astype(float)
        dayfirst = bool((first > 12).any()) or not bool((second > 12).any())
        return pd.to_datetime(text, errors="coerce", dayfirst=dayfirst, format="mixed")
    return pd.to_datetime(text, errors="coerce", format="mixed")


def numeric_columns(df: pd.DataFrame, exclude: str | None = None) -> list[str]:
    out = []
    for c in df.columns:
        if c == exclude:
            continue
        values = pd.to_numeric(df[c].astype(str).str.replace(r"[,\s%$€£₹R]", "", regex=True), errors="coerce")
        if values.notna().mean() >= 0.8 and values.nunique() > 2:
            out.append(c)
    return out


def guess_type(column: str) -> str:
    n = norm(column)
    for key, words in SYNONYMS.items():
        if n in words:
            return key
    return OTHER


def guess_bad_when(column: str, kpi_type: str) -> str:
    if kpi_type in DEFAULT_BAD:
        return DEFAULT_BAD[kpi_type]
    return "up" if any(w in norm(column) for w in BAD_WHEN_UP_WORDS) else "down"


def default_specs(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
    """One editable row per numeric column, pre-filled with best guesses."""
    rows = []
    for c in numeric_columns(df, exclude=date_col):
        t = guess_type(c)
        rows.append({"monitor": True, "column": c, "name": str(c).replace("_", " ").strip().capitalize(),
                     "kpi_type": KPI_TYPES[t], "bad_when": guess_bad_when(c, t)})
    return pd.DataFrame(rows, columns=["monitor", "column", "name", "kpi_type", "bad_when"])


def prepare(df: pd.DataFrame, date_col: str, specs: pd.DataFrame, missing_as_zero: bool = False):
    """Return (daily frame with `day` + one column per metric key, labels, directions, notes).
    Raises ValueError with a readable message when the data can't be used."""
    notes = []
    chosen = specs[specs["monitor"]]
    if chosen.empty:
        raise ValueError("Pick at least one metric to monitor.")
    type_by_label = {v: k for k, v in KPI_TYPES.items()}
    keys, labels, directions, used = {}, {}, {}, set()
    for row in chosen.itertuples():
        t = type_by_label.get(row.kpi_type, OTHER)
        if t != OTHER:
            if t in used:
                raise ValueError(f"Two columns are set as '{row.kpi_type}'. Each KPI type can be used once.")
            key = t
        else:
            key = "m_" + (norm(row.column) or "metric")
            while key in used:
                key += "_"
        used.add(key)
        keys[row.column] = key
        labels[key] = str(row.name).strip() or str(row.column)
        directions[key] = row.bad_when

    days = parse_dates(df[date_col])
    bad_dates = days.isna().sum()
    if days.notna().mean() < 0.5:
        raise ValueError(f"'{date_col}' doesn't look like a date column. Choose the column that holds dates "
                         f"(e.g. 2025-01-31 or 31/01/2025).")
    if bad_dates:
        notes.append(f"Skipped {bad_dates:,} rows with an unreadable date.")
    data = pd.DataFrame({"day": days.dt.normalize()})
    for col, key in keys.items():
        data[key] = pd.to_numeric(df[col].astype(str).str.replace(r"[,\s%$€£₹R]", "", regex=True), errors="coerce")
    data = data.dropna(subset=["day"])

    if data["day"].duplicated().any():
        agg = {k: ("mean" if k in AVERAGED else "sum") for k in keys.values()}
        data = data.groupby("day", as_index=False).agg(agg)
        notes.append("Found several rows per day and combined them (counts and amounts summed, rates averaged).")

    full = pd.date_range(data["day"].min(), data["day"].max(), freq="D")
    data = data.set_index("day").reindex(full).rename_axis("day").reset_index()
    gaps = int(data[list(keys.values())].isna().all(axis=1).sum())
    if gaps:
        if missing_as_zero:
            data[list(keys.values())] = data[list(keys.values())].fillna(0)
            notes.append(f"{gaps} missing day(s) treated as zero.")
        else:
            notes.append(f"{gaps} missing day(s) left as gaps (not flagged).")
    if len(data) < MIN_DAYS:
        raise ValueError(f"Need at least {MIN_DAYS} days of data to learn what's normal; this file covers {len(data)}.")
    return data, labels, directions, notes


def analyse(daily: pd.DataFrame, directions: dict, threshold: float = 3.5, use_forest: bool = True) -> pd.DataFrame:
    parts = [detect_seasonal(daily, directions, threshold=threshold)]
    if use_forest and len(directions) >= 2 and len(daily) >= MIN_DAYS_FOREST:
        parts.append(detect_isolation_forest(daily, directions, chronological_train_mask(daily)))
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame(columns=["day", "metric", "method", "actual", "baseline", "score", "deviation_pct",
                                     "direction", "severity", "harmful"])
    return pd.concat(parts, ignore_index=True).sort_values(["day", "metric", "method"]).reset_index(drop=True)


def sample_csv(seed: int = 11, days: int = 240) -> pd.DataFrame:
    """A realistic example file: daily store metrics with a few problems hidden in it."""
    d = generate(n_days=days, seed=seed, n_events=10, start="2025-01-01").daily
    rng = np.random.default_rng(seed)
    tickets = rng.poisson(18 + d["orders"].to_numpy() * 0.04)
    tickets[days - 20] *= 4  # a support-ticket spike, a metric the KPI list doesn't know about
    return pd.DataFrame({
        "date": d["day"].dt.strftime("%Y-%m-%d"),
        "orders": d["orders"],
        "revenue": d["revenue"].round(2),
        "cancellation_rate": d["cancel_rate"],
        "new_customers": d["new_customers"],
        "avg_rating": d["avg_review_score"],
        "late_delivery_rate": np.minimum(d["late_delivery_rate"], 45.0).round(2),
        "support_tickets": tickets,
    })
