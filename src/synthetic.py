"""Synthetic daily KPIs with injected anomalies, used ONLY to measure detector accuracy.

Real Olist data has no labels, so we cannot compute precision/recall on it. Here we
simulate data that looks like Olist (trend, weekly cycle, yearly cycle, count noise),
inject anomalies whose dates we know, and keep the answer key in `truth`.

Anomalies are injected into the *drivers* (order volume, cancel probability, basket
value, ...) rather than painted onto one column, so related metrics move together the
way they would in a real incident (an order drop also lowers revenue and new customers).

Run:  python -m src.synthetic
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR
from src.kpis import add_ratios

WEEKDAY_FACTOR = np.array([1.12, 1.10, 1.05, 1.02, 0.98, 0.83, 0.90])  # Mon..Sun, Olist-like

# Anomaly type -> metrics that it materially changes (the answer key)
ANOMALY_TYPES = {
    "order_spike":     ["orders", "revenue", "new_customers"],
    "order_drop":      ["orders", "revenue", "new_customers"],
    "cancel_spike":    ["cancel_rate"],
    "late_run":        ["late_delivery_rate"],
    "late_and_review": ["late_delivery_rate", "avg_review_score"],
    "review_drop":     ["avg_review_score"],
    "aov_shift":       ["avg_order_value", "revenue"],
}


@dataclass
class SyntheticData:
    daily: pd.DataFrame   # same columns as src.kpis.daily_kpis()
    events: pd.DataFrame  # one row per injected anomaly event
    truth: pd.DataFrame   # one row per (day, metric) that is truly anomalous


def _plan_events(n_days: int, rng: np.random.Generator, n_events: int, warmup: int, min_gap: int):
    """Pick event start days with a minimum gap, and an anomaly type for each."""
    types = list(ANOMALY_TYPES)
    starts, day = [], warmup
    while len(starts) < n_events:
        day += min_gap + int(rng.integers(0, min_gap))
        if day >= n_days - 6:
            break
        starts.append(day)
    kinds = [types[i % len(types)] for i in range(len(starts))]
    rng.shuffle(kinds)
    return list(zip(starts, kinds))


def generate(n_days: int = 600, seed: int = 7, n_events: int = 36,
             start: str = "2021-01-01", warmup: int = 42, min_gap: int = 10) -> SyntheticData:
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, periods=n_days, freq="D")
    t = np.arange(n_days)

    # ---- normal behaviour (drivers)
    level = 140 + 160 * t / n_days                                # growth trend
    yearly = 1 + 0.08 * np.sin(2 * np.pi * (t + 60) / 365.25)
    expected_orders = level * WEEKDAY_FACTOR[days.day_of_week] * yearly
    p_cancel = np.full(n_days, 0.012)
    p_late = 0.075 + 0.02 * np.sin(2 * np.pi * t / 365.25)        # seasonal delivery pressure
    aov_mult = np.ones(n_days)
    review_shift = np.zeros(n_days)

    # ---- inject anomalies into the drivers
    events, truth = [], []
    for d0, kind in _plan_events(n_days, rng, n_events, warmup, min_gap):
        length = int(rng.integers(3, 6)) if kind in ("late_run", "late_and_review") else 1
        span = slice(d0, d0 + length)
        if kind == "order_spike":
            mag = rng.uniform(1.6, 3.0); expected_orders[span] *= mag
        elif kind == "order_drop":
            mag = rng.uniform(0.35, 0.65); expected_orders[span] *= mag
        elif kind == "cancel_spike":
            mag = rng.uniform(0.05, 0.10); p_cancel[span] = mag
        elif kind in ("late_run", "late_and_review"):
            mag = rng.uniform(0.20, 0.35); p_late[span] = mag
            if kind == "late_and_review":
                review_shift[span] = -rng.uniform(0.4, 0.8)
        elif kind == "review_drop":
            mag = -rng.uniform(0.4, 0.9); review_shift[span] = mag
        elif kind == "aov_shift":
            mag = rng.choice([rng.uniform(1.5, 1.9), rng.uniform(0.5, 0.65)]); aov_mult[span] = mag
        events.append({"start": days[d0], "end": days[d0 + length - 1], "type": kind,
                       "magnitude": round(float(mag), 3), "days": length})
        for k in range(d0, d0 + length):
            truth += [{"day": days[k], "metric": m, "type": kind} for m in ANOMALY_TYPES[kind]]

    # ---- simulate counts from the drivers (gamma-Poisson = overdispersed, like real orders)
    lam = expected_orders * rng.gamma(shape=60, scale=1 / 60, size=n_days)
    orders = rng.poisson(lam)
    canceled = rng.binomial(orders, p_cancel)
    paid = orders - canceled
    new_customers = rng.binomial(orders, 0.97)
    delivered = rng.binomial(paid, 0.97)
    # real late-delivery rates swing a lot day to day (carrier batches), so add day-level noise
    late = rng.binomial(delivered, np.clip(p_late * rng.gamma(shape=3, scale=1 / 3, size=n_days), 0, 1))

    # revenue = sum of per-order basket values (lognormal, mean ~137 like Olist; sigma set so
    # day-to-day AOV noise matches the real data, ~13% of the baseline)
    sigma = 1.15
    mu = np.log(137) - sigma ** 2 / 2
    revenue = np.array([rng.lognormal(mu, sigma, n).sum() if n else 0.0 for n in paid]) * aov_mult

    # daily mean review: base 4.1, per-review sd ~1.3, ~85% of delivered orders leave one
    n_reviews = np.maximum((delivered * 0.85).astype(int), 1)
    review = np.clip(4.1 + review_shift + rng.normal(0, 1.3 / np.sqrt(n_reviews)), 1, 5)

    daily = pd.DataFrame({
        "day": days, "orders": orders, "canceled_orders": canceled,
        "revenue": revenue.round(2), "freight": (revenue * 0.16).round(2),
        "new_customers": new_customers, "avg_review_score": review.round(3),
        "delivered_orders": delivered, "late_deliveries": late,
        "avg_delivery_days": rng.normal(12, 1.2, n_days).round(2),
    })
    return SyntheticData(add_ratios(daily), pd.DataFrame(events), pd.DataFrame(truth))


if __name__ == "__main__":
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    data = generate()
    data.daily.to_csv(PROCESSED_DIR / "synthetic_daily_kpis.csv", index=False)
    data.truth.to_csv(PROCESSED_DIR / "synthetic_truth.csv", index=False)
    data.events.to_csv(PROCESSED_DIR / "synthetic_events.csv", index=False)
    print(data.events.to_string(index=False))
    print(f"\n{len(data.events)} events, {data.truth['day'].nunique()} anomalous days, "
          f"{len(data.truth)} anomalous (day, metric) pairs")
