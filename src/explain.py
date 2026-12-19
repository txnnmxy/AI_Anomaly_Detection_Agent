"""Phase 5: rule-based explanations for each anomalous day.

Design rule: the explanation only states what the data shows (what changed, by how
much, what else moved, which categories drove it, what calendar event it coincides
with). Causes are offered as *possible areas to investigate*, never as confirmed facts.
No LLM is used, so every sentence can be traced back to a number.
"""
from __future__ import annotations

import pandas as pd

from src.detection import seasonal_baseline

LABELS = {
    "orders": "Orders",
    "revenue": "Revenue",
    "avg_order_value": "Average order value",
    "cancel_rate": "Cancellation rate",
    "new_customers": "New customers",
    "avg_review_score": "Average review score",
    "late_delivery_rate": "Late delivery rate",
}
UNITS = {"revenue": "R$", "avg_order_value": "R$", "cancel_rate": "%", "late_delivery_rate": "%",
         "avg_review_score": " stars"}

# Known Brazilian retail calendar events and public incidents in the Olist period.
CALENDAR = {
    "2017-02-28": "Carnival", "2018-02-13": "Carnival",
    "2017-05-14": "Mother's Day (Brazil)", "2018-05-13": "Mother's Day (Brazil)",
    "2017-06-12": "Dia dos Namorados (Brazilian Valentine's Day)",
    "2018-06-12": "Dia dos Namorados (Brazilian Valentine's Day)",
    "2017-11-24": "Black Friday", "2017-12-25": "Christmas", "2018-01-01": "New Year's Day",
}
CALENDAR_RANGES = [
    ("2017-11-24", "2017-11-28", "Black Friday weekend / Cyber Monday period"),
    ("2017-12-15", "2017-12-24", "pre-Christmas shopping period"),
    ("2018-05-21", "2018-05-31", "Brazil truckers' strike (nationwide road freight stoppage)"),
]
RATE_METRICS = {"cancel_rate", "late_delivery_rate", "avg_review_score"}  # describe in points, not %
# When several metrics move together, lead the headline with the most business-relevant one
PRIORITY = ["orders", "revenue", "cancel_rate", "late_delivery_rate", "avg_order_value",
            "avg_review_score", "new_customers"]

# What to check, by metric and direction. Wording stays tentative on purpose.
INVESTIGATE = {
    ("orders", "down"): ["checkout or payment errors", "site or app outage", "paused marketing campaigns",
                         "stock-outs in top categories", "external disruption (logistics, holidays)"],
    ("orders", "up"): ["promotions or campaigns", "seasonal demand", "fulfilment capacity for the extra volume",
                       "bot or duplicate orders"],
    ("revenue", "down"): ["lower order volume", "smaller baskets or heavier discounting", "category mix shift"],
    ("revenue", "up"): ["higher order volume", "high-value orders", "promotions"],
    ("avg_order_value", "up"): ["a few very large orders", "shift toward high-price categories",
                                "pricing errors"],
    ("avg_order_value", "down"): ["discounting or vouchers", "shift toward low-price categories",
                                  "pricing errors"],
    ("cancel_rate", "up"): ["payment declines", "stock availability at sellers", "seller-side cancellations",
                            "fraud or risk rules blocking orders"],
    ("late_delivery_rate", "up"): ["carrier capacity", "regional disruption", "seller dispatch delays",
                                   "unrealistic delivery-date estimates"],
    ("avg_review_score", "down"): ["late deliveries for these orders", "product quality in specific categories",
                                   "wrong or damaged items"],
    ("new_customers", "down"): ["acquisition channels (ads, SEO, marketplaces)", "sign-up or first-checkout issues"],
    ("new_customers", "up"): ["new campaigns or channels", "seasonal demand"],
}
COHORT_METRICS = {"late_delivery_rate", "avg_review_score"}
DISCLAIMER = "Possible areas to investigate (not confirmed). The data shows when and how much, not why."


def fmt(metric: str, value: float, currency: str = "R$") -> str:
    if pd.isna(value):
        return "n/a"
    unit = UNITS.get(metric, "")
    if unit == "R$":
        sym = f"{currency} " if len(currency) > 1 else currency
        return f"{sym}{value:,.0f}" if abs(value) >= 1000 else f"{sym}{value:,.2f}"
    if metric == "avg_review_score":
        return f"{value:.2f}{unit}"
    if unit == "%":
        return f"{value:.1f}%"
    return f"{value:,.0f}" if abs(value) >= 100 or float(value).is_integer() else f"{value:,.2f}"


def change_text(metric: str, actual: float, baseline: float, pct: float) -> str:
    """'+35%' for level metrics; '+4.6 pts' for rates (a % change of a near-zero rate misleads)."""
    if metric in RATE_METRICS:
        diff = actual - baseline
        unit = " stars" if metric == "avg_review_score" else " pts"
        return f"{diff:+.2f}{unit}" if metric == "avg_review_score" else f"{diff:+.1f}{unit}"
    return f"{pct:+.0f}%" if pd.notna(pct) else "n/a"


def headline_for(c: dict) -> str:
    label, m = c["label"], c["metric"]
    if m in RATE_METRICS:
        verb = "rose" if c["direction"] == "up" else "fell"
        return f"{label} {verb} to {fmt(m, c['actual'])} (typical {fmt(m, c['baseline'])})"
    verb = "spiked" if c["direction"] == "up" else "dropped"
    return f"{label} {verb} {abs(c['deviation_pct']):.0f}%" if pd.notna(c["deviation_pct"]) \
        else f"Unusual {label.lower()}"


def calendar_note(day: pd.Timestamp) -> str | None:
    key = day.strftime("%Y-%m-%d")
    if key in CALENDAR:
        return f"Coincides with {CALENDAR[key]}."
    for start, end, label in CALENDAR_RANGES:
        if pd.Timestamp(start) <= day <= pd.Timestamp(end):
            return f"Falls within the {label}."
    return None


def category_drivers(day: pd.Timestamp, cat: pd.DataFrame, value: str = "revenue", top: int = 3) -> list[dict]:
    """Categories whose `value` moved most vs. their own same-weekday 4-week median."""
    if cat is None or cat.empty:
        return []
    window = cat[(cat["day"] >= day - pd.Timedelta(days=28)) & (cat["day"] <= day)]
    wide = window.pivot_table(index="day", columns="category", values=value, aggfunc="sum")
    wide = wide.reindex(pd.date_range(day - pd.Timedelta(days=28), day, freq="D")).fillna(0)
    if day not in wide.index:
        return []
    base = wide.apply(seasonal_baseline).loc[day]
    change = (wide.loc[day] - base).dropna()
    total = change.sum()
    rows = []
    for c in change.abs().sort_values(ascending=False).index[:top]:
        if abs(change[c]) < 1e-9:
            continue
        rows.append({
            "category": c, "actual": round(float(wide.loc[day, c]), 2), "baseline": round(float(base[c]), 2),
            "change": round(float(change[c]), 2),
            "share_of_total_change_pct": round(float(change[c] / total * 100), 1) if total else None,
        })
    return rows


def explain_day(day: pd.Timestamp, flags: pd.DataFrame, cat: pd.DataFrame | None = None,
                labels: dict | None = None, use_calendar: bool = True, currency: str = "R$") -> dict:
    """One insight for one day. `flags` = all detector rows for that day.
    `labels` names extra (user-uploaded) metrics; `use_calendar` adds the Brazil/Olist calendar notes."""
    names = {**LABELS, **(labels or {})}
    seasonal = flags[flags["method"] == "seasonal"]
    primary = seasonal if not seasonal.empty else flags
    primary = primary.reindex(primary["score"].abs().sort_values(ascending=False).index)

    changes = []
    for r in primary.drop_duplicates("metric").itertuples():
        label = names.get(r.metric, str(r.metric).replace("_", " ").capitalize())
        changes.append({
            "metric": r.metric, "label": label, "actual": r.actual, "baseline": r.baseline,
            "deviation_pct": r.deviation_pct, "score": r.score, "direction": r.direction,
            "severity": r.severity, "harmful": bool(r.harmful),
            "text": (f"{label}: {fmt(r.metric, r.actual, currency)} vs. a typical "
                     f"{fmt(r.metric, r.baseline, currency)} for a {day.day_name()} "
                     f"({change_text(r.metric, r.actual, r.baseline, r.deviation_pct)}, "
                     f"score {r.score:+.1f})."),
        })
    # lead = highest-priority metric among those within 80% of the strongest score
    top_score = max(abs(c["score"]) for c in changes)
    strong = [c for c in changes if abs(c["score"]) >= 0.8 * top_score]
    lead = min(strong, key=lambda c: PRIORITY.index(c["metric"]) if c["metric"] in PRIORITY else len(PRIORITY))

    methods = sorted(flags["method"].unique())
    multivariate = "isolation_forest" in methods

    drivers = []
    if cat is not None and lead["metric"] in {"orders", "revenue", "new_customers", "avg_order_value"}:
        drivers = category_drivers(day, cat, "revenue" if lead["metric"] != "orders" else "orders")

    investigate = []
    for c in changes:
        for item in INVESTIGATE.get((c["metric"], c["direction"]), []):
            if item not in investigate:
                investigate.append(item)

    # Simple consistency hints between metrics (observations, not causes)
    metrics_moved = {c["metric"]: c["direction"] for c in changes}
    hints = []
    if metrics_moved.get("revenue") and metrics_moved.get("orders") == metrics_moved.get("revenue"):
        hints.append("Revenue moved with order volume, so the change looks volume-driven rather than basket-driven.")
    if metrics_moved.get("revenue") and "orders" not in metrics_moved and "avg_order_value" in metrics_moved:
        hints.append("Order volume was normal; the revenue change came with an unusual average order value.")
    if metrics_moved.get("avg_review_score") == "down" and metrics_moved.get("late_delivery_rate") == "up":
        hints.append("Late deliveries and lower review scores occurred for the same order cohort.")
    if any(m in COHORT_METRICS for m in metrics_moved):
        hints.append("Delivery and review metrics are measured for orders placed on this day "
                     "(they are known only after delivery).")
    if multivariate and seasonal.empty:
        hints.append("No single metric crossed its own threshold; the multivariate model flagged the "
                     "combination of moves as unusual.")

    harmful = any(c["harmful"] for c in changes)
    headline = headline_for(lead)
    if len(changes) > 1:
        headline += f" (+{len(changes) - 1} related metric{'s' if len(changes) > 2 else ''})"

    return {
        "day": day.strftime("%Y-%m-%d"),
        "weekday": day.day_name(),
        "headline": headline,
        "lead_metric": lead["metric"],
        "severity": max(changes, key=lambda c: abs(c["score"]))["severity"],
        "max_abs_score": round(float(primary["score"].abs().max()), 2),
        "harmful": harmful,
        "methods": methods,
        "what_changed": changes,
        "observations": hints,
        "category_drivers": drivers,
        "calendar": calendar_note(day) if use_calendar else None,
        "investigate": investigate[:6] or ["data pipeline or tracking changes on this day",
                                           "campaigns, releases or price changes", "external events"],
        "disclaimer": DISCLAIMER,
    }


def explain_all(anomalies: pd.DataFrame, cat: pd.DataFrame | None = None, labels: dict | None = None,
                use_calendar: bool = True, currency: str = "R$") -> list[dict]:
    """One insight per anomalous day, most severe first."""
    if anomalies.empty:
        return []
    alerting = anomalies[anomalies["method"].isin(["seasonal", "isolation_forest"])]
    insights = [explain_day(day, g, cat, labels, use_calendar, currency) for day, g in alerting.groupby("day")]
    return sorted(insights, key=lambda x: x["max_abs_score"], reverse=True)
