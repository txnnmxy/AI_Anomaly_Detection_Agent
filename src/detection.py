"""Phase 3: three anomaly detectors for daily KPI series.

1. Global z-score         - the simple baseline: distance from the training mean.
2. Seasonal robust score  - compares each day with the median of the same weekday
                            in the previous 4 weeks, scaled by a rolling MAD of past
                            residuals. Uses only past data, so it handles weekly
                            patterns and slow trends without looking ahead.
3. Isolation Forest       - multivariate: flags days whose *combination* of metric
                            deviations is unusual (e.g. revenue normal but AOV high).

All detectors return a long table: one row per (day, metric) flag.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

MAD_TO_STD = 1.4826  # makes MAD comparable to a standard deviation for normal data

# Smallest scale allowed per metric, so near-constant series (e.g. 0% cancellations)
# do not turn tiny wiggles into huge scores. Units are the metric's own units.
ABS_SCALE_FLOOR = {
    "orders": 3.0,
    "revenue": 300.0,
    "avg_order_value": 5.0,
    "cancel_rate": 0.5,           # percentage points
    "new_customers": 3.0,
    "avg_review_score": 0.08,     # stars
    "late_delivery_rate": 2.0,    # percentage points
}
REL_SCALE_FLOOR = 0.05  # scale is at least 5% of the baseline level...
# ...but not for rates and scores. They are bounded (a review score of 4.1 moving 5% =
# 0.2 stars is already a big move), so they use the absolute floor only. Unknown
# (user-uploaded) metrics are treated as levels, the safer default.
BOUNDED_METRICS = {"cancel_rate", "late_delivery_rate", "avg_review_score"}

SEVERITY_BINS = [(15, "Critical"), (8, "High"), (5, "Medium"), (0, "Low")]


def severity(abs_score: float) -> str:
    for cut, label in SEVERITY_BINS:
        if abs_score >= cut:
            return label
    return "Low"


# ---------------------------------------------------------------- detector 2
def seasonal_baseline(s: pd.Series, weeks: int = 4, min_obs: int = 3) -> pd.Series:
    """Median of the same weekday over the previous `weeks` weeks."""
    lags = pd.concat([s.shift(7 * k) for k in range(1, weeks + 1)], axis=1)
    base = lags.median(axis=1, skipna=True)
    return base.where(lags.notna().sum(axis=1) >= min_obs)


def robust_scores(s: pd.Series, metric: str, weeks: int = 4, scale_window: int = 56) -> pd.DataFrame:
    """Return baseline, residual and robust score for one metric series."""
    base = seasonal_baseline(s, weeks)
    resid = s - base
    # MAD of *past* residuals only (shift(1)) so today's value can't hide itself
    mad = resid.abs().shift(1).rolling(scale_window, min_periods=21).median()
    scale = MAD_TO_STD * mad
    rel = 0.0 if metric in BOUNDED_METRICS else REL_SCALE_FLOOR * base.abs()
    floor = np.maximum(rel, ABS_SCALE_FLOOR.get(metric, 1e-6))
    scale = np.maximum(scale, floor)
    return pd.DataFrame({"baseline": base, "residual": resid, "scale": scale, "score": resid / scale})


# ---------------------------------------------------------------- helpers
def _flags_to_rows(day, metric, actual, baseline, score, method, threshold) -> pd.DataFrame:
    mask = score.abs() >= threshold
    out = pd.DataFrame({
        "day": day[mask].values,
        "metric": metric,
        "method": method,
        "actual": actual[mask].values,
        "baseline": baseline[mask].values,
        "score": score[mask].round(2).values,
    })
    base = out["baseline"].replace(0, np.nan)
    out["deviation_pct"] = ((out["actual"] - out["baseline"]) / base.abs() * 100).round(1)
    out["direction"] = np.where(out["actual"] >= out["baseline"], "up", "down")
    out["severity"] = out["score"].abs().map(severity)
    return out


def _bad_direction(rows: pd.DataFrame, directions: dict[str, str]) -> pd.Series:
    want = rows["metric"].map(directions)
    return (want == "both") | (want == rows["direction"])


# ---------------------------------------------------------------- detectors
def detect_zscore(df: pd.DataFrame, metrics: dict[str, str], train_mask: pd.Series,
                  threshold: float = 3.0) -> pd.DataFrame:
    rows = []
    for m in metrics:
        s = df[m]
        mu, sd = s[train_mask].mean(), s[train_mask].std(ddof=0)
        if not sd or np.isnan(sd):
            continue
        z = (s - mu) / sd
        rows.append(_flags_to_rows(df["day"], m, s, pd.Series(mu, index=s.index), z, "zscore", threshold))
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if not out.empty:
        out["harmful"] = _bad_direction(out, metrics)
    return out


def detect_seasonal(df: pd.DataFrame, metrics: dict[str, str], threshold: float = 3.5) -> pd.DataFrame:
    rows = []
    for m in metrics:
        r = robust_scores(df[m], m)
        rows.append(_flags_to_rows(df["day"], m, df[m], r["baseline"], r["score"].fillna(0), "seasonal", threshold))
    out = pd.concat(rows, ignore_index=True)
    out["harmful"] = _bad_direction(out, metrics)
    return out


def score_matrix(df: pd.DataFrame, metrics: dict[str, str]) -> pd.DataFrame:
    """Seasonal robust scores for every metric, side by side (features for Isolation Forest)."""
    return pd.DataFrame({m: robust_scores(df[m], m)["score"] for m in metrics}).clip(-20, 20)


def detect_isolation_forest(df: pd.DataFrame, metrics: dict[str, str], train_mask: pd.Series,
                            train_quantile: float = 0.90, seed: int = 42) -> pd.DataFrame:
    """Fit on the training period only; threshold = high quantile of training scores.
    0.90 gave the best F1 on the training period (see src/evaluate.py, if_quantile_sweep)."""
    X = score_matrix(df, metrics)
    usable = X.notna().all(axis=1)
    model = IsolationForest(n_estimators=300, random_state=seed)
    model.fit(X[usable & train_mask])
    anomaly_score = pd.Series(np.nan, index=X.index)
    anomaly_score[usable] = -model.decision_function(X[usable])  # higher = more unusual
    cut = anomaly_score[usable & train_mask].quantile(train_quantile)
    flagged = usable & (anomaly_score >= cut)

    # Attribute each flagged day to the metric with the largest deviation, for explanation
    rows = []
    for i in X.index[flagged]:
        top = X.loc[i].abs().idxmax()
        r = robust_scores(df[top], top)
        rows.append({
            "day": df.loc[i, "day"], "metric": top, "method": "isolation_forest",
            "actual": df.loc[i, top], "baseline": r.loc[i, "baseline"],
            "score": round(float(r.loc[i, "score"]), 2),  # unclipped, for reporting
            "if_score": round(float(anomaly_score[i]), 4),
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    base = out["baseline"].replace(0, np.nan)
    out["deviation_pct"] = ((out["actual"] - out["baseline"]) / base.abs() * 100).round(1)
    out["direction"] = np.where(out["actual"] >= out["baseline"], "up", "down")
    out["severity"] = out["score"].abs().map(severity)
    out["harmful"] = _bad_direction(out, metrics)
    return out


def chronological_train_mask(df: pd.DataFrame, train_frac: float = 0.6) -> pd.Series:
    cut = int(len(df) * train_frac)
    return pd.Series(np.arange(len(df)) < cut, index=df.index)


def run_all(df: pd.DataFrame, metrics: dict[str, str], train_frac: float = 0.6) -> pd.DataFrame:
    train = chronological_train_mask(df, train_frac)
    parts = [
        detect_zscore(df, metrics, train),
        detect_seasonal(df, metrics),
        detect_isolation_forest(df, metrics, train),
    ]
    out = pd.concat([p for p in parts if not p.empty], ignore_index=True)
    return out.sort_values(["day", "metric", "method"]).reset_index(drop=True)
