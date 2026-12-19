"""Phase 4: measure detector accuracy on synthetic data with a known answer key.

Protocol (no look-ahead, no tuning on the test set):
- Chronological split: first 60% of days = training, last 40% = test.
  Z-score statistics and the Isolation Forest are fitted on training days only;
  the seasonal detector only ever looks at past days.
- Scores are reported on the TEST period only.
- Thresholds were fixed before evaluation; the threshold sweep below runs on the
  TRAINING period, to show the choice is reasonable without peeking at the test set.
- Results are averaged over 10 synthetic datasets (different random seeds).

Two levels of scoring:
- pair level: is (day, metric) flagged and truly anomalous? Strict: the detector must
  name the right metric. Isolation Forest names the metric with the largest deviation.
- day level:  is the day flagged at all, and is it truly anomalous? (alert level)

Run:  python -m src.evaluate
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import ROOT
from src.detection import chronological_train_mask, detect_isolation_forest, detect_seasonal, detect_zscore
from src.kpis import METRICS
from src.synthetic import ANOMALY_TYPES, generate

REPORTS_DIR = ROOT / "reports"
METHODS = {"zscore": "Global z-score (baseline)", "seasonal": "Seasonal robust score",
           "isolation_forest": "Isolation Forest", "combined": "Seasonal + Isolation Forest"}
SEEDS = range(1, 11)


def prf(tp: int, fp: int, fn: int, tn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "fpr": fpr,
            "tp": tp, "fp": fp, "fn": fn}


def score_flags(flags: pd.DataFrame, truth: pd.DataFrame, days: pd.Series) -> dict:
    """Pair-level and day-level scores for one method, restricted to `days`."""
    day_set = set(days)
    pred_pairs = {(d, m) for d, m in zip(flags["day"], flags["metric"]) if d in day_set} if len(flags) else set()
    true_pairs = {(d, m) for d, m in zip(truth["day"], truth["metric"]) if d in day_set}
    n_pairs = len(day_set) * len(METRICS)
    tp = len(pred_pairs & true_pairs)
    fp = len(pred_pairs - true_pairs)
    fn = len(true_pairs - pred_pairs)
    pair = prf(tp, fp, fn, n_pairs - tp - fp - fn)

    pred_days = {d for d, _ in pred_pairs}
    true_days = {d for d, _ in true_pairs}
    tp = len(pred_days & true_days)
    fp = len(pred_days - true_days)
    fn = len(true_days - pred_days)
    day = prf(tp, fp, fn, len(day_set) - tp - fp - fn)
    return {"pair": pair, "day": day}


def run_detectors(daily: pd.DataFrame, train: pd.Series, z_thr=3.0, s_thr=3.5) -> dict[str, pd.DataFrame]:
    out = {
        "zscore": detect_zscore(daily, METRICS, train, threshold=z_thr),
        "seasonal": detect_seasonal(daily, METRICS, threshold=s_thr),
        "isolation_forest": detect_isolation_forest(daily, METRICS, train),
    }
    # What the dashboard shows: a day is alerted if either the seasonal or the multivariate check fires
    out["combined"] = pd.concat([out["seasonal"], out["isolation_forest"]], ignore_index=True)
    return out


def event_recall(flags: pd.DataFrame, data, test_days: set) -> pd.DataFrame:
    """Share of test-period events caught: an event counts as caught if ANY of its
    (day, metric) pairs is flagged with the right metric."""
    pred = {(d, m) for d, m in zip(flags["day"], flags["metric"])} if len(flags) else set()
    rows = []
    for ev in data.events.itertuples():
        span = pd.date_range(ev.start, ev.end, freq="D")
        if span[0] not in test_days:
            continue
        caught = any((d, m) in pred for d in span for m in ANOMALY_TYPES[ev.type])
        rows.append({"type": ev.type, "caught": caught})
    return pd.DataFrame(rows)


def evaluate(seeds=SEEDS) -> tuple[pd.DataFrame, pd.DataFrame]:
    results, by_type = [], []
    for seed in seeds:
        data = generate(seed=seed)
        daily = data.daily
        train = chronological_train_mask(daily)
        test_days = daily.loc[~train, "day"]
        for method, flags in run_detectors(daily, train).items():
            s = score_flags(flags, data.truth, test_days)
            for level in ("pair", "day"):
                results.append({"seed": seed, "method": method, "level": level, **s[level]})
            er = event_recall(flags, data, set(test_days))
            er["method"], er["seed"] = method, seed
            by_type.append(er)
    return pd.DataFrame(results), pd.concat(by_type, ignore_index=True)


def threshold_sweep(seeds=SEEDS, thresholds=(2.5, 3.0, 3.5, 4.0, 5.0, 6.0)) -> pd.DataFrame:
    """Seasonal detector on the TRAINING period only (first 42 warm-up days excluded,
    the baseline needs 4 weeks of history and the scale needs 3 more)."""
    rows = []
    for seed in seeds:
        data = generate(seed=seed)
        train = chronological_train_mask(data.daily)
        train_days = data.daily.loc[train, "day"].iloc[42:]
        for thr in thresholds:
            flags = detect_seasonal(data.daily, METRICS, threshold=thr)
            rows.append({"seed": seed, "threshold": thr, **score_flags(flags, data.truth, train_days)["pair"]})
    return (pd.DataFrame(rows).groupby("threshold")[["precision", "recall", "f1", "fpr"]]
            .mean().round(3).reset_index())


def if_quantile_sweep(seeds=SEEDS, quantiles=(0.80, 0.85, 0.90, 0.95, 0.98)) -> pd.DataFrame:
    """Isolation Forest alert cut-off, chosen on the TRAINING period (day level)."""
    rows = []
    for seed in seeds:
        data = generate(seed=seed)
        train = chronological_train_mask(data.daily)
        train_days = data.daily.loc[train, "day"].iloc[42:]
        for q in quantiles:
            flags = detect_isolation_forest(data.daily, METRICS, train, train_quantile=q)
            rows.append({"seed": seed, "train_quantile": q, **score_flags(flags, data.truth, train_days)["day"]})
    return (pd.DataFrame(rows).groupby("train_quantile")[["precision", "recall", "f1", "fpr"]]
            .mean().round(3).reset_index())


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    cols = ["precision", "recall", "f1", "fpr"]
    g = results.groupby(["level", "method"])[cols]
    out = g.mean().round(3).join(g.std().round(3).add_suffix("_std")).reset_index()
    out["method_name"] = out["method"].map(METHODS)
    return out


if __name__ == "__main__":
    REPORTS_DIR.mkdir(exist_ok=True)
    results, by_type = evaluate()
    summary = summarise(results)
    type_recall = (by_type.groupby(["type", "method"])["caught"].mean().round(3)
                   .unstack("method")[list(METHODS)].reset_index())
    sweep = threshold_sweep()
    if_sweep = if_quantile_sweep()
    if_sweep.to_csv(REPORTS_DIR / "if_quantile_sweep.csv", index=False)

    results.to_csv(REPORTS_DIR / "evaluation_by_seed.csv", index=False)
    summary.to_csv(REPORTS_DIR / "evaluation_summary.csv", index=False)
    type_recall.to_csv(REPORTS_DIR / "evaluation_by_type.csv", index=False)
    sweep.to_csv(REPORTS_DIR / "threshold_sweep.csv", index=False)
    (REPORTS_DIR / "evaluation.json").write_text(json.dumps({
        "protocol": "chronological 60/40 split, scored on test period, mean of 10 synthetic datasets",
        "summary": summary.to_dict(orient="records"),
        "recall_by_type": type_recall.to_dict(orient="records"),
        "threshold_sweep_train": sweep.to_dict(orient="records"),
        "if_quantile_sweep_train": if_sweep.to_dict(orient="records"),
    }, indent=2, default=str), encoding="utf-8")

    pd.set_option("display.width", 200)
    for level in ("pair", "day"):
        print(f"\n=== {level}-level, test period (mean ± std over {len(SEEDS)} seeds)")
        print(summary[summary.level == level].drop(columns="level").to_string(index=False))
    print("\n=== Event recall by anomaly type (test period)")
    print(type_recall.to_string(index=False))
    print("\n=== Seasonal threshold sweep (training period, pair level)")
    print(sweep.to_string(index=False))
    print("\n=== Isolation Forest cut-off sweep (training period, day level)")
    print(if_sweep.to_string(index=False))
