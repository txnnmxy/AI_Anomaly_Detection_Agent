# E-commerce KPI Anomaly Detector

Finds unusual days in an online store's daily KPIs, explains what changed, and measures how
accurate the detection is. Built on ~100k real orders from the
[Olist Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
(Feb 2017 – Aug 2018).

**▶ Live demo: [tanmay-kpi-anomaly.streamlit.app](https://tanmay-kpi-anomaly.streamlit.app)**
(if it's asleep, click "wake up" and give it ~30 seconds)

**Stack:** SQL (SQLite) · Python (pandas, NumPy, scikit-learn) · Streamlit · Plotly · pytest

## Results at a glance

| Detector | Precision | Recall | F1 | False-alarm rate |
|---|---|---|---|---|
| Global z-score (naive baseline) | 0.44 | 0.61 | 0.50 | 9.5% |
| **Seasonal robust score (main)** | **0.81** | **0.72** | **0.76** | **2.2%** |
| Isolation Forest (multivariate) | 0.67 | 0.60 | 0.62 | 3.7% |
| Seasonal + Isolation Forest | 0.66 | 0.78 | 0.71 | 4.9% |

Day-level scores on a held-out test period, averaged over 10 synthetic datasets with 36 injected
anomalies each (method below). The seasonal detector has **51% higher F1** than the z-score
baseline and **~4× fewer false alarms**.

## What it found in the real data

1. **Black Friday 2017 (24 Nov): orders up 664%** (1,176 vs. a typical 154 for a Friday). Revenue
   moved with volume, so the spike was volume-driven, not basket-driven. The Black Friday weekend
   cohort had a **20–23% late-delivery rate vs. ~6.5%** in the previous four weeks, and its average
   review score fell to ~3.7–3.9 from ~4.1. So the demand peak also showed up as fulfilment strain.
2. **Brazil truckers' strike (21–31 May 2018): orders down 49–59% for six weekdays in a row.**
   Cancellations spiked on 21 May (2.4% vs. 0.1%). Unexpectedly, the late-delivery rate for orders
   placed during the strike fell to ~0–2%, from 13–19% the week before. One possible explanation is
   that promised delivery dates were extended; the data alone can't confirm it.
3. **Late-delivery run, 30 Jul – 10 Aug 2018:** the late rate stayed at 10–20% for 12 days vs. a
   typical 2–6%, while order volume stayed in its normal range. It's a delivery-side issue worth tracing
   by region and carrier.
4. **Average-order-value alerts came from single orders.** On 29 Sep 2017 one R$13,440 order
   produced the AOV spike, and on 18 Apr 2017 two orders (R$4,690 and R$3,999) did the same on a
   71-order day. *Recommendation:* track median order value next to the mean, and route single
   high-value orders to a separate review instead of a KPI alert.
5. **The naive method fails the way you'd expect.** The z-score raised 43 metric alerts in Q1 2018 alone,
   mostly because the business had grown since the training period. It also flagged review score
   17 times vs. 2 for the seasonal method. On growing data a global average is the wrong baseline.

## How it works

```
data/raw/*.csv ──► load_data.py ──► SQLite (olist.db) ──► sql/daily_kpis.sql ──► kpis.py
                   quality checks      indexed tables        daily KPIs via CTEs    ratios, full calendar
                                                                                        │
                       ┌────────────────────────────────────────────────────────────────┘
                       ▼
                 detection.py ──────────► explain.py ─────────► app.py (Streamlit)
                 z-score / seasonal /     what changed, related   Overview · Anomalies ·
                 Isolation Forest         metrics, categories,    Insights · Model evaluation
                                          calendar, what to check
       synthetic.py ──► evaluate.py  (accuracy on data with a known answer key)
```

**KPIs (SQL):** orders, revenue, average order value, cancellation rate, new customers (first
purchase per `customer_unique_id`), average review score, late-delivery rate. Delivery and review
metrics are attached to the purchase date (the order cohort).

**Detectors**
- *Global z-score*: distance from the training-period mean. The naive baseline.
- *Seasonal robust score*: compares each day with the **median of the same weekday over the
  previous 4 weeks**, scaled by a rolling MAD of past residuals. It only uses past data, and it
  handles weekly cycles and growth. Scale floors stop near-zero series (e.g. 0.1% cancellations)
  from turning noise into alerts.
- *Isolation Forest*: fitted on all seven seasonal scores together. It catches days where several
  metrics move moderately at once (e.g. orders, revenue and new customers all down 40%) even when
  no single one crosses its threshold.

**Explanations** are rule-based, so every sentence traces back to a number: the actual vs. expected
value, related metrics that moved the same day, the categories that drove the change, and any
calendar event (Black Friday, Carnival, Mother's Day, the truckers' strike). Possible causes are
listed as *areas to investigate (not confirmed)*. The tests check that no explanation says
"because" or "caused by".

## Analyse your own data

The **Upload data** page runs the same detectors on any CSV of daily metrics: a Shopify
export, an app's sign-ups, a support team's ticket counts.

1. Upload a CSV with a date column and numeric columns (60+ days), or try the built-in sample store.
2. Map the columns. Known KPIs (orders, revenue, ratings, …) are recognised automatically, and any
   other number is monitored as a custom metric. For each one, choose whether it's bad when it
   rises or when it falls.
3. Pick a sensitivity and currency, then get the anomaly chart, ranked unusual days, an insight
   brief for each day, and a downloadable results CSV.

It handles messy real-world files: `;` or `,` separators, `31/01/2025` or `01/31/2025` dates
(one day/month order per column, inferred from the values), numbers like `1,234` or `₹500`,
several rows per day (combined automatically) and missing days. Files are processed in memory
and never stored.

## Email alerts

Unusual days can be emailed as a styled report: severity, what changed, and where to look,
with the problem side listed first.

- **From the dashboard:** the *Email alert* card on the Anomalies and Upload pages. Pick a minimum
  severity and a time window, preview the email, then send it to up to 10 addresses.
- **On a schedule:** run every morning, e.g. with Windows Task Scheduler or cron:
  ```bash
  python -m src.alerts --to you@example.com --min-severity High --days 1
  python -m src.alerts --to you@example.com --dry-run    # writes reports/alert_preview.html
  ```

**Setup:** copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` (git-ignored) and add
SMTP settings. For Gmail, use an [App Password](https://myaccount.google.com/apppasswords), never
your normal password. On a public deployment, set `access_code` so visitors can't send email from
your account; sending is also capped at 5 emails per session.

## How accuracy is measured

Real data has no labels, so `synthetic.py` simulates Olist-like data (trend, weekly and yearly
cycles, over-dispersed counts, day-to-day noise matched to the real series) and injects 36
anomalies with known dates: order spikes and drops, cancellation spikes, 3–5-day late-delivery runs
(some with review drops), review drops and basket-value shifts. Anomalies are injected into the
*drivers* (demand, cancel probability, basket value), so related metrics move together the way
they would in a real incident.

- **Chronological split:** models are fitted on the first 60% of days and scored on the last 40%.
- **No tuning on the test set:** the seasonal threshold (3.5) and Isolation Forest cut-off (90th
  percentile) were chosen with sweeps on the training period (`reports/threshold_sweep.csv`,
  `reports/if_quantile_sweep.csv`).
- **Two scoring levels:** *day* (was the anomalous day alerted?) and *metric* (was the right
  metric flagged?).
- **10 random datasets**, reported as mean ± std (`reports/evaluation_summary.csv`).

Recall by anomaly type (`reports/evaluation_by_type.csv`) shows where each method is strong. The
seasonal detector catches 100% of cancellation spikes and 84% of late-delivery runs, but only
26% of moderate order drops. Isolation Forest catches 68% of those drops.

## Limitations

- Synthetic accuracy shows how the methods **compare**. It doesn't guarantee accuracy on live data.
- Daily data at this volume is noisy: a one-day drop under ~40% is hard to separate from noise.
- Delivery and review metrics for the last weeks of the dataset are less reliable because of the
  export cut-off.
- Calendar notes only say that an anomaly *coincides* with an event. They don't attribute it.

## Run it

```bash
python -m venv .venv && .venv\Scripts\activate      # Windows
pip install -r requirements.txt

# 1. Download the Kaggle dataset and unzip the CSVs into data/raw/
python -m src.pipeline --rebuild    # build SQLite, KPIs, anomalies, explanations
python -m src.evaluate              # accuracy on synthetic data (~1 min)
streamlit run app.py
pytest
```

Processed outputs are committed in `data/processed/` and `reports/`, so `streamlit run app.py`
works without downloading the raw data.

## Project structure

```
sql/            daily_kpis.sql, daily_category_revenue.sql
src/            config, load_data, kpis, detection, synthetic, evaluate, explain, pipeline,
                upload (bring-your-own-data), alerts (email), ui (dashboard design system)
app.py          Streamlit dashboard (5 pages)
tests/          KPI maths, detector behaviour, explanation wording, upload parsing
reports/        evaluation results (CSV + JSON)
data/processed/ daily KPIs, anomalies.csv, insights.json
```
