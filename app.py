"""E-commerce KPI Anomaly Detector - Streamlit dashboard.

Run:  streamlit run app.py      (after: python -m src.pipeline  and  python -m src.evaluate)
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.detection import robust_scores
from src.explain import LABELS, fmt
from src.kpis import METRICS

ROOT = Path(__file__).parent
PROC, REPORTS = ROOT / "data" / "processed", ROOT / "reports"

# Palette (validated categorical slots + fixed status colors; see README "Design")
BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEVERITY_STYLE = {  # status colour + marker shape, so severity is never colour-alone
    "Critical": ("#dc3c3d", "diamond"), "High": ("#f18a59", "triangle-up"),
    "Medium": ("#fbb315", "circle"), "Low": ("#9c9c9c", "circle-open"),
}
SEVERITY_ICON = {"Critical": "🔴 Critical", "High": "🟠 High", "Medium": "🟡 Medium", "Low": "⚪ Low"}
METHOD_NAMES = {"seasonal": "Seasonal robust score", "isolation_forest": "Isolation Forest (multivariate)",
                "zscore": "Global z-score (naive baseline)"}

st.set_page_config(page_title="KPI Anomaly Detector", page_icon="📈", layout="wide")


# ------------------------------------------------------------------ data
@st.cache_data
def load():
    daily = pd.read_csv(PROC / "daily_kpis.csv", parse_dates=["day"])
    anomalies = pd.read_csv(PROC / "anomalies.csv", parse_dates=["day"])
    insights = json.loads((PROC / "insights.json").read_text(encoding="utf-8"))
    evaluation = json.loads((REPORTS / "evaluation.json").read_text(encoding="utf-8")) \
        if (REPORTS / "evaluation.json").exists() else None
    return daily, anomalies, insights, evaluation


def style(fig: go.Figure, height: int = 380, title: str | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=10, r=10, t=85 if title else 10, b=10),
        title=dict(text=title, font=dict(size=15, color=INK), y=0.98, yanchor="top") if title else None,
        font=dict(family="system-ui, Segoe UI, sans-serif", color=INK2, size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
        hoverlabel=dict(bgcolor="white", font_color=INK),
    )
    fig.update_xaxes(showgrid=False, linecolor=AXIS)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def kpi_chart(daily: pd.DataFrame, anomalies: pd.DataFrame, metric: str, height=400) -> go.Figure:
    lo, hi = daily["day"].min(), daily["day"].max()
    # baseline from the full history, so a zoomed window still has its first weeks of baseline
    r = robust_scores(daily_all.set_index("day")[metric], metric).loc[lo:hi]
    anomalies = anomalies[anomalies["day"].between(lo, hi)]
    fig = go.Figure()
    fig.add_scatter(x=daily["day"], y=daily[metric], name="Daily value", mode="lines",
                    line=dict(color=BLUE, width=1.5),
                    hovertemplate="%{x|%a %d %b %Y}<br>Actual: %{y:,.2f}<extra></extra>")
    fig.add_scatter(x=r.index, y=r["baseline"], name="Expected (same weekday, last 4 weeks)", mode="lines",
                    line=dict(color="#9c9c9c", width=1.2, dash="dot"),
                    hovertemplate="Expected: %{y:,.2f}<extra></extra>")
    a = anomalies[(anomalies["metric"] == metric) & (anomalies["method"] == "seasonal")]
    for sev, (color, symbol) in SEVERITY_STYLE.items():
        s = a[a["severity"] == sev]
        if s.empty:
            continue
        fig.add_scatter(x=s["day"], y=s["actual"], mode="markers", name=f"{sev} anomaly",
                        marker=dict(color=color, symbol=symbol, size=11, line=dict(color="white", width=2)),
                        customdata=s[["deviation_pct", "score"]],
                        hovertemplate=f"<b>{sev}</b> %{{x|%a %d %b %Y}}<br>Actual: %{{y:,.2f}}"
                                      "<br>vs expected: %{customdata[0]:+.0f}%<br>Score: %{customdata[1]:+.1f}"
                                      "<extra></extra>")
    fig.update_layout(hovermode="x unified")
    return style(fig, height)


# ------------------------------------------------------------------ app
daily_all, anomalies_all, insights_all, evaluation = load()

st.sidebar.title("📈 KPI Anomaly Detector")
st.sidebar.caption("Olist Brazilian e-commerce · Feb 2017 – Aug 2018")
page = st.sidebar.radio("Page", ["Overview", "Anomalies", "Insights", "Model evaluation"])
dmin, dmax = daily_all["day"].min().date(), daily_all["day"].max().date()
date_range = st.sidebar.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
start, end = (pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])) if len(date_range) == 2 \
    else (pd.Timestamp(dmin), pd.Timestamp(dmax))

daily = daily_all[daily_all["day"].between(start, end)]
anomalies = anomalies_all[anomalies_all["day"].between(start, end)]
insights = [i for i in insights_all if start <= pd.Timestamp(i["day"]) <= end]

# ------------------------------------------------------------------ Overview
if page == "Overview":
    st.title("Overview")
    st.caption("Daily KPIs computed in SQL from ~100k Olist orders. Anomalies are days that differ "
               "sharply from what is normal for that weekday.")

    paid = daily["orders"].sum() - daily["canceled_orders"].sum()
    row1, row2 = st.columns(3, border=True), st.columns(3, border=True)
    row1[0].metric("Orders", f"{daily['orders'].sum():,}")
    row1[1].metric("Revenue", f"R$ {daily['revenue'].sum() / 1e6:,.2f}M")
    row1[2].metric("Avg order value", f"R$ {daily['revenue'].sum() / max(paid, 1):,.2f}")
    row2[0].metric("Cancellation rate", f"{daily['canceled_orders'].sum() / max(daily['orders'].sum(), 1) * 100:.2f}%")
    row2[1].metric("Late delivery rate",
                   f"{daily['late_deliveries'].sum() / max(daily['delivered_orders'].sum(), 1) * 100:.1f}%")
    row2[2].metric("Anomalous days", f"{len(insights)}",
                   help="Days flagged by the seasonal detector or the multivariate Isolation Forest")

    metric = st.selectbox("Metric", list(METRICS), format_func=lambda m: LABELS[m])
    st.plotly_chart(kpi_chart(daily, anomalies, metric), use_container_width=True)

    st.subheader("Most severe anomalous days in this period")
    st.caption("Full explanations on the Insights page.")
    for i in insights[:6]:
        st.markdown(f"**{i['day']}** ({i['weekday'][:3]}) · {SEVERITY_ICON[i['severity']]} · {i['headline']}"
                    + (f" · _{i['calendar']}_" if i["calendar"] else ""))
    if not insights:
        st.info("No anomalies in this date range.")

# ------------------------------------------------------------------ Anomalies
elif page == "Anomalies":
    st.title("Anomalies")
    c1, c2, c3, c4 = st.columns(4)
    methods = c1.multiselect("Detector", list(METHOD_NAMES), default=["seasonal", "isolation_forest"],
                             format_func=METHOD_NAMES.get)
    severities = c2.multiselect("Severity", list(SEVERITY_STYLE), default=list(SEVERITY_STYLE))
    metrics = c3.multiselect("Metric", list(METRICS), default=list(METRICS), format_func=LABELS.get)
    harmful_only = c4.toggle("Only bad-direction moves", value=False,
                             help="e.g. orders down or cancellations up; hides good surprises like Black Friday")

    f = anomalies[anomalies["method"].isin(methods) & anomalies["severity"].isin(severities)
                  & anomalies["metric"].isin(metrics)]
    if harmful_only:
        f = f[f["harmful"]]
    st.caption(f"{len(f)} flags on {f['day'].nunique()} days")

    if not f.empty:
        by_metric = f.groupby("metric").size().sort_values()
        fig = go.Figure(go.Bar(x=by_metric.values, y=[LABELS[m] for m in by_metric.index], orientation="h",
                               marker=dict(color=BLUE, cornerradius=4),
                               hovertemplate="%{y}: %{x} flags<extra></extra>"))
        left, right = st.columns([1, 2])
        left.plotly_chart(style(fig, 300, "Flags by metric"), use_container_width=True)
        monthly = f.assign(month=f["day"].dt.to_period("M").dt.to_timestamp()).groupby("month")["day"].nunique()
        fig2 = go.Figure(go.Bar(x=monthly.index, y=monthly.values, marker=dict(color=BLUE, cornerradius=4),
                                hovertemplate="%{x|%b %Y}: %{y} days<extra></extra>"))
        right.plotly_chart(style(fig2, 300, "Anomalous days per month"), use_container_width=True)

    show = f.assign(metric=f["metric"].map(LABELS), method=f["method"].map(METHOD_NAMES),
                    day=f["day"].dt.date)[["day", "metric", "method", "actual", "baseline", "deviation_pct",
                                           "score", "severity", "harmful"]]
    st.dataframe(show.sort_values(["day", "metric"], ascending=[False, True]), use_container_width=True,
                 hide_index=True, column_config={
                     "deviation_pct": st.column_config.NumberColumn("vs expected", format="%+.1f%%"),
                     "baseline": st.column_config.NumberColumn("expected", format="%.2f"),
                     "actual": st.column_config.NumberColumn(format="%.2f"),
                     "harmful": st.column_config.CheckboxColumn("bad direction")})
    st.download_button("Download CSV", show.to_csv(index=False), "anomalies.csv", "text/csv")

# ------------------------------------------------------------------ Insights
elif page == "Insights":
    st.title("Insights")
    st.caption("One explanation per anomalous day. Every statement is computed from the data; "
               "causes are suggestions to check, never conclusions.")
    if not insights:
        st.info("No anomalies in this date range.")
        st.stop()

    c1, c2 = st.columns([1, 1])
    order = c1.radio("Sort by", ["Severity", "Date"], horizontal=True)
    only_bad = c2.toggle("Only bad-direction moves", value=True)
    pool = [i for i in insights if i["harmful"] or not only_bad]
    pool = sorted(pool, key=(lambda i: -i["max_abs_score"]) if order == "Severity" else (lambda i: i["day"]),
                  reverse=order == "Date")
    if not pool:
        st.info("Nothing matches these filters.")
        st.stop()
    pick = st.selectbox("Anomalous day", pool,
                        format_func=lambda i: f"{i['day']} · {i['severity']} · {i['headline']}")

    st.subheader(f"{pick['day']} ({pick['weekday']}): {pick['headline']}")
    a, b = st.columns([3, 2])
    a.markdown(f"**Severity:** {SEVERITY_ICON[pick['severity']]} (score {pick['max_abs_score']:.1f})  \n"
               f"**Detected by:** {', '.join(METHOD_NAMES[m] for m in pick['methods'])}")
    if pick["calendar"]:
        b.info(f"📅 {pick['calendar']}")

    st.markdown("#### What changed")
    for c in pick["what_changed"]:
        st.markdown(f"- {c['text']}")
    for o in pick["observations"]:
        st.markdown(f"- _{o}_")

    if pick["category_drivers"]:
        drivers = pd.DataFrame(pick["category_drivers"])
        unit = "orders" if pick["lead_metric"] == "orders" else "revenue (R$)"
        fig = go.Figure(go.Bar(
            x=drivers["change"], y=drivers["category"].str.replace("_", " "), orientation="h",
            marker=dict(color=[BLUE if v >= 0 else RED for v in drivers["change"]], cornerradius=4),
            customdata=drivers[["actual", "baseline"]],
            hovertemplate="%{y}<br>Change: %{x:+,.0f}<br>Actual %{customdata[0]:,.0f} vs "
                          "expected %{customdata[1]:,.0f}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        st.markdown(f"#### Categories that moved most ({unit}, vs. same weekday last 4 weeks)")
        st.plotly_chart(style(fig, 220), use_container_width=True)

    st.markdown("#### Possible areas to investigate")
    st.markdown("\n".join(f"- {x}" for x in pick["investigate"]))
    st.caption(f"⚠️ {pick['disclaimer']}")

    st.markdown("#### Context")
    m = pick["lead_metric"]
    d = pd.Timestamp(pick["day"])
    window = daily_all[daily_all["day"].between(d - pd.Timedelta(days=45), d + pd.Timedelta(days=14))]
    st.plotly_chart(kpi_chart(window, anomalies_all, m, 320), use_container_width=True)

# ------------------------------------------------------------------ Model evaluation
else:
    st.title("Model evaluation")
    if evaluation is None:
        st.warning("Run `python -m src.evaluate` first.")
        st.stop()
    st.markdown(
        "Real data has no labels, so accuracy is measured on **synthetic data shaped like Olist** "
        "(trend, weekly + yearly cycles, noise matched to the real series) with **36 injected anomalies** "
        "per dataset: order spikes and drops, cancellation spikes, multi-day late-delivery runs, review "
        "drops and basket-value shifts.  \n"
        "**Protocol:** chronological 60/40 split · models fitted on the first 60% only · scored on the last "
        "40% · thresholds chosen on the training period · averaged over 10 random datasets.")

    summary = pd.DataFrame(evaluation["summary"])
    level = st.radio("Scoring level", ["day", "pair"], horizontal=True, format_func=lambda x: {
        "day": "Day level: was the anomalous day alerted?",
        "pair": "Metric level: was the right metric flagged on that day?"}[x])
    s = summary[summary["level"] == level].set_index("method").loc[
        ["zscore", "seasonal", "isolation_forest", "combined"]]

    short = {"zscore": "Z-score (baseline)", "seasonal": "Seasonal", "isolation_forest": "Isolation Forest",
             "combined": "Seasonal + IF"}
    cols = st.columns(4, border=True)
    for col, (method, row) in zip(cols, s.iterrows()):
        col.metric(short[method], f"F1 {row['f1']:.2f}")
        col.caption(f"precision {row['precision']:.2f}  \nrecall {row['recall']:.2f}  \n"
                    f"false alarms {row['fpr'] * 100:.1f}%")

    fig = go.Figure()
    for name, color in [("precision", BLUE), ("recall", ORANGE), ("f1", AQUA)]:
        fig.add_bar(x=s["method_name"], y=s[name], name=name.upper() if name == "f1" else name.capitalize(),
                    marker=dict(color=color, cornerradius=4),
                    error_y=dict(type="data", array=s[f"{name}_std"], color=AXIS, thickness=1.5),
                    hovertemplate="%{x}<br>" + name + ": %{y:.3f}<extra></extra>")
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08)
    fig.update_yaxes(range=[0, 1.05])
    st.plotly_chart(style(fig, 360, "Test-period scores (error bars = std over 10 datasets)"),
                    use_container_width=True)

    fpr = s["fpr"].mul(100).round(1)
    st.caption("False-alarm rate (share of normal days/metrics flagged): "
               + " · ".join(f"{s.loc[m, 'method_name']} {fpr[m]}%" for m in s.index))

    left = right = st  # stacked: the heatmap needs the full width to stay readable
    rt = pd.DataFrame(evaluation["recall_by_type"]).set_index("type")
    rt = rt.rename(columns=short)
    rt.index = rt.index.str.replace("_", " ")
    heat = go.Figure(go.Heatmap(
        z=rt.values, x=rt.columns, y=rt.index, colorscale=[[0, "#ffffff"], [0.5, "#84b9f3"], [1, "#1757ac"]],
        zmin=0, zmax=1, text=rt.map(lambda v: f"{v:.0%}").values, texttemplate="%{text}",
        hovertemplate="%{y} · %{x}: %{z:.0%} of events caught<extra></extra>", xgap=2, ygap=2,
        colorbar=dict(title="caught", tickformat=".0%")))
    left.plotly_chart(style(heat, 360, "Share of events caught, by anomaly type"), use_container_width=True)

    sweep = pd.DataFrame(evaluation["threshold_sweep_train"])
    sw = go.Figure()
    for name, color in [("precision", BLUE), ("recall", ORANGE), ("f1", AQUA)]:
        sw.add_scatter(x=sweep["threshold"], y=sweep[name], name=name.upper() if name == "f1" else name.capitalize(),
                       mode="lines+markers", line=dict(color=color, width=2), marker=dict(size=8))
    sw.add_vline(x=3.5, line=dict(color=INK2, dash="dot", width=1.5),
                 annotation_text="chosen: 3.5", annotation_position="bottom right")
    sw.update_layout(hovermode="x unified")
    sw.update_xaxes(title="seasonal score threshold")
    right.plotly_chart(style(sw, 360, "Threshold choice (training period only)"), use_container_width=True)

    st.markdown("""
**How to read this**
- The naive **z-score** compares every day with one global average, so the platform's growth and its weekly
  cycle produce false alarms and it misses every order drop.
- The **seasonal robust score** compares each day with the same weekday over the last 4 weeks, which removes
  most false alarms. It is the main detector.
- **Isolation Forest** looks at all metrics together. It catches moderate order drops (orders, revenue and new
  customers falling at once) that no single metric flags strongly, but it adds false alarms.
- **Limitation:** the synthetic data is an approximation. These numbers show how the methods compare, not
  guaranteed accuracy on live data.
""")
    with st.expander("Table view"):
        st.dataframe(summary.drop(columns="method"), hide_index=True, use_container_width=True)
