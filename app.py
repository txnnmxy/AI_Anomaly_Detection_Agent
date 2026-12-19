"""E-commerce KPI Anomaly Detector - Streamlit dashboard.

Run:  python -m streamlit run app.py     (outputs come from: python -m src.pipeline / python -m src.evaluate)
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import alerts, ui, upload
from src.detection import robust_scores
from src.explain import LABELS, change_text, explain_all, fmt
from src.kpis import METRICS

ROOT = Path(__file__).parent
PROC, REPORTS = ROOT / "data" / "processed", ROOT / "reports"
SEASONAL_THRESHOLD = 3.5
METHOD_NAMES = {"seasonal": "Seasonal robust score", "isolation_forest": "Isolation Forest",
                "zscore": "Global z-score", "combined": "Seasonal + Isolation Forest"}
CHART_CONFIG = {"displayModeBar": False}

st.set_page_config(page_title="KPI Anomaly Detector", page_icon="◆", layout="wide",
                   initial_sidebar_state="expanded")
ui.inject_css()


# ------------------------------------------------------------------ data
@st.cache_data
def load():
    daily = pd.read_csv(PROC / "daily_kpis.csv", parse_dates=["day"])
    anomalies = pd.read_csv(PROC / "anomalies.csv", parse_dates=["day"])
    insights = json.loads((PROC / "insights.json").read_text(encoding="utf-8"))
    evaluation = json.loads((REPORTS / "evaluation.json").read_text(encoding="utf-8")) \
        if (REPORTS / "evaluation.json").exists() else None
    return daily, anomalies, insights, evaluation


@st.cache_data
def scores_for(metric: str) -> pd.DataFrame:
    return robust_scores(DAILY_ALL.set_index("day")[metric], metric)


DAILY_ALL, ANOM_ALL, INSIGHTS_ALL, EVALUATION = load()

# ------------------------------------------------------------------ shared pieces
def kpi_chart(metric: str, lo: pd.Timestamp, hi: pd.Timestamp, height: int = 420,
              highlight: pd.Timestamp | None = None, daily: pd.DataFrame | None = None,
              anomalies: pd.DataFrame | None = None, threshold: float = SEASONAL_THRESHOLD) -> go.Figure:
    """Actual vs normal range for one metric. Defaults to the Olist data; pass daily/anomalies for uploads."""
    source = DAILY_ALL if daily is None else daily
    anomalies = ANOM_ALL if anomalies is None else anomalies
    r = scores_for(metric) if daily is None else robust_scores(source.set_index("day")[metric], metric)
    upper = r["baseline"] + threshold * r["scale"]
    lower = r["baseline"] - threshold * r["scale"]
    if (source[metric].dropna() >= 0).all():
        lower = lower.clip(lower=0)
    window = slice(lo, hi)
    actual = source.set_index("day")[metric].loc[window]

    fig = go.Figure()
    fig.add_scatter(x=lower.loc[window].index, y=lower.loc[window], mode="lines", line=dict(width=0),
                    hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=upper.loc[window].index, y=upper.loc[window], mode="lines", line=dict(width=0),
                    fill="tonexty", fillcolor="rgba(168,135,79,0.13)", name="Normal range", hoverinfo="skip")
    long_view = (hi - lo).days > 120  # on long views the expected line just adds noise; the band says enough
    fig.add_scatter(x=r.loc[window].index, y=r["baseline"].loc[window], mode="lines", name="Expected",
                    line=dict(color=ui.CHAMPAGNE, width=1.4, dash="dot"), visible="legendonly" if long_view else True,
                    hovertemplate="Expected %{y:,.2f}<extra></extra>")
    fig.add_scatter(x=actual.index, y=actual, mode="lines", name="Actual", line=dict(color=ui.INK, width=1.6),
                    hovertemplate="<b>%{x|%a %d %b %Y}</b><br>Actual %{y:,.2f}<extra></extra>")
    a = anomalies[(anomalies["metric"] == metric) & (anomalies["method"] == "seasonal")
                  & anomalies["day"].between(lo, hi)]
    for sev, (color, symbol) in ui.SEVERITY.items():
        s = a[a["severity"] == sev]
        if s.empty:
            continue
        fig.add_scatter(x=s["day"], y=s["actual"], mode="markers", name=sev,
                        marker=dict(color=color if symbol != "circle-open" else "#FFFFFF", symbol=symbol, size=11,
                                    line=dict(color="#FFFFFF" if symbol != "circle-open" else color, width=2)),
                        customdata=s[["deviation_pct", "score"]],
                        hovertemplate=f"<b>{sev} anomaly</b><br>%{{customdata[0]:+.0f}}% vs expected"
                                      "<br>score %{customdata[1]:+.1f}<extra></extra>")
    if highlight is not None:
        fig.add_vline(x=highlight, line=dict(color=ui.CHAMPAGNE, width=1, dash="dot"))
    fig.update_layout(hovermode="x unified")
    fig = ui.style_fig(fig, height)
    fig.update_layout(legend_traceorder="normal")
    return fig


def period_kpis(d: pd.DataFrame) -> dict:
    paid = d["orders"].sum() - d["canceled_orders"].sum()
    return {
        "orders": d["orders"].sum(),
        "revenue": d["revenue"].sum(),
        "aov": d["revenue"].sum() / paid if paid else float("nan"),
        "cancel": d["canceled_orders"].sum() / d["orders"].sum() * 100 if d["orders"].sum() else float("nan"),
        "late": d["late_deliveries"].sum() / d["delivered_orders"].sum() * 100
        if d["delivered_orders"].sum() else float("nan"),
    }


def delta(key: str, kind: str, good_when_up: bool | None):
    """Last 4 weeks of the period vs the 4 weeks before."""
    end = DAILY["day"].max()
    cur = DAILY[DAILY["day"] > end - pd.Timedelta(days=28)]
    prev = DAILY[(DAILY["day"] <= end - pd.Timedelta(days=28)) & (DAILY["day"] > end - pd.Timedelta(days=56))]
    if len(prev) < 28:
        return None, None
    c, p = period_kpis(cur)[key], period_kpis(prev)[key]
    if pd.isna(c) or pd.isna(p) or (kind == "pct" and p == 0):
        return None, None
    diff = (c - p) / p * 100 if kind == "pct" else c - p
    text = f"{'▲' if diff >= 0 else '▼'} {abs(diff):.1f}{'%' if kind == 'pct' else ' pts'}"
    good = None if good_when_up is None or abs(diff) < 0.05 else (diff > 0) == good_when_up
    return text, good


def weekly(fn) -> list[float]:
    return [fn(g) for _, g in DAILY.groupby(pd.Grouper(key="day", freq="W")) if len(g) >= 4][-40:]


# ------------------------------------------------------------------ pages
def overview():
    ui.hero("Olist · Brazilian e-commerce · daily monitoring",
            "Anomaly overview",
            "Seven business KPIs computed in SQL from ~100k real marketplace orders, checked every day "
            "against what is normal for that weekday.")

    k = period_kpis(DAILY)
    anomalous_days = {i["day"] for i in INSIGHTS}
    items = []
    for label, key, value, kind, up_good, fn in [
        ("Orders", "orders", f"{k['orders']:,.0f}", "pct", True, lambda g: g["orders"].sum()),
        ("Revenue", "revenue", f"R$ {k['revenue'] / 1e6:,.2f}M", "pct", True, lambda g: g["revenue"].sum()),
        ("Average order value", "aov", f"R$ {k['aov']:,.0f}", "pct", None, lambda g: period_kpis(g)["aov"]),
        ("Cancellation rate", "cancel", f"{k['cancel']:.2f}%", "pts", False, lambda g: period_kpis(g)["cancel"]),
        ("Late delivery rate", "late", f"{k['late']:.1f}%", "pts", False, lambda g: period_kpis(g)["late"]),
    ]:
        d_text, d_good = delta(key, kind, up_good)
        items.append({"label": label, "value": value, "delta": d_text, "good": d_good,
                      "delta_note": "vs prior 4 weeks" if d_text else "", "spark": ui.sparkline(weekly(fn))})
    items.append({"label": "Anomalous days", "value": f"{len(anomalous_days)}",
                  "delta_note": f"{len(anomalous_days) / max(len(DAILY), 1) * 100:.0f}% of days in period",
                  "spark": ui.sparkline(weekly(lambda g: sum(d.strftime('%Y-%m-%d') in anomalous_days
                                                             for d in g['day'])), color=ui.SEVERITY['Critical'][0])})
    ui.kpi_grid(items)

    with ui.card("trend"):
        left, right = st.columns([3, 1.2], vertical_alignment="bottom")
        with right:
            metric = st.selectbox("Metric", list(METRICS), format_func=LABELS.get, label_visibility="collapsed")
        with left:
            ui.card_header(f"{LABELS[metric]} over time",
                           "Shaded band = normal range for that weekday · markers = flagged days by severity")
        st.plotly_chart(kpi_chart(metric, START, END), width="stretch", config=CHART_CONFIG)

    c1, c2 = st.columns([1.6, 1], gap="medium")
    with c1, ui.card("alerts"):
        ui.card_header("Most significant days", "Ranked by how far the day was from normal")
        rows = []
        for i in INSIGHTS[:5]:
            d = pd.Timestamp(i["day"])
            note = f'<div class="alert-note">{ui.esc(i["calendar"])}</div>' if i["calendar"] else ""
            rows.append(f'<div class="alert"><div class="alert-date"><span class="d">{d:%d}</span>'
                        f'<span class="m">{d:%b %Y}</span></div><div>{ui.pill(i["severity"])}'
                        f'<div class="alert-head">{ui.esc(i["headline"])}</div>{note}</div></div>')
        st.markdown("".join(rows) or '<p class="card-sub">No anomalies in this period.</p>', unsafe_allow_html=True)
    with c2, ui.card("bymetric"):
        ui.card_header("Where anomalies appear", "Flagged days per KPI (seasonal detector)")
        s = ANOM[ANOM["method"] == "seasonal"].groupby("metric")["day"].nunique().reindex(list(METRICS)).fillna(0)
        s = s.sort_values()
        fig = go.Figure(go.Bar(x=s.values, y=[LABELS[m] for m in s.index], orientation="h",
                               marker=dict(color=ui.SAPPHIRE, cornerradius=4), text=s.astype(int).values,
                               textposition="outside", textfont=dict(color=ui.INK2, size=11),
                               hovertemplate="%{y}: %{x} days<extra></extra>"))
        fig.update_xaxes(showticklabels=False, range=[0, max(s.max() * 1.18, 1)])
        st.plotly_chart(ui.style_fig(fig, 420, legend=False), width="stretch", config=CHART_CONFIG)
    ui.footer()


def anomalies_page():
    ui.hero("Detector output", "All anomalies",
            "Every flag raised in the selected period. Filter by detector, severity and KPI, then export.")
    with ui.card("filters"):
        c1, c2 = st.columns([1.3, 1])
        methods = c1.pills("Detector", ["seasonal", "isolation_forest", "zscore"], selection_mode="multi",
                           default=["seasonal", "isolation_forest"], format_func=METHOD_NAMES.get) or []
        severities = c2.pills("Severity", list(ui.SEVERITY), selection_mode="multi",
                              default=list(ui.SEVERITY)) or []
        metrics = st.pills("KPI", list(METRICS), selection_mode="multi", default=list(METRICS),
                           format_func=LABELS.get) or []
        harmful_only = st.toggle("Only bad-direction moves (e.g. orders down, cancellations up)")

    f = ANOM[ANOM["method"].isin(methods) & ANOM["severity"].isin(severities) & ANOM["metric"].isin(metrics)]
    if harmful_only:
        f = f[f["harmful"]]

    ui.kpi_grid([
        {"label": "Flags", "value": f"{len(f):,}", "delta_note": "rows matching the filters"},
        {"label": "Days affected", "value": f"{f['day'].nunique():,}", "delta_note": f"of {len(DAILY):,} days"},
        {"label": "Critical or high", "value": f"{f['severity'].isin(['Critical', 'High']).sum():,}",
         "delta_note": "score ≥ 8"},
        {"label": "Bad direction", "value": f"{int(f['harmful'].sum()):,}", "delta_note": "hurt the business"},
    ])

    if not f.empty:
        monthly = (f.assign(month=f["day"].dt.to_period("M").dt.to_timestamp())
                   .groupby(["month", "severity"])["day"].nunique().unstack(fill_value=0))
        with ui.card("monthly"):
            ui.card_header("Anomalous days per month", "Stacked by severity")
            fig = go.Figure()
            for sev in ["Critical", "High", "Medium", "Low"]:
                if sev in monthly:
                    fig.add_bar(x=monthly.index, y=monthly[sev], name=sev,
                                marker=dict(color=ui.SEVERITY[sev][0], line=dict(color="#FFFFFF", width=1.5)),
                                hovertemplate="%{x|%b %Y}: %{y} " + sev.lower() + " days<extra></extra>")
            fig.update_layout(barmode="stack", bargap=0.35)
            st.plotly_chart(ui.style_fig(fig, 300), width="stretch", config=CHART_CONFIG)

    with ui.card("table"):
        ui.card_header("Flag detail", "Expected = same weekday, previous four weeks")
        show = f.assign(metric=f["metric"].map(LABELS), method=f["method"].map(METHOD_NAMES),
                        day=f["day"].dt.date)[["day", "metric", "method", "actual", "baseline", "deviation_pct",
                                               "score", "severity", "harmful"]]
        st.dataframe(show.sort_values(["day", "metric"], ascending=[False, True]), width="stretch", height=420,
                     hide_index=True, column_config={
                         "day": st.column_config.DateColumn("Date", format="DD MMM YYYY"),
                         "metric": "KPI", "method": "Detector",
                         "actual": st.column_config.NumberColumn("Actual", format="%.2f"),
                         "baseline": st.column_config.NumberColumn("Expected", format="%.2f"),
                         "deviation_pct": st.column_config.NumberColumn("vs expected", format="%+.1f%%"),
                         "score": st.column_config.NumberColumn("Score", format="%+.1f"),
                         "severity": "Severity",
                         "harmful": st.column_config.CheckboxColumn("Bad direction")})
        st.download_button("Download CSV", show.to_csv(index=False), "anomalies.csv", "text/csv")
    render_alert_card(INSIGHTS, "Olist e-commerce KPIs", "olist", default_window="All")
    ui.footer()


def render_brief(pick: dict, directions: dict, prefix: str, daily: pd.DataFrame | None = None,
                 anomalies: pd.DataFrame | None = None, threshold: float = SEASONAL_THRESHOLD,
                 currency: str = "R$") -> None:
    """One insight brief: headline card, what changed, where to look next, context chart."""
    d = pd.Timestamp(pick["day"])
    with ui.card(f"{prefix}_brief"):
        methods = " · ".join(METHOD_NAMES[m] for m in pick["methods"])
        st.markdown(f'{ui.pill(pick["severity"])} <span class="meta">&nbsp; {d:%A, %d %B %Y} · score '
                    f'{pick["max_abs_score"]:.1f} · detected by {ui.esc(methods)}</span>'
                    f'<div class="big-headline">{ui.esc(pick["headline"])}</div>', unsafe_allow_html=True)
        if pick["calendar"]:
            st.markdown(f'<div class="banner">◆ &nbsp;{ui.esc(pick["calendar"])}</div>', unsafe_allow_html=True)

    left, right = st.columns([1.15, 1], gap="medium")
    with left, ui.card(f"{prefix}_changed"):
        ui.card_header("What changed", f"Compared with a typical {d:%A} over the previous four weeks")
        rows = []
        for c in pick["what_changed"]:
            cls = "bad" if c["harmful"] and directions.get(c["metric"], "down") != "both" else \
                ("neutral" if directions.get(c["metric"], "down") == "both" else "good")
            arrow = "▲" if c["direction"] == "up" else "▼"
            chg = change_text(c["metric"], c["actual"], c["baseline"], c["deviation_pct"]).lstrip("+-")
            rows.append(f'<div class="chg"><div class="chg-label">{ui.esc(c["label"])}</div>'
                        f'<div class="chg-actual">{ui.esc(fmt(c["metric"], c["actual"], currency))}</div>'
                        f'<div class="chg-exp">typical {ui.esc(fmt(c["metric"], c["baseline"], currency))}</div>'
                        f'<span class="chip {cls}">{arrow} {ui.esc(chg)}</span></div>')
        st.markdown("".join(rows), unsafe_allow_html=True)
        for o in pick["observations"]:
            st.markdown(f'<div class="obs">{ui.esc(o)}</div>', unsafe_allow_html=True)

    with right, ui.card(f"{prefix}_next"):
        ui.card_header("Where to look next", "Possible areas to investigate, not confirmed causes")
        st.markdown("".join(f'<span class="soft-chip">{ui.esc(x)}</span>' for x in pick["investigate"])
                    + f'<div class="disclaimer">{ui.esc(pick["disclaimer"])}</div>', unsafe_allow_html=True)
        if pick["category_drivers"]:
            drivers = pd.DataFrame(pick["category_drivers"])
            unit = "orders" if pick["lead_metric"] == "orders" else "revenue, R$"
            st.markdown(f'<p class="card-title" style="font-size:1.15rem;margin-top:1rem">Categories that moved most</p>'
                        f'<p class="card-sub">Change vs. normal ({unit})</p>', unsafe_allow_html=True)
            fig = go.Figure(go.Bar(
                x=drivers["change"], y=drivers["category"].str.replace("_", " ").str.capitalize(), orientation="h",
                marker=dict(color=[ui.SAPPHIRE if v >= 0 else ui.GOLD for v in drivers["change"]], cornerradius=4),
                text=[f"{v:+,.0f}" for v in drivers["change"]], textposition="outside",
                textfont=dict(color=ui.INK2, size=11), customdata=drivers[["actual", "baseline"]],
                hovertemplate="%{y}<br>%{customdata[0]:,.0f} vs normal %{customdata[1]:,.0f}<extra></extra>"))
            fig.update_yaxes(autorange="reversed")
            lo, hi = drivers["change"].min(), drivers["change"].max()
            fig.update_xaxes(range=[min(0, lo * 1.4), max(0, hi * 1.4)], showticklabels=False)
            st.plotly_chart(ui.style_fig(fig, 190, legend=False), width="stretch", config=CHART_CONFIG)

    with ui.card(f"{prefix}_context"):
        m = pick["lead_metric"]
        lead_label = next((c["label"] for c in pick["what_changed"] if c["metric"] == m), m)
        ui.card_header(f"{lead_label} around this day", "Six weeks before and two weeks after")
        st.plotly_chart(kpi_chart(m, d - pd.Timedelta(days=42), d + pd.Timedelta(days=14), 340, highlight=d,
                                  daily=daily, anomalies=anomalies, threshold=threshold),
                        width="stretch", config=CHART_CONFIG)


def insights_page():
    ui.hero("Explanations", "Insight briefs",
            "One brief per anomalous day: what changed, what moved with it and where to look next. "
            "Every statement comes from the data; possible causes are suggestions, never conclusions.")
    if not INSIGHTS:
        st.info("No anomalies in this period.")
        return

    c1, c2, c3 = st.columns([3, 1.1, 1.1], vertical_alignment="bottom")
    with c2:
        order = st.segmented_control("Sort", ["Severity", "Date"], default="Severity") or "Severity"
    with c3:
        only_bad = st.toggle("Bad-direction only", value=True)
    pool = [i for i in INSIGHTS if i["harmful"] or not only_bad]
    pool = sorted(pool, key=(lambda i: -i["max_abs_score"]) if order == "Severity" else (lambda i: i["day"]),
                  reverse=order == "Date")
    if not pool:
        st.info("Nothing matches these filters.")
        return
    with c1:
        pick = st.selectbox("Day", pool, format_func=lambda i: f"{i['day']} · {i['severity']} · {i['headline']}")

    render_brief(pick, METRICS, "ins")
    ui.footer()


def evaluation_page():
    ui.hero("Validation", "How accurate is it?",
            "Real data has no answer key, so the detectors were tested on synthetic data shaped like Olist "
            "(same growth, weekly cycle and noise) with anomalies planted on known dates.")
    if EVALUATION is None:
        st.warning("Run `python -m src.evaluate` first.")
        return

    with ui.card("protocol"):
        ui.card_header("Test protocol", "Built to avoid the usual ways evaluations flatter a model")
        st.markdown(
            '<div class="stat-row">'
            '<div class="stat"><b>10</b><span>random datasets, results averaged</span></div>'
            '<div class="stat"><b>36</b><span>planted anomalies each, 7 types</span></div>'
            '<div class="stat"><b>60 / 40</b><span>chronological train / test split</span></div>'
            '<div class="stat"><b>0</b><span>thresholds tuned on test data</span></div></div>',
            unsafe_allow_html=True)

    summary = pd.DataFrame(EVALUATION["summary"])
    level = st.segmented_control("Scoring level", ["Day", "Metric"], default="Day",
                                 help="Day: was the anomalous day alerted? Metric: was the right KPI flagged?") or "Day"
    s = summary[summary["level"] == level.lower().replace("metric", "pair")].set_index("method") \
        .loc[["zscore", "seasonal", "isolation_forest", "combined"]]

    cards = []
    for method, row in s.iterrows():
        main = method == "seasonal"
        cards.append(
            f'<div class="method{" main" if main else ""}">{"<span class=tag>Main detector</span>" if main else ""}'
            f'<div class="method-name">{ui.esc(METHOD_NAMES[method])}{" (baseline)" if method == "zscore" else ""}</div>'
            f'<div class="method-f1">{row["f1"]:.2f}<small>F1</small></div>'
            f'<div class="method-stats"><span>Precision {row["precision"]:.2f}</span>'
            f'<span>Recall {row["recall"]:.2f}</span><span>False alarms {row["fpr"] * 100:.1f}%</span></div></div>')
    st.markdown(f'<div class="method-grid">{"".join(cards)}</div>', unsafe_allow_html=True)

    with ui.card("scores"):
        ui.card_header("Test-period scores", "Mean of 10 datasets · whiskers show ± one standard deviation")
        fig = go.Figure()
        for name, color in [("precision", ui.SAPPHIRE), ("recall", ui.GOLD), ("f1", ui.JADE)]:
            fig.add_bar(x=[METHOD_NAMES[m] for m in s.index], y=s[name], name="F1" if name == "f1" else name.capitalize(),
                        marker=dict(color=color, cornerradius=4, line=dict(color="#FFFFFF", width=2)),
                        error_y=dict(type="data", array=s[f"{name}_std"], color=ui.INK3, thickness=1.2, width=4),
                        hovertemplate="%{x}<br>" + name + " %{y:.3f}<extra></extra>")
        fig.update_layout(barmode="group", bargap=0.32, bargroupgap=0.06)
        fig.update_yaxes(range=[0, 1.02], tickformat=".1f")
        st.plotly_chart(ui.style_fig(fig, 360), width="stretch", config=CHART_CONFIG)

    c1, c2 = st.columns([1.2, 1], gap="medium")
    with c1, ui.card("types"):
        ui.card_header("Catch rate by anomaly type", "Share of planted events detected in the test period")
        rt = pd.DataFrame(EVALUATION["recall_by_type"]).set_index("type")[["zscore", "seasonal", "isolation_forest",
                                                                         "combined"]]
        rt.columns = ["Z-score", "Seasonal", "Isolation<br>Forest", "Combined"]
        rt.index = rt.index.str.replace("_", " ").str.capitalize()
        heat = go.Figure(go.Heatmap(
            z=rt.values, x=rt.columns, y=rt.index, zmin=0, zmax=1, xgap=3, ygap=3, showscale=False,
            colorscale=[[0, "#FBF8F2"], [0.5, "#E3CFA6"], [1, "#B48A45"]],
            text=rt.map(lambda v: f"{v:.0%}").values, texttemplate="%{text}",
            textfont=dict(color=ui.INK, size=12),
            hovertemplate="%{y} · %{x}: %{z:.0%} caught<extra></extra>"))
        heat = ui.style_fig(heat, 340, legend=False)
        heat.update_xaxes(side="top", ticks="", tickangle=0, tickfont=dict(size=10.5, color=ui.INK2), linecolor="rgba(0,0,0,0)")
        heat.update_yaxes(autorange="reversed", tickfont=dict(color=ui.INK2))
        st.plotly_chart(heat, width="stretch", config=CHART_CONFIG)

    with c2, ui.card("sweep"):
        ui.card_header("Choosing the threshold", "Seasonal detector, training period only")
        sweep = pd.DataFrame(EVALUATION["threshold_sweep_train"])
        sw = go.Figure()
        for name, color in [("precision", ui.SAPPHIRE), ("recall", ui.GOLD), ("f1", ui.JADE)]:
            sw.add_scatter(x=sweep["threshold"], y=sweep[name], name="F1" if name == "f1" else name.capitalize(),
                           mode="lines+markers", line=dict(color=color, width=2),
                           marker=dict(size=8, line=dict(color="#FFFFFF", width=2)))
        sw.add_vline(x=SEASONAL_THRESHOLD, line=dict(color=ui.CHAMPAGNE, dash="dot", width=1.2),
                     annotation_text="chosen 3.5", annotation_position="bottom right",
                     annotation_font=dict(color=ui.CHAMPAGNE, size=11))
        sw.update_layout(hovermode="x unified")
        sw.update_xaxes(title=dict(text="score threshold", font=dict(color=ui.INK3, size=11)))
        st.plotly_chart(ui.style_fig(sw, 340), width="stretch", config=CHART_CONFIG)

    with ui.card("read"):
        ui.card_header("Reading the results")
        st.markdown(
            "- **Global z-score** compares every day with one average, so business growth and the weekly cycle "
            "become false alarms, and it misses every order drop.\n"
            "- **Seasonal robust score** compares each day with the same weekday in recent weeks. It has the best "
            "F1 and the fewest false alarms, so it drives the alerts.\n"
            "- **Isolation Forest** reads all KPIs together. It catches moderate drops that move several KPIs at "
            "once, at the cost of more false alarms.\n"
            "- **Limitation:** synthetic data approximates reality. These numbers compare methods; they do not "
            "guarantee accuracy on live data.")
        with st.expander("Table view"):
            st.dataframe(summary.drop(columns="method"), hide_index=True, width="stretch")
    ui.footer()


def app_secrets() -> dict:
    try:
        return {k: dict(v) if hasattr(v, "items") else v for k, v in st.secrets.items()}
    except Exception:  # no secrets file: alerts can still be previewed, just not sent
        return {}


MAX_SENDS_PER_SESSION = 5


def render_alert_card(insights: list[dict], source: str, prefix: str, default_window: str = "Last 30 days") -> None:
    """Preview and send an email alert for the selected anomalies."""
    secrets = app_secrets()
    smtp = alerts.load_smtp_config(secrets)
    alert_cfg = secrets.get("alerts", {})
    with ui.card(f"{prefix}_email"):
        ui.card_header("Email alert", "Send the unusual days to your inbox or your team")
        c1, c2, c3 = st.columns([1.1, 1.1, 1], gap="medium")
        min_sev = c1.segmented_control("Minimum severity", ["Medium", "High", "Critical"], default="High",
                                       key=f"{prefix}_sev") or "High"
        window = c2.segmented_control("Window", ["Last 7 days", "Last 30 days", "All"], default=default_window,
                                      key=f"{prefix}_win") or default_window
        with c3:
            st.write("")
            harmful_only = st.toggle("Bad-direction only", value=True, key=f"{prefix}_harm")
        days = {"Last 7 days": 7, "Last 30 days": 30, "All": None}[window]
        picked = alerts.select_alerts(insights, min_sev, days, harmful_only)
        end = max(pd.Timestamp(i["day"]) for i in insights) if insights else None
        period = (f"{window} of data" + (f", to {end:%d %b %Y}" if end is not None else "")
                  + f" · severity {min_sev} and above")
        subject, text, html_doc = alerts.build_email(picked, source, period, alert_cfg.get("dashboard_url"))

        st.markdown(f'<p class="card-sub" style="margin-top:.4rem"><b style="color:{ui.INK}">{len(picked)}</b> '
                    f'day{"s" if len(picked) != 1 else ""} match · subject: “{ui.esc(subject)}”</p>',
                    unsafe_allow_html=True)
        with st.expander("Preview the email"):
            st.html(html_doc)

        r1, r2 = st.columns([2.2, 1], vertical_alignment="bottom", gap="medium")
        to = r1.text_input("Send to", placeholder="you@example.com, team@example.com", key=f"{prefix}_to")
        code = ""
        if alert_cfg.get("access_code"):
            code = r2.text_input("Access code", type="password", key=f"{prefix}_code",
                                 help="Set by the owner, so a public dashboard can't be used to send spam")
        send = st.button("Send alert email", type="primary", disabled=smtp is None or not picked,
                         key=f"{prefix}_send")
        if smtp is None:
            st.caption("Sending is switched off until mail settings are added to `.streamlit/secrets.toml` "
                       "(see README → Email alerts). You can still preview the email above.")
        elif not picked:
            st.caption("Nothing matches these settings, so there is nothing to send.")

        if send:
            sent = st.session_state.get("alerts_sent", 0)
            try:
                recipients = alerts.parse_recipients(to)
            except ValueError as exc:
                st.error(str(exc))
                return
            if alert_cfg.get("access_code") and code != alert_cfg["access_code"]:
                st.error("Wrong access code.")
                return
            if sent >= MAX_SENDS_PER_SESSION:
                st.error(f"Limit of {MAX_SENDS_PER_SESSION} emails per session reached.")
                return
            try:
                with st.spinner("Sending…"):
                    alerts.send_email(smtp, recipients, subject, text, html_doc)
            except Exception as exc:  # SMTP errors come in many types; show a readable message
                st.error(alerts.friendly_error(exc))
                return
            st.session_state["alerts_sent"] = sent + 1
            st.success(f"Alert sent to {', '.join(recipients)}.")


@st.cache_data
def get_sample() -> pd.DataFrame:
    return upload.sample_csv()


BAD_WHEN_LABELS = {"down": "Falls", "up": "Rises", "both": "Either way"}
BAD_WHEN_KEYS = {v: k for k, v in BAD_WHEN_LABELS.items()}
CURRENCIES = ["₹", "$", "€", "£", "R$", "None"]


def read_csv(file) -> pd.DataFrame:
    try:
        return pd.read_csv(file, sep=None, engine="python", encoding="utf-8-sig")
    except UnicodeDecodeError:
        file.seek(0)
        return pd.read_csv(file, sep=None, engine="python", encoding="latin-1")


def upload_page():
    ui.hero("Bring your own data", "Analyse your own store",
            "Upload a CSV of daily metrics from any shop, app or business. The same detectors learn what is "
            "normal for each weekday, then flag and explain the days that break the pattern.")

    with ui.card("up_source"):
        ui.card_header("1 · Choose your data",
                       "A CSV with a date column and one or more numeric columns · at least 60 days · "
                       "processed in memory for your session only, never stored")
        c1, c2 = st.columns([2.2, 1], gap="medium", vertical_alignment="center")
        with c1:
            file = st.file_uploader("CSV file", type=["csv", "txt"], label_visibility="collapsed")
        with c2:
            if st.button("◆  Try the sample store", width="stretch", type="primary"):
                st.session_state["up_use_sample"] = True
                st.session_state.pop("up_result", None)
            st.download_button("Download sample CSV", get_sample().to_csv(index=False),
                               "sample_store_metrics.csv", "text/csv", width="stretch")

    if file is not None:
        try:
            raw, source = read_csv(file), file.name
        except Exception as exc:  # pandas raises many error types for malformed files
            st.error(f"Couldn't read this file as CSV: {exc}")
            return
        st.session_state["up_use_sample"] = False
    elif st.session_state.get("up_use_sample"):
        raw, source = get_sample(), "sample_store_metrics.csv"
    else:
        with ui.card("up_howto"):
            ui.card_header("What your file should look like", "Column names can be anything; you map them next")
            st.dataframe(get_sample().head(5), hide_index=True, width="stretch")
            st.markdown(
                '<div class="stat-row">'
                '<div class="stat"><b>Date</b><span>one column, any common format (2025-01-31, 31/01/2025…)</span></div>'
                '<div class="stat"><b>Metrics</b><span>orders, revenue, sign-ups, tickets… any numbers per day</span></div>'
                '<div class="stat"><b>Rows</b><span>one per day; several per day are combined automatically</span></div>'
                '</div>', unsafe_allow_html=True)
        ui.footer()
        return

    if raw.empty or raw.shape[1] < 2:
        st.error("The file needs a date column and at least one numeric column.")
        return

    # ---- step 2: map columns
    with ui.card("up_map"):
        ui.card_header("2 · Map your columns", f"{source} · {len(raw):,} rows · {raw.shape[1]} columns")
        with st.expander("Preview the file"):
            st.dataframe(raw.head(10), hide_index=True, width="stretch")
        cols = upload.date_columns(raw)
        if not cols:
            st.error("No column with dates was found. The file needs one column like 2025-01-31 or 31/01/2025.")
            return
        date_col = st.selectbox("Date column", cols, index=0,
                                help="Only columns that contain dates are listed")
        specs = upload.default_specs(raw, date_col)
        if specs.empty:
            st.error("No numeric columns found besides the date column.")
            return
        specs["bad_when"] = specs["bad_when"].map(BAD_WHEN_LABELS)
        st.markdown('<p class="card-sub">Tick the metrics to monitor, name them, and say which direction is bad '
                    'for your business. Known KPI types get tuned settings and investigation hints.</p>',
                    unsafe_allow_html=True)
        edited = st.data_editor(
            specs, hide_index=True, width="stretch", key=f"up_specs_{source}_{date_col}",
            column_config={
                "monitor": st.column_config.CheckboxColumn("Monitor", width="small"),
                "column": st.column_config.TextColumn("Column in file", disabled=True),
                "name": st.column_config.TextColumn("Display name"),
                "kpi_type": st.column_config.SelectboxColumn("KPI type", options=list(upload.KPI_TYPES.values()),
                                                             required=True),
                "bad_when": st.column_config.SelectboxColumn("Bad when it…", options=list(BAD_WHEN_KEYS),
                                                             required=True),
            })

        o1, o2, o3, o4 = st.columns([1.6, 1, 1, 1], gap="medium")
        threshold = o1.select_slider(
            "Sensitivity", options=[5.0, 4.5, 4.0, 3.5, 3.0], value=3.5,
            format_func=lambda v: {5.0: "Fewer alerts", 3.5: "Balanced", 3.0: "More alerts"}.get(v, f"{v}"),
            help="Score threshold: how many 'normal-noise units' a day must be away from its weekday baseline")
        currency = o2.selectbox("Currency", CURRENCIES, index=0)
        with o3:
            st.write("")
            missing_zero = st.toggle("Missing days = 0", help="Off: days absent from the file are left as gaps")
        with o4:
            st.write("")
            use_forest = st.toggle("Multivariate check", value=True,
                                   help="Isolation Forest across all metrics (needs 2+ metrics and 90+ days)")
        run = st.button("Analyse data  →", type="primary")

    if run:
        specs_in = edited.assign(bad_when=edited["bad_when"].map(BAD_WHEN_KEYS))
        try:
            daily, labels, directions, notes = upload.prepare(raw, date_col, specs_in, missing_zero)
        except ValueError as exc:
            st.error(str(exc))
            return
        with st.spinner("Learning each weekday's normal range…"):
            anomalies = upload.analyse(daily, directions, threshold, use_forest)
            cur = "" if currency == "None" else currency
            insights = explain_all(anomalies, labels=labels, use_calendar=False, currency=cur)
        st.session_state["up_result"] = dict(daily=daily, labels=labels, directions=directions, notes=notes,
                                             anomalies=anomalies, insights=insights, threshold=threshold,
                                             currency=cur, source=source)

    res = st.session_state.get("up_result")
    if not res or res["source"] != source:
        ui.footer()
        return

    # ---- step 3: results
    daily, labels, directions = res["daily"], res["labels"], res["directions"]
    anomalies, insights = res["anomalies"], res["insights"]
    st.markdown('<div class="hero" style="padding:1.6rem 0 0.8rem"><div class="eyebrow">3 · Results</div>'
                f'<h1 style="font-size:2.3rem !important">{len(insights)} unusual day{"s" if len(insights) != 1 else ""} '
                'found</h1></div>', unsafe_allow_html=True)
    for n in res["notes"]:
        st.caption(f"ℹ️ {n}")
    days = len(daily)
    ui.kpi_grid([
        {"label": "Days analysed", "value": f"{days:,}",
         "delta_note": f"{daily['day'].min():%d %b %Y} – {daily['day'].max():%d %b %Y}"},
        {"label": "Metrics monitored", "value": f"{len(labels)}", "delta_note": ", ".join(list(labels.values())[:3])
         + ("…" if len(labels) > 3 else "")},
        {"label": "Anomalous days", "value": f"{len(insights)}",
         "delta_note": f"{len(insights) / max(days, 1) * 100:.1f}% of days"},
        {"label": "Critical or high", "value": f"{sum(i['severity'] in ('Critical', 'High') for i in insights)}",
         "delta_note": "score ≥ 8"},
    ])

    with ui.card("up_trend"):
        left, right = st.columns([3, 1.3], vertical_alignment="bottom")
        with right:
            metric = st.selectbox("Metric", list(labels), format_func=labels.get, label_visibility="collapsed",
                                  key="up_metric")
        with left:
            ui.card_header(f"{labels[metric]} over time", "Shaded band = normal range for that weekday")
        st.plotly_chart(kpi_chart(metric, daily["day"].min(), daily["day"].max(), daily=daily, anomalies=anomalies,
                                  threshold=res["threshold"]), width="stretch", config=CHART_CONFIG)

    if not insights:
        st.success("No day broke its weekday pattern at this sensitivity. Try 'More alerts' to look closer.")
        ui.footer()
        return

    with ui.card("up_alerts"):
        ui.card_header("Most significant days", "Ranked by how far the day was from normal")
        rows = []
        for i in insights[:6]:
            d = pd.Timestamp(i["day"])
            rows.append(f'<div class="alert"><div class="alert-date"><span class="d">{d:%d}</span>'
                        f'<span class="m">{d:%b %Y}</span></div><div>{ui.pill(i["severity"])}'
                        f'<div class="alert-head">{ui.esc(i["headline"])}</div></div></div>')
        st.markdown("".join(rows), unsafe_allow_html=True)

    st.markdown('<p class="card-title" style="margin:1.2rem 0 0.4rem">Insight brief</p>', unsafe_allow_html=True)
    pick = st.selectbox("Day", insights, key="up_pick",
                        format_func=lambda i: f"{i['day']} · {i['severity']} · {i['headline']}")
    render_brief(pick, directions, "up", daily=daily, anomalies=anomalies, threshold=res["threshold"],
                 currency=res["currency"])

    with ui.card("up_table"):
        ui.card_header("All flags", "Download to share or investigate further")
        show = anomalies.assign(metric=anomalies["metric"].map(labels), method=anomalies["method"].map(METHOD_NAMES),
                                day=anomalies["day"].dt.date)[["day", "metric", "method", "actual", "baseline",
                                                               "deviation_pct", "score", "severity", "harmful"]]
        st.dataframe(show, hide_index=True, width="stretch", height=320, column_config={
            "day": st.column_config.DateColumn("Date", format="DD MMM YYYY"), "metric": "Metric",
            "method": "Detector", "actual": st.column_config.NumberColumn("Actual", format="%.2f"),
            "baseline": st.column_config.NumberColumn("Expected", format="%.2f"),
            "deviation_pct": st.column_config.NumberColumn("vs expected", format="%+.1f%%"),
            "score": st.column_config.NumberColumn("Score", format="%+.1f"), "severity": "Severity",
            "harmful": st.column_config.CheckboxColumn("Bad direction")})
        st.download_button("Download results CSV", show.to_csv(index=False), "anomaly_results.csv", "text/csv")
    render_alert_card(insights, source, "up")
    ui.footer()


nav = st.navigation([
    st.Page(overview, title="Overview", default=True),
    st.Page(anomalies_page, title="Anomalies", url_path="anomalies"),
    st.Page(insights_page, title="Insights", url_path="insights"),
    st.Page(evaluation_page, title="Model evaluation", url_path="evaluation"),
    st.Page(upload_page, title="Upload data", url_path="upload"),
], position="top")

# ------------------------------------------------------------------ sidebar
START, END = DAILY_ALL["day"].min(), DAILY_ALL["day"].max()
with st.sidebar:
    if nav.title == "Upload data":
        st.markdown('<div class="brand">KPI Anomaly<br>Detector</div><div class="brand-sub">Your data</div>'
                    '<div class="side-note">Uploaded files stay in memory for this session only and are never '
                    'stored.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="brand">KPI Anomaly<br>Detector</div>'
                    '<div class="brand-sub">Olist · Brazil · 2017–2018</div>', unsafe_allow_html=True)
        dmin, dmax = DAILY_ALL["day"].min().date(), DAILY_ALL["day"].max().date()
        rng = st.date_input("Period", (dmin, dmax), min_value=dmin, max_value=dmax, format="DD/MM/YYYY")
        if len(rng) == 2:
            START, END = pd.Timestamp(rng[0]), pd.Timestamp(rng[1])
        st.markdown(
            '<div class="side-note">Each day is compared with the <b>same weekday over the previous four weeks</b>. '
            'Days far outside that normal range are flagged, scored for severity and explained.<br><br>'
            '<a href="https://github.com/txnnmxy/AI_Anomaly_Detection_Agent">View source on GitHub →</a></div>',
            unsafe_allow_html=True)

DAILY = DAILY_ALL[DAILY_ALL["day"].between(START, END)]
ANOM = ANOM_ALL[ANOM_ALL["day"].between(START, END)]
INSIGHTS = [i for i in INSIGHTS_ALL if START <= pd.Timestamp(i["day"]) <= END]
PERIOD = f"{START:%d %b %Y} – {END:%d %b %Y}"


nav.run()
