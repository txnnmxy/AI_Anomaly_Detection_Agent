"""Design system for the dashboard: ivory/white surfaces, serif display type, champagne accents.

Chart colours are jewel tones validated for colour-blind separation (sapphire, gold, jade);
severity uses fixed status colours that always come with a shape or a text label.
"""
from __future__ import annotations

import html

import numpy as np
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------- tokens
IVORY, PAPER, LINE = "#F6F4EF", "#FFFFFF", "#E8E3D9"
INK, INK2, INK3 = "#1C1A17", "#6B665D", "#A49E93"
CHAMPAGNE, CHAMPAGNE_SOFT = "#A8874F", "#F1E9D9"
SAPPHIRE, GOLD, JADE = "#2F5FA3", "#C68A1E", "#1F9585"   # validated categorical slots
GOOD, BAD = "#3D7A55", "#B03A2E"
SEVERITY = {  # colour, plotly marker, css class
    "Critical": ("#B03A2E", "diamond"),
    "High": ("#D0833A", "triangle-up"),
    "Medium": ("#C9A64E", "circle"),
    "Low": ("#B4AEA3", "circle-open"),
}
FONT = "Inter, system-ui, 'Segoe UI', sans-serif"

CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@500;600;700&family=Inter:wght@300;400;500;600&display=swap');

html, body, .stApp, [data-testid="stMarkdownContainer"], input, textarea, button, select {{
  font-family: {FONT};
}}
.stApp {{
  background:
    radial-gradient(1100px 520px at 0% -8%, #FFFFFF 0%, rgba(255,255,255,0) 60%),
    radial-gradient(900px 480px at 100% 0%, #FBF8F1 0%, rgba(251,248,241,0) 55%),
    {IVORY};
  color: {INK};
}}
header[data-testid="stHeader"] {{ background: rgba(246,244,239,0.82); backdrop-filter: blur(10px);
  border-bottom: 1px solid {LINE}; }}
[data-testid="stAppDeployButton"], footer {{ display: none !important; }}
.block-container {{ padding-top: 4.2rem; padding-bottom: 4rem; max-width: 1240px; }}

h1, h2, h3, h4 {{ font-family: 'Cormorant Garamond', Georgia, serif !important; color: {INK};
  letter-spacing: 0.2px; }}

/* sidebar */
section[data-testid="stSidebar"] {{ background: #FBFAF6; border-right: 1px solid {LINE}; }}
section[data-testid="stSidebar"] .brand {{ font-family: 'Cormorant Garamond', serif; font-size: 1.65rem;
  font-weight: 600; line-height: 1.1; color: {INK}; margin: 0.2rem 0 0.2rem; }}
section[data-testid="stSidebar"] .brand-sub {{ color: {INK3}; font-size: 0.78rem; letter-spacing: 0.14em;
  text-transform: uppercase; margin-bottom: 1.4rem; }}
.side-note {{ color: {INK2}; font-size: 0.82rem; line-height: 1.55; border-top: 1px solid {LINE};
  padding-top: 1rem; margin-top: 1.2rem; }}
.side-note a {{ color: {CHAMPAGNE}; text-decoration: none; border-bottom: 1px solid {CHAMPAGNE_SOFT}; }}

/* hero */
.hero {{ padding: 0.6rem 0 1.6rem; }}
.eyebrow {{ color: {CHAMPAGNE}; font-size: 0.74rem; font-weight: 600; letter-spacing: 0.22em;
  text-transform: uppercase; }}
.hero h1 {{ font-size: 3.1rem !important; font-weight: 600 !important; line-height: 1.05 !important;
  margin: 0.35rem 0 0.55rem !important; padding: 0 !important; }}
.hero p {{ color: {INK2}; font-size: 1.02rem; max-width: 760px; line-height: 1.6; margin: 0; }}
.rule {{ width: 56px; height: 2px; background: linear-gradient(90deg, {CHAMPAGNE}, rgba(168,135,79,0));
  margin-top: 1.2rem; }}

/* cards */
[class*="st-key-card"] {{ background: {PAPER}; border: 1px solid {LINE}; border-radius: 20px;
  padding: 1.3rem 1.4rem 1rem; box-shadow: 0 1px 2px rgba(28,26,23,0.03), 0 18px 40px -24px rgba(28,26,23,0.16); }}
.card-title {{ font-family: 'Cormorant Garamond', serif; font-size: 1.45rem; font-weight: 600; color: {INK};
  margin: 0; line-height: 1.2; }}
.card-sub {{ color: {INK3}; font-size: 0.84rem; margin: 0.15rem 0 0.4rem; }}

/* KPI tiles */
.kpi-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin-bottom: 18px; }}
.kpi-grid.c4 {{ grid-template-columns: repeat(4, 1fr); }}
@media (max-width: 1000px) {{ .kpi-grid, .kpi-grid.c4 {{ grid-template-columns: repeat(2, 1fr); }} }}
@media (max-width: 560px) {{ .kpi-grid, .kpi-grid.c4 {{ grid-template-columns: 1fr; }} }}
.kpi {{ background: linear-gradient(180deg, #FFFFFF 0%, #FDFBF7 100%); border: 1px solid {LINE};
  border-radius: 18px; padding: 1.05rem 1.15rem 0.9rem; position: relative; overflow: hidden;
  box-shadow: 0 1px 2px rgba(28,26,23,0.03), 0 14px 30px -22px rgba(28,26,23,0.18);
  transition: transform .18s ease, box-shadow .18s ease; }}
.kpi:hover {{ transform: translateY(-2px); box-shadow: 0 2px 4px rgba(28,26,23,0.04), 0 22px 40px -22px rgba(28,26,23,0.22); }}
.kpi::before {{ content: ""; position: absolute; inset: 0 0 auto 0; height: 2px;
  background: linear-gradient(90deg, {CHAMPAGNE}, rgba(168,135,79,0.05)); }}
.kpi-label {{ color: {INK3}; font-size: 0.7rem; font-weight: 600; letter-spacing: 0.16em; text-transform: uppercase; }}
.kpi-value {{ font-family: 'Cormorant Garamond', serif; font-size: 2.35rem; font-weight: 600; color: {INK};
  line-height: 1.1; margin-top: 0.3rem; white-space: nowrap; }}
.kpi-foot {{ display: flex; justify-content: space-between; align-items: flex-end; margin-top: 0.35rem; }}
.kpi-delta {{ font-size: 0.78rem; color: {INK2}; }}
.kpi-delta b {{ font-weight: 600; }}
.good {{ color: {GOOD}; }} .bad {{ color: {BAD}; }} .neutral {{ color: {INK2}; }}

/* severity pill: dot + label, never colour alone */
.pill {{ display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px 3px 8px; border-radius: 999px;
  font-size: 0.74rem; font-weight: 600; letter-spacing: 0.04em; border: 1px solid; background: #FFFFFF; }}
.pill .dot {{ width: 7px; height: 7px; border-radius: 2px; transform: rotate(45deg); }}

/* alert list */
.alert {{ display: grid; grid-template-columns: 64px 1fr; gap: 14px; align-items: start; padding: 0.75rem 0;
  border-bottom: 1px solid #F0ECE4; }}
.alert:last-child {{ border-bottom: none; }}
.alert-date {{ font-family: 'Cormorant Garamond', serif; line-height: 1; color: {INK}; }}
.alert-date .d {{ font-size: 1.9rem; font-weight: 600; display: block; }}
.alert-date .m {{ font-size: 0.72rem; letter-spacing: 0.14em; text-transform: uppercase; color: {INK3};
  font-family: {FONT}; }}
.alert-head {{ font-weight: 500; color: {INK}; margin: 0.25rem 0 0.15rem; font-size: 0.95rem; }}
.alert-note {{ color: {CHAMPAGNE}; font-size: 0.82rem; font-style: italic; }}

/* change rows (insights) */
.chg {{ display: grid; grid-template-columns: minmax(90px, 1fr) auto minmax(70px, 0.8fr) auto; align-items: center; gap: 14px;
  padding: 0.75rem 0; border-bottom: 1px solid #F0ECE4; }}
.chg:last-child {{ border-bottom: none; }}
.chg-label {{ color: {INK2}; font-size: 0.86rem; }}
.chg-actual {{ font-family: 'Cormorant Garamond', serif; font-size: 1.5rem; font-weight: 600; color: {INK};
  white-space: nowrap; }}
.chg-exp {{ color: {INK3}; font-size: 0.84rem; }}
.chip {{ padding: 4px 10px; border-radius: 999px; font-size: 0.8rem; font-weight: 600; white-space: nowrap; }}
.chip.bad {{ background: #F8E9E6; color: {BAD}; }}
.chip.good {{ background: #E8F1EA; color: {GOOD}; }}
.chip.neutral {{ background: #F1EEE8; color: {INK2}; }}
.soft-chip {{ display: inline-block; margin: 0 8px 8px 0; padding: 6px 12px; border-radius: 999px;
  background: #FBF8F2; border: 1px solid {LINE}; color: {INK2}; font-size: 0.84rem; }}
.obs {{ color: {INK2}; font-size: 0.9rem; font-style: italic; margin: 0.35rem 0; padding-left: 12px;
  border-left: 2px solid {CHAMPAGNE_SOFT}; }}
.banner {{ background: linear-gradient(90deg, #FBF6EC, #FFFFFF); border: 1px solid {CHAMPAGNE_SOFT};
  color: #7D6235; border-radius: 14px; padding: 0.7rem 1rem; font-size: 0.9rem; }}
.big-headline {{ font-family: 'Cormorant Garamond', serif; font-size: 2.2rem; font-weight: 600; line-height: 1.15;
  color: {INK}; margin: 0.4rem 0 0.6rem; }}
.meta {{ color: {INK3}; font-size: 0.84rem; }}
.disclaimer {{ color: {INK3}; font-size: 0.8rem; margin-top: 0.6rem; }}

/* evaluation method cards */
.method-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap: 16px;
  margin: 14px 0 18px; }}
.method {{ background: #FFFFFF; border: 1px solid {LINE}; border-radius: 18px; padding: 1.1rem 1.2rem; position: relative;
  box-shadow: 0 14px 30px -24px rgba(28,26,23,0.2); }}
.method.main {{ border: 1px solid {CHAMPAGNE}; background: linear-gradient(180deg, #FFFDF8, #FFFFFF);
  box-shadow: 0 0 0 4px rgba(168,135,79,0.08), 0 18px 36px -24px rgba(168,135,79,0.45); }}
.method .tag {{ position: absolute; top: -10px; left: 16px; font-size: 0.62rem; letter-spacing: 0.14em;
  text-transform: uppercase; color: #FFFFFF; font-weight: 600; background: {CHAMPAGNE}; padding: 3px 9px;
  border-radius: 999px; }}
.method-name {{ color: {INK2}; font-size: 0.86rem; font-weight: 500; }}
.method-f1 {{ font-family: 'Cormorant Garamond', serif; font-size: 2.6rem; font-weight: 600; line-height: 1.05; color: {INK}; }}
.method-f1 small {{ font-family: {FONT}; font-size: 0.72rem; color: {INK3}; letter-spacing: 0.12em; margin-left: 6px; }}
.method-stats {{ display: flex; gap: 14px; color: {INK2}; font-size: 0.8rem; margin-top: 0.4rem; flex-wrap: wrap; }}
.stat-row {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-top: 0.6rem; }}
.stat {{ border-left: 2px solid {CHAMPAGNE_SOFT}; padding-left: 12px; }}
.stat b {{ font-family: 'Cormorant Garamond', serif; font-size: 1.7rem; font-weight: 600; display: block; color: {INK}; line-height: 1.1; }}
.stat span {{ color: {INK2}; font-size: 0.8rem; }}

.footer {{ margin-top: 2.5rem; padding-top: 1.2rem; border-top: 1px solid {LINE}; color: {INK3};
  font-size: 0.8rem; display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; }}
.footer a {{ color: {CHAMPAGNE}; text-decoration: none; }}

/* widgets */
div[data-baseweb="select"] > div, .stDateInput > div > div {{ border-radius: 12px !important; background: #FFFFFF !important;
  border-color: {LINE} !important; }}
[data-testid="stDataFrame"] {{ border-radius: 14px; overflow: hidden; }}
.stDownloadButton button {{ border-radius: 999px; border: 1px solid {CHAMPAGNE}; color: #7D6235; background: #FFFDF8; }}
.stDownloadButton button:hover {{ background: {CHAMPAGNE_SOFT}; color: {INK}; border-color: {CHAMPAGNE}; }}
"""


def inject_css() -> None:
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def esc(text) -> str:
    return html.escape(str(text))


def hero(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(f'<div class="hero"><div class="eyebrow">{esc(eyebrow)}</div><h1>{esc(title)}</h1>'
                f'<p>{esc(subtitle)}</p><div class="rule"></div></div>', unsafe_allow_html=True)


def card(key: str):
    """A white card (keyed container styled by the .st-key-card* CSS rule)."""
    return st.container(key=f"card_{key}")


def card_header(title: str, sub: str | None = None) -> None:
    st.markdown(f'<p class="card-title">{esc(title)}</p>' + (f'<p class="card-sub">{esc(sub)}</p>' if sub else ""),
                unsafe_allow_html=True)


def pill(severity: str) -> str:
    color = SEVERITY[severity][0]
    return (f'<span class="pill" style="border-color:{color}33;color:{color}">'
            f'<span class="dot" style="background:{color}"></span>{esc(severity)}</span>')


def sparkline(values, width: int = 110, height: int = 34, color: str = CHAMPAGNE) -> str:
    v = np.asarray([x for x in values if x == x], dtype=float)  # drop NaN
    if len(v) < 2 or np.ptp(v) == 0:
        return ""
    xs = np.linspace(2, width - 2, len(v))
    ys = height - 3 - (v - v.min()) / np.ptp(v) * (height - 8)
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    area = f"2,{height} {pts} {width - 2},{height}"
    return (f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" aria-hidden="true">'
            f'<polygon points="{area}" fill="{color}" opacity="0.10"/>'
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.6" stroke-linejoin="round"/>'
            f'<circle cx="{xs[-1]:.1f}" cy="{ys[-1]:.1f}" r="2.6" fill="{color}"/></svg>')


def kpi_grid(items: list[dict]) -> None:
    tiles = []
    for it in items:
        cls = {True: "good", False: "bad", None: "neutral"}[it.get("good")]
        delta = f'<span class="kpi-delta"><b class="{cls}">{esc(it["delta"])}</b> {esc(it.get("delta_note", ""))}</span>' \
            if it.get("delta") else f'<span class="kpi-delta">{esc(it.get("delta_note", ""))}</span>'
        tiles.append(f'<div class="kpi"><div class="kpi-label">{esc(it["label"])}</div>'
                     f'<div class="kpi-value">{esc(it["value"])}</div>'
                     f'<div class="kpi-foot">{delta}{it.get("spark", "")}</div></div>')
    cls = "kpi-grid c4" if len(items) == 4 else "kpi-grid"
    st.markdown(f'<div class="{cls}">{"".join(tiles)}</div>', unsafe_allow_html=True)


def style_fig(fig: go.Figure, height: int = 380, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=4, r=8, t=36 if legend else 8, b=4),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=INK2, size=12),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, title=None, font=dict(size=11.5, color=INK2),
                    bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=LINE, font=dict(family=FONT, color=INK, size=12)),
    )
    fig.update_xaxes(showgrid=False, linecolor=LINE, tickcolor=LINE, ticks="outside", ticklen=4,
                     tickfont=dict(color=INK3))
    fig.update_yaxes(gridcolor="#F0ECE4", zeroline=False, linecolor="rgba(0,0,0,0)", tickfont=dict(color=INK3))
    return fig


def footer() -> None:
    st.markdown(
        '<div class="footer"><span>E-commerce KPI Anomaly Detector · Olist public dataset (Kaggle)</span>'
        '<span>Built by Tanmay Pagare · SQL · Python · scikit-learn · Streamlit · '
        '<a href="https://github.com/txnnmxy/AI_Anomaly_Detection_Agent">Source on GitHub</a></span></div>',
        unsafe_allow_html=True)
